"""Chaîne d'analyse complète, des fichiers de data/ aux tableaux de résultats.

Reproduit les étapes 2 à 9 du notebook 02 : CAR, régressions, audit de robustesse,
inférence par simulation, correction de Holm et test hors échantillon.
"""

from pathlib import Path

import pandas as pd

from fragility.config import DOSSIER_DONNEES, FORMULE, HORS_ECHANTILLON, HYPOTHESES, N_BOOTSTRAP, N_PERMUTATIONS
from fragility.donnees import charger_donnees
from fragility.evenement import calculer_rendements, calculer_tous_car
from fragility.hors_echantillon import classement_naif, classer_fragilite, comparer_classements
from fragility.inference import test_freedman_lane, wild_bootstrap_hc3
from fragility.regression import bilan_synthese, correction_holm, estimer_specifications, tableau_synthese
from fragility.variables import (
    calculer_ratios,
    construire_jeu_final,
    preparer_donnees_regression,
    preparer_hors_echantillon,
    selectionner_colonnes,
)


def executer_analyse(dossier_donnees: Path = DOSSIER_DONNEES, n_permutations: int = N_PERMUTATIONS,
                     n_bootstrap: int = N_BOOTSTRAP, formule: str = FORMULE) -> dict:
    """Exécute toute l'analyse à partir de echantillon.csv, prix.csv et marche.csv."""
    echantillon, prix, marche = charger_donnees(dossier_donnees)

    # Étape 2 : rendements et CAR
    resultats_car = calculer_tous_car(calculer_rendements(prix), calculer_rendements(marche))

    # Étape 2.3 : ratios, jeu final, échantillon d'estimation
    jeu_final = construire_jeu_final(calculer_ratios(echantillon), resultats_car)
    jeu_regression = selectionner_colonnes(jeu_final)
    donnees_reg = preparer_donnees_regression(jeu_regression)

    # Étapes 3 et 9 : spécifications de l'audit de robustesse
    specifications = estimer_specifications(donnees_reg, formule)
    mco, hc3, huber = specifications["MCO"], specifications["MCO + HC3"], specifications["Huber"]

    # Étape 7 : inférence par simulation pour H1
    variable_h1 = HYPOTHESES[0][1]
    t_fl, coef_h1, _, p_fl = test_freedman_lane(mco, variable_h1, n_permutations)
    t_wild, _, p_wild = wild_bootstrap_hc3(mco, variable_h1, n_bootstrap)

    synthese = tableau_synthese(specifications, tests_h1={
        f"Test de Freedman-Lane ({n_permutations:,})".replace(",", " "): (coef_h1, p_fl),
        f"Wild bootstrap HC3 ({n_bootstrap:,})".replace(",", " "): (coef_h1, p_wild),
    })

    # Étape 8 : test hors échantillon
    hors = preparer_hors_echantillon(jeu_regression, donnees_reg)
    classements = {"MCO": classer_fragilite(mco, donnees_reg, hors),
                   "Huber": classer_fragilite(huber, donnees_reg, hors)}
    classements["Dépôts non assurés seuls"] = classement_naif(classements["MCO"])

    return {
        "resultats_car": resultats_car,
        "jeu_final": jeu_final,
        "donnees_regression": donnees_reg,
        "specifications": specifications,
        "inference_h1": pd.DataFrame({
            "statistique t": [t_fl, t_wild],
            "p unilatérale": [p_fl, p_wild],
            "p asymptotique (unilatérale)": [mco.pvalues[variable_h1] / 2, hc3.pvalues[variable_h1] / 2],
            "simulations": [n_permutations, n_bootstrap],
        }, index=["Freedman-Lane", "Wild bootstrap HC3"]),
        "synthese": synthese,
        "bilan": bilan_synthese(synthese),
        "holm": correction_holm(hc3),
        "classements": classements,
        "comparaison_classements": comparer_classements(classements, HORS_ECHANTILLON),
    }


def ecrire_resultats(resultats: dict, dossier: Path) -> list[Path]:
    """Écrit les tableaux de résultats en CSV et renvoie la liste des fichiers créés."""
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    tableaux = {
        "synthese": (resultats["synthese"], False),
        "bilan_hypotheses": (resultats["bilan"], True),
        "correction_holm": (resultats["holm"], True),
        "inference_h1": (resultats["inference_h1"], True),
        "comparaison_classements": (resultats["comparaison_classements"], True),
        "classement_mco": (resultats["classements"]["MCO"][["ticker", "nom_groupe", "echantillon", "car_predit",
                                                            "rang", "percentile_fragilite", "car"]], False),
    }
    fichiers = []
    for nom, (tableau, avec_index) in tableaux.items():
        chemin = dossier / f"{nom}.csv"
        tableau.to_csv(chemin, index=avec_index)
        fichiers.append(chemin)
    return fichiers


def resumer(resultats: dict) -> str:
    """Résumé texte des résultats principaux, pour la console."""
    n = int(resultats["specifications"]["MCO"].nobs)
    lignes = [f"Échantillon d'estimation : {n} banques", "",
              "Nombre de spécifications où l'hypothèse est validée :",
              resultats["bilan"].to_string(), "",
              "Inférence par simulation (H1, dépôts non assurés) :",
              resultats["inference_h1"].round(4).to_string(), "",
              "Correction de Holm (MCO + HC3) :",
              resultats["holm"].round(4).to_string(), "",
              "Test hors échantillon (rangs et précision du décile le plus fragile) :",
              resultats["comparaison_classements"].round(3).to_string()]
    return "\n".join(lignes)


def tracer_figures_principales(resultats: dict, dossier: Path) -> list[Path]:
    """Régénère les figures du README : LOESS, test de Freedman-Lane et classement hors échantillon."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from fragility.figures import (
        GRIS,
        configurer_style,
        sauvegarder,
        tracer_classement,
        tracer_loess,
        tracer_permutation,
    )

    configurer_style()
    donnees = resultats["donnees_regression"]
    mco = resultats["specifications"]["MCO"]
    fichiers = []

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    tracer_loess(donnees, "non_assures", ax=axes[0])
    tracer_loess(donnees, "taille", ax=axes[1])
    for ax in axes:
        ax.set_ylim(-0.5, 0.2)
    fig.suptitle("Les relations avec le CAR sont-elles linéaires ?", fontsize=15, fontweight="bold",
                 x=0.02, ha="left", y=0.99)
    fig.text(0.02, 0.935, "Droite MCO contre courbes LOESS · axe vertical limité à [−0,5 ; 0,2] pour la lisibilité",
             fontsize=10, color=GRIS, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fichiers.append(sauvegarder(fig, "6_loess", dossier))

    t, _, simulations, p = test_freedman_lane(mco, "non_assures_c")
    fig = tracer_permutation(simulations, t, p, "dépôts non assurés",
                             "Test de Freedman-Lane : l'effet des dépôts non assurés peut-il venir du hasard ?")
    fichiers.append(sauvegarder(fig, "7_permutation_h1", dossier))

    fig = tracer_classement(resultats["classements"]["MCO"], "Où le modèle classe-t-il les trois faillites ?",
                            "Distribution des CAR prédits (MCO) à partir du bilan au 31/12/2022 · "
                            "modèle estimé sans SVB, Signature et First Republic")
    fichiers.append(sauvegarder(fig, "8_hors_echantillon", dossier))
    plt.close("all")
    return fichiers
