"""Régression en coupe transversale : MCO, diagnostics, corrections et synthèse des hypothèses."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import statsmodels.stats.api as sms
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

from fragility.config import ACQUEREURS, FORMULE, HYPOTHESES


def calculer_vif(modele) -> pd.DataFrame:
    """VIF de chaque variable explicative d'un modèle statsmodels (constante exclue)."""
    variables = modele.model.exog
    noms = modele.model.exog_names
    vif = [variance_inflation_factor(variables, i) for i in range(variables.shape[1])]
    return pd.DataFrame(vif[1:], index=noms[1:], columns=["VIF"]).round(2)


def points_influents(modele, donnees: pd.DataFrame, colonnes_id=("ticker", "nom_groupe")):
    """Tableau d'influence (D de Cook, levier, résidu studentisé) trié par D de Cook décroissant,
    et seuil 4/n au-delà duquel une banque est jugée influente."""
    influence = modele.get_influence().summary_frame()
    tableau = donnees[list(colonnes_id)].join(influence[["cooks_d", "hat_diag", "student_resid"]])
    tableau["car"] = donnees["car"]
    seuil = 4 / modele.nobs
    tableau["influent"] = tableau["cooks_d"] > seuil
    return tableau.sort_values("cooks_d", ascending=False), seuil


def comparer_modeles(modeles: dict, variables: list) -> pd.DataFrame:
    """Coefficients et p-values de plusieurs modèles côte à côte, avec R² (si disponible) et nombre d'observations."""
    colonnes = {}
    for nom, modele in modeles.items():
        colonnes[(nom, "coef")] = modele.params[variables]
        colonnes[(nom, "p")] = modele.pvalues[variables]
    tableau = pd.DataFrame(colonnes).round(4)
    tableau.loc["R²"] = [getattr(modeles[nom], "rsquared", np.nan) if c == "coef" else np.nan
                         for nom, c in tableau.columns]
    tableau.loc["n"] = [modeles[nom].nobs if c == "coef" else np.nan for nom, c in tableau.columns]
    return tableau


def test_breusch_pagan(modele) -> pd.DataFrame:
    """Test de Breusch-Pagan : H0 = homoscédasticité des termes d'erreur."""
    noms = ["Statistique du multiplicateur de Lagrange", "p-value", "Statistique F", "p-value (F)"]
    resultat = sms.het_breuschpagan(modele.resid, modele.model.exog)
    return pd.DataFrame(resultat, index=noms, columns=["Valeur"]).round(4)


def estimer_wls(modele_mco, donnees: pd.DataFrame, formule: str = FORMULE):
    """WLS : poids = inverse du carré de l'écart type estimé de l'erreur."""
    donnees = donnees.copy()
    donnees["abs_residus"] = np.abs(modele_mco.resid)
    donnees["valeurs_ajustees"] = modele_mco.fittedvalues

    modele_temp = smf.ols("abs_residus ~ valeurs_ajustees", data=donnees).fit()
    ecart_type_estime = modele_temp.fittedvalues
    if not (ecart_type_estime > 0).all():
        raise ValueError("Écart type estimé négatif : poids impossibles")
    donnees["poids"] = ecart_type_estime ** -2

    return smf.wls(formule, data=donnees, weights=donnees["poids"]).fit()


def estimer_variantes(donnees: pd.DataFrame, variables_dependantes: list, formule: str = FORMULE) -> dict:
    """Même modèle (MCO, HC3) pour plusieurs variables dépendantes."""
    partie_droite = formule.split("~")[1]
    return {y: smf.ols(f"{y} ~{partie_droite}", data=donnees).fit(cov_type="HC3")
            for y in variables_dependantes}


def estimer_specifications(donnees: pd.DataFrame, formule: str = FORMULE) -> dict:
    """Les 13 spécifications de l'audit de robustesse, dans l'ordre du notebook.

    Renvoie un dictionnaire {nom de la spécification: modèle estimé}.
    """
    mco = smf.ols(formule, data=donnees).fit()
    hc3 = smf.ols(formule, data=donnees).fit(cov_type="HC3")

    tableau_influence, _ = points_influents(mco, donnees)
    influents = tableau_influence.index[tableau_influence["influent"]]
    sans_cook = smf.ols(formule, data=donnees.drop(influents)).fit()
    sans_acquereurs = smf.ols(formule, data=donnees[~donnees["ticker"].isin(ACQUEREURS)]).fit()

    wls = estimer_wls(mco, donnees, formule)
    huber = smf.rlm(formule, data=donnees, M=sm.robust.norms.HuberT()).fit()
    bicarre = smf.rlm(formule, data=donnees, M=sm.robust.norms.TukeyBiweight()).fit()

    variantes = estimer_variantes(donnees, ["car", "bhar", "car_court", "car_kre", "car_est120"], formule)
    # CAR long : seules les banques cotées sur toute la fenêtre sont comparables
    fenetre_complete = donnees["n_car_long"] == donnees["n_car_long"].max()
    variantes["car_long"] = estimer_variantes(donnees[fenetre_complete], ["car_long"], formule)["car_long"]

    quad = smf.ols(formule + " + I(taille ** 2)", data=donnees).fit(cov_type="HC3")

    return {
        "MCO": mco,
        "MCO + HC3": hc3,
        "Sans points influents (Cook)": sans_cook,
        "Sans acquéreurs (FCNCA, FLG)": sans_acquereurs,
        "WLS": wls,
        "Huber": huber,
        "Bicarrée": bicarre,
        "CAR court (HC3)": variantes["car_court"],
        "CAR long (HC3)": variantes["car_long"],
        "CAR relatif à KRE (HC3)": variantes["car_kre"],
        "BHAR, mesure composée (HC3)": variantes["bhar"],
        "CAR, estimation sur 120 séances (HC3)": variantes["car_est120"],
        "Taille + taille² (HC3)": quad,
    }


def ligne_synthese(nom: str, modele, variable: str, signe: int) -> dict:
    """Coefficient, p-value unilatérale et verdict pour une variable d'un modèle."""
    coef = modele.params[variable]
    p_bilaterale = modele.pvalues[variable]
    bon_signe = np.sign(coef) == signe
    p_unilaterale = p_bilaterale / 2 if bon_signe else 1 - p_bilaterale / 2
    return {"Spécification": nom, "coef": coef, "p unilatérale": p_unilaterale,
            "Validée": "Oui" if bon_signe and p_unilaterale < 0.05 else "Non"}


def tableau_synthese(specifications: dict, hypotheses=HYPOTHESES, tests_h1: dict | None = None) -> pd.DataFrame:
    """Une ligne par (hypothèse, spécification), plus les tests par simulation de H1.

    `tests_h1` : {nom du test: (coefficient, p-value unilatérale)}.
    """
    lignes = [{"Hypothèse": hypothese, **ligne_synthese(nom, modele, variable, signe)}
              for hypothese, variable, signe in hypotheses
              for nom, modele in specifications.items()]
    for nom, (coef, p) in (tests_h1 or {}).items():
        lignes.append({"Hypothèse": hypotheses[0][0], "Spécification": nom, "coef": coef,
                       "p unilatérale": p, "Validée": "Oui" if p < 0.05 else "Non"})
    return pd.DataFrame(lignes)


def bilan_synthese(synthese: pd.DataFrame) -> pd.DataFrame:
    """Nombre de spécifications où chaque hypothèse est validée."""
    return (synthese.groupby("Hypothèse", sort=False)["Validée"]
            .agg(validees=lambda v: (v == "Oui").sum(), total="count"))


def correction_holm(modele, hypotheses=HYPOTHESES, alpha: float = 0.05) -> pd.DataFrame:
    """Correction de Holm sur les p-values unilatérales des hypothèses principales."""
    p = pd.Series({hypothese: ligne_synthese("", modele, variable, signe)["p unilatérale"]
                   for hypothese, variable, signe in hypotheses})
    rejet, p_holm, _, _ = multipletests(p, alpha=alpha, method="holm")
    return pd.DataFrame({"p unilatérale": p, "p ajustée (Holm)": p_holm,
                         "Validée après correction": np.where(rejet, "Oui", "Non")})
