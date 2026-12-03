"""Variables explicatives : ratios de bilan, jeu final, transformations et centrage."""

import numpy as np
import pandas as pd

from fragility.config import COLONNES_REGRESSION, EXCLUS_ACTIVITE, HORS_ECHANTILLON, RATIOS, SEUIL_NULS


def calculer_ratios(echantillon: pd.DataFrame) -> pd.DataFrame:
    """Variables explicatives de la régression principale (bilan au 31/12/2022)."""
    df = echantillon.copy()
    df["non_assures"] = df["DEPUNA"] / df["DEPDOM"]
    df["perte_latente"] = (df["SC"] - df["SCMV"]) / df["EQ"]
    df["capital"] = df["EQ"] / df["ASSET"]
    df["taille"] = np.log(df["ASSET"])
    df["liquidite"] = df["CHBAL"] / df["ASSET"]
    df["immo_commercial"] = (df["LNRENRES"] + df["LNREMULT"] + df["LNRECONS"]) / df["LNLSGR"]
    return df.replace([np.inf, -np.inf], np.nan)


def construire_jeu_final(echantillon_ratios: pd.DataFrame, resultats_car: pd.DataFrame,
                         hors_echantillon=HORS_ECHANTILLON, seuil_nuls: float = SEUIL_NULS,
                         exclus_activite: dict = EXCLUS_ACTIVITE) -> pd.DataFrame:
    """Une ligne par banque cotée : ratios, CAR et indicateur `estimation` (banque utilisable).

    Sont écartées de l'estimation : les banques hors échantillon, les titres peu liquides,
    les exclusions d'activité, les séries incomplètes et les ratios manquants.
    """
    jeu = (echantillon_ratios[echantillon_ratios["exclusion"].isna()]
           .merge(resultats_car, on="ticker_cours", how="left", validate="one_to_one"))
    jeu["hors_echantillon"] = jeu["ticker_cours"].isin(hors_echantillon)
    jeu["peu_liquide"] = jeu["part_nuls"] > seuil_nuls
    jeu["exclusion"] = jeu["ticker_cours"].map(exclus_activite)
    jeu["estimation"] = (jeu["statut"].eq("complet") & ~jeu["hors_echantillon"]
                         & ~jeu["peu_liquide"] & jeu["exclusion"].isna()
                         & jeu[["car"] + RATIOS].notna().all(axis=1))
    return jeu


def selectionner_colonnes(jeu_final: pd.DataFrame) -> pd.DataFrame:
    """Colonnes utiles à la régression (fichier jeu_regression.csv)."""
    return jeu_final[COLONNES_REGRESSION]


def transformer(donnees: pd.DataFrame) -> pd.DataFrame:
    """Transformations réduisant l'asymétrie : racine cubique de la perte latente, log de la liquidité."""
    donnees = donnees.copy()
    donnees["perte_latente_rc"] = np.cbrt(donnees["perte_latente"])
    donnees["liquidite_log"] = np.log(donnees["liquidite"])
    return donnees


def preparer_donnees_regression(jeu_regression: pd.DataFrame) -> pd.DataFrame:
    """Échantillon d'estimation, transformé, avec les variables de l'interaction centrées."""
    donnees = transformer(jeu_regression[jeu_regression["estimation"]])
    donnees["non_assures_c"] = donnees["non_assures"] - donnees["non_assures"].mean()
    donnees["perte_latente_c"] = donnees["perte_latente_rc"] - donnees["perte_latente_rc"].mean()
    return donnees


def preparer_hors_echantillon(jeu_regression: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Banques hors échantillon, transformées et centrées avec les moyennes de l'échantillon d'estimation."""
    hors = transformer(jeu_regression[jeu_regression["hors_echantillon"]])
    hors["non_assures_c"] = hors["non_assures"] - reference["non_assures"].mean()
    hors["perte_latente_c"] = hors["perte_latente_rc"] - reference["perte_latente_rc"].mean()
    return hors
