"""Téléchargement et contrôle des données (API FDIC, cours de bourse)."""

import pandas as pd
import requests

URL_FDIC = "https://api.fdic.gov/banks"


def tester_fdic(cert: int, date: str) -> pd.Series:
    """Récupère les données financières d'une banque à une date de déclaration.

    Paramètres
    ----------
    cert : int
        Numéro de certificat FDIC de la banque (CERT).
    date : str
        Date de déclaration au format AAAAMMJJ, par exemple "20221231".

    Retour
    ------
    pd.Series
        Valeurs des champs renvoyés par l'API, indexées par nom de champ, triées.
    """
    params = {
        "filters": f"CERT:{cert} AND REPDTE:{date}",
        "limit": 1,
    }
    reponse = requests.get(f"{URL_FDIC}/financials", params=params, timeout=30)
    reponse.raise_for_status()

    resultats = reponse.json()["data"]
    if not resultats:
        raise ValueError(f"Aucune donnée pour CERT={cert} à la date {date}.")

    return pd.Series(resultats[0]["data"]).sort_index()


def chercher_champs(serie: pd.Series, motifs: list[str]) -> pd.Series:
    """Filtre les champs dont le nom contient au moins l'un des motifs.

    Paramètres
    ----------
    serie : pd.Series
        Série renvoyée par tester_fdic.
    motifs : list[str]
        Motifs recherchés dans les noms de champs, par exemple ["DEP", "ASSET"].

    Retour
    ------
    pd.Series
        Sous-série des champs correspondants.
    """
    masque = serie.index.to_series().str.contains("|".join(motifs), case=False)
    return serie[masque.values]