"""Collecte et contrôle des données : API FDIC, SEC, Yahoo Finance, Tiingo, sauvegarde et relecture.

Les identifiants (SEC_USER_AGENT, TIINGO_API_KEY) sont lus dans le fichier `.env`, jamais dans le code.
Les sessions HTTP sont créées au premier appel : importer ce module ne nécessite ni réseau ni `.env`.
"""

import os
import re
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from fragility.config import (
    ABREVIATIONS,
    ALIAS_TIINGO,
    CHAMPS_PROJET,
    DEBUT_COURS,
    DEBUT_EVENEMENT,
    DERNIERE_COTATION,
    FIN_COURS,
    FIN_ESTIMATION,
    FIN_EVENEMENT,
    FORMES_JURIDIQUES,
    MIN_SEANCES_ESTIMATION,
    MONTANTS_FDIC,
    N_ESTIMATION,
    URL_FDIC,
    URL_SEC_BOURSES,
    URL_SEC_TICKERS,
    URL_TIINGO,
)

# ---------------------------------------------------------------------------
# Sessions HTTP et identifiants
# ---------------------------------------------------------------------------


def creer_session(codes_a_retenter=(429, 500, 502, 503, 504), nom_cache: str = "cache_api"):
    """Session HTTP avec cache local et nouvelles tentatives automatiques."""
    import requests_cache
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    session = requests_cache.CachedSession(nom_cache, expire_after=None)
    tentatives = Retry(total=5, backoff_factor=1, status_forcelist=list(codes_a_retenter),
                       allowed_methods=["GET"])
    session.mount("https://", HTTPAdapter(max_retries=tentatives))
    return session


@lru_cache(maxsize=None)
def session():
    """Session commune : une réponse déjà obtenue est relue dans le cache."""
    return creer_session()


@lru_cache(maxsize=None)
def session_tiingo():
    """Tiingo : pas de nouvelle tentative sur 429 (limite horaire), arrêt immédiat sans attente silencieuse."""
    return creer_session(codes_a_retenter=(500, 502, 503, 504))


def variable_environnement(nom: str) -> str:
    """Lit un identifiant dans l'environnement ou dans le fichier `.env`."""
    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv(usecwd=True))
    if nom not in os.environ:
        raise KeyError(f"{nom} absent : le renseigner dans le fichier .env (voir .env.example).")
    return os.environ[nom]


def entete_sec() -> dict:
    """En-tête exigé par la SEC (nom et adresse électronique)."""
    return {"User-Agent": variable_environnement("SEC_USER_AGENT")}


# ---------------------------------------------------------------------------
# FDIC
# ---------------------------------------------------------------------------


def tester_fdic(cert: int, date: str, champs: list[str] | None = None) -> pd.Series:
    """Données financières d'une banque à une date (AAAAMMJJ) ; seuls `champs` si fourni."""
    params = {"filters": f"CERT:{cert} AND REPDTE:{date}", "limit": 1}
    if champs:
        params["fields"] = ",".join(champs)
    reponse = session().get(f"{URL_FDIC}/financials", params=params, timeout=30)
    reponse.raise_for_status()
    resultats = reponse.json()["data"]
    if not resultats:
        raise ValueError(f"Aucune donnée pour CERT={cert} à la date {date}.")
    return pd.Series(resultats[0]["data"]).sort_index()


def telecharger_univers_fdic(date: str, seuil_actif: int, champs: list[str] = CHAMPS_PROJET) -> pd.DataFrame:
    """Toutes les banques dont l'actif dépasse un seuil (en milliers de $) à une date."""
    params = {"filters": f"REPDTE:{date} AND ASSET:[{seuil_actif} TO *]",
              "fields": ",".join(champs), "limit": 10000}
    reponse = session().get(f"{URL_FDIC}/financials", params=params, timeout=30)
    reponse.raise_for_status()
    contenu = reponse.json()
    banques = [element["data"] for element in contenu["data"]]
    total = contenu["meta"]["total"]
    if len(banques) < total:
        raise ValueError(f"Résultats incomplets : {len(banques)} reçus sur {total}.")
    return pd.DataFrame(banques)


def banque_principale(univers: pd.DataFrame) -> pd.DataFrame:
    """Garde, pour chaque société mère, la banque qui a le plus d'actifs."""
    df = univers.copy()
    df["CERT"] = pd.to_numeric(df["CERT"]).astype(int)
    df["ASSET"] = pd.to_numeric(df["ASSET"])
    df["RSSDHCR"] = pd.to_numeric(df["RSSDHCR"], errors="coerce").fillna(0).astype(int)
    # Banque sans société mère : -CERT, un groupe à elle seule
    df["groupe"] = np.where(df["RSSDHCR"] > 0, df["RSSDHCR"], -df["CERT"])
    df["nom_groupe"] = df["NAMEHCR"].replace("", np.nan).fillna(df["NAME"])
    df = df.loc[df.groupby("groupe")["ASSET"].idxmax()]
    return df.sort_values(by="ASSET", ascending=False)


def telecharger_institutions(certs: list[int], champs: list[str], taille_lot: int = 100) -> pd.DataFrame:
    """Champs de l'endpoint `institutions` (statut, date de fin, successeur) pour une liste de CERT, par lots."""
    lignes = []
    for debut in range(0, len(certs), taille_lot):
        lot = certs[debut:debut + taille_lot]
        filtre = "CERT:(" + " OR ".join(str(c) for c in lot) + ")"
        reponse = session().get(f"{URL_FDIC}/institutions",
                                params={"filters": filtre, "fields": ",".join(champs), "limit": taille_lot},
                                timeout=30)
        reponse.raise_for_status()
        lignes += [element["data"] for element in reponse.json()["data"]]
    return pd.DataFrame(lignes)


def societes_meres_recentes(certs: list[int], date: str, taille_lot: int = 100) -> pd.DataFrame:
    """Société mère (RSSDHCR, NAMEHCR) de chaque banque à une date récente, par lots."""
    lignes = []
    for debut in range(0, len(certs), taille_lot):
        lot = certs[debut:debut + taille_lot]
        params = {"filters": f"REPDTE:{date} AND CERT:({' OR '.join(map(str, lot))})",
                  "fields": "CERT,RSSDHCR,NAMEHCR", "limit": taille_lot}
        reponse = session().get(f"{URL_FDIC}/financials", params=params, timeout=30)
        reponse.raise_for_status()
        lignes += [d["data"] for d in reponse.json()["data"]]
    meres = pd.DataFrame(lignes)
    meres["CERT"] = pd.to_numeric(meres["CERT"]).astype(int)
    meres["RSSDHCR"] = pd.to_numeric(meres["RSSDHCR"], errors="coerce")
    return meres.rename(columns={"RSSDHCR": "RSSDHCR_recent", "NAMEHCR": "NAMEHCR_recent"})


# ---------------------------------------------------------------------------
# SEC
# ---------------------------------------------------------------------------


def telecharger_tickers_sec() -> pd.DataFrame:
    """Liste des sociétés cotées publiée par la SEC (CIK, ticker, nom)."""
    reponse = session().get(URL_SEC_TICKERS, headers=entete_sec(), timeout=30)
    reponse.raise_for_status()
    df = pd.DataFrame(list(reponse.json().values()))
    return df.rename(columns={"cik_str": "cik", "title": "nom_sec"})


def telecharger_bourses_sec() -> pd.DataFrame:
    """Place de cotation de chaque ticker publiée par la SEC."""
    reponse = session().get(URL_SEC_BOURSES, headers=entete_sec(), timeout=30)
    reponse.raise_for_status()
    contenu = reponse.json()
    return pd.DataFrame(contenu["data"], columns=contenu["fields"])


def etat_sec(cik: int) -> str | None:
    """État du siège d'une société SEC (adresse 'business')."""
    url = f"https://data.sec.gov/submissions/CIK{cik:010d}.json"
    reponse = session().get(url, headers=entete_sec(), timeout=30)
    reponse.raise_for_status()
    return reponse.json()["addresses"]["business"]["stateOrCountry"]


def normaliser_nom(nom: str) -> str:
    """Normalise un nom de société pour comparer les noms FDIC et SEC."""
    nom = nom.upper()
    nom = re.sub(r"/[A-Z]+/", " ", nom)            # suffixes d'État SEC (/DE/)
    nom = re.sub(r"[^A-Z0-9]", " ", nom)           # ponctuation → espace
    nom = f" {nom} "
    nom = nom.replace(" BANC CORP ", " BANCORP ").replace(" L P ", " LP ")
    nom = nom.replace(" NATIONAL ASSOCIATION ", " NA ").replace(" N A ", " NA ")  # banques nationales
    mots = [ABREVIATIONS.get(mot, mot) for mot in nom.split()]
    mots = [mot for mot in mots if mot not in FORMES_JURIDIQUES]
    return " ".join(mots)


def est_etat_us(code) -> bool:
    """Vrai si le code d'État SEC est un État américain (2 lettres, sans chiffre)."""
    return isinstance(code, str) and len(code) == 2 and code.isalpha()


# ---------------------------------------------------------------------------
# Cours de bourse : Yahoo Finance
# ---------------------------------------------------------------------------


def telecharger_cours(tickers: list[str], debut: str = DEBUT_COURS, fin: str = FIN_COURS,
                      taille_lot: int = 50) -> pd.DataFrame:
    """Cours de clôture ajustés (dividendes et splits), une colonne par ticker."""
    import yfinance as yf

    lots = []
    for i in range(0, len(tickers), taille_lot):
        lot = tickers[i:i + taille_lot]
        brut = yf.download(lot, start=debut, end=fin, auto_adjust=True, progress=False, threads=False, timeout=30)
        lots.append(brut["Close"])
        time.sleep(1)
    return pd.concat(lots, axis=1).reindex(columns=tickers)


def relancer_absents(prix: pd.DataFrame, debut: str = DEBUT_COURS, fin: str = FIN_COURS,
                     essais: int = 3, pause: int = 5) -> pd.DataFrame:
    """Retélécharge par petits lots les tickers sans aucun cours (coupures réseau)."""
    for _ in range(essais):
        manquants = prix.columns[prix.notna().sum() == 0].tolist()
        if not manquants:
            break
        prix.update(telecharger_cours(manquants, debut, fin, taille_lot=5))
        time.sleep(pause)
    return prix


def diagnostiquer_couverture(prix: pd.DataFrame, indice_marche: pd.Series, fin_estimation: str = FIN_ESTIMATION,
                             debut_evenement: str = DEBUT_EVENEMENT, fin_evenement: str = FIN_EVENEMENT,
                             n_estimation: int = N_ESTIMATION,
                             min_seances: int = MIN_SEANCES_ESTIMATION) -> pd.DataFrame:
    """Nombre de séances disponibles par ticker, et statut : complet, partiel ou absent."""
    seances_estimation = indice_marche.loc[:fin_estimation].index[-n_estimation:]
    seances_evenement = indice_marche.loc[debut_evenement:fin_evenement].index
    couverture = pd.DataFrame({
        "n_estimation": prix.reindex(seances_estimation).notna().sum(),
        "n_evenement": prix.reindex(seances_evenement).notna().sum(),
    })
    absent = couverture.sum(axis=1) == 0
    complet = (couverture["n_estimation"] >= min_seances) & (couverture["n_evenement"] == len(seances_evenement))
    couverture["statut"] = np.select([absent, complet], ["absent", "complet"], default="partiel")
    return couverture


# ---------------------------------------------------------------------------
# Cours de bourse : Tiingo (banques radiées)
# ---------------------------------------------------------------------------


class LimiteTiingo(Exception):
    """Limite horaire de l'offre gratuite atteinte (HTTP 429)."""


def tiingo_get(chemin: str, **params):
    """Appel à l'API Tiingo ; le jeton passe dans l'en-tête, jamais dans l'URL."""
    reponse = session_tiingo().get(f"{URL_TIINGO}/{chemin}", params=params, timeout=30,
                                   headers={"Authorization": f"Token {variable_environnement('TIINGO_API_KEY')}"})
    if reponse.status_code == 429:
        raise LimiteTiingo("Limite horaire Tiingo atteinte : relancer dans une heure.")
    return reponse.json() if reponse.ok else {"erreur": reponse.status_code}


def cours_tiingo(ticker: str, debut: str, fin: str) -> pd.Series:
    """Cours de clôture ajustés d'un ticker, y compris s'il a été radié de la cote."""
    donnees = tiingo_get(f"tiingo/daily/{ticker}/prices", startDate=debut, endDate=fin)
    if not isinstance(donnees, list) or not donnees:      # ticker inconnu ou sans données
        return pd.Series(dtype=float, name=ticker)
    donnees = pd.DataFrame(donnees)
    dates = pd.to_datetime(donnees["date"]).dt.tz_convert(None)
    return pd.Series(donnees["adjClose"].to_numpy(), index=dates, name=ticker)


def tronquer(serie: pd.Series, ticker: str, derniere_cotation: dict = DERNIERE_COTATION) -> pd.Series:
    """Arrête la série au dernier jour de cotation en bourse (cours recopiés et hors cote exclus)."""
    return serie.loc[:derniere_cotation[ticker]] if ticker in derniere_cotation else serie


def telecharger_tiingo(tickers: list[str], debut: str, fin: str, pause: float = 1,
                       alias: dict = ALIAS_TIINGO, derniere_cotation: dict = DERNIERE_COTATION):
    """Cours Tiingo tronqués à la dernière cotation, et résumé par ticker.

    S'arrête proprement à la limite horaire : relancer plus tard, le cache garde l'acquis.
    """
    series, fiches = [], []
    for t in tickers:
        symbole = alias.get(t, t)
        try:
            s = cours_tiingo(symbole, debut, fin).rename(t)
        except LimiteTiingo:
            print(f"Limite horaire Tiingo atteinte : {len(fiches)}/{len(tickers)} tickers. Relancer dans une heure.")
            break
        s = tronquer(s, t, derniere_cotation)
        fiches.append({"ticker": t, "symbole_tiingo": symbole, "n_seances": len(s),
                       "premier_cours": s.index.min().date() if len(s) else None,
                       "dernier_cours": s.index.max().date() if len(s) else None})
        series.append(s)
        time.sleep(pause)
    prix = pd.concat(series, axis=1) if series else pd.DataFrame()
    fiches = pd.DataFrame(fiches, columns=["ticker", "symbole_tiingo", "n_seances", "premier_cours", "dernier_cours"])
    return prix, fiches.set_index("ticker")


# ---------------------------------------------------------------------------
# Échantillon : construction, sauvegarde, relecture
# ---------------------------------------------------------------------------


def construire_echantillon(correspondance: pd.DataFrame, groupes: pd.DataFrame, couverture: pd.DataFrame,
                           exclusions: dict) -> pd.DataFrame:
    """Une ligne par banque : identifiants, bilan FDIC au 31/12/2022, statut des cours."""
    echantillon = correspondance.copy()
    echantillon["ticker_cours"] = echantillon["ticker"].str.replace(".", "-", regex=False)
    bilan = groupes[CHAMPS_PROJET].copy()
    bilan[MONTANTS_FDIC] = bilan[MONTANTS_FDIC].apply(pd.to_numeric, errors="coerce")
    echantillon = echantillon.merge(bilan, on="CERT", how="left", validate="one_to_one")
    echantillon = echantillon.merge(couverture[["statut", "source", "n_estimation", "n_evenement"]],
                                    left_on="ticker_cours", right_index=True, how="left")
    echantillon["exclusion"] = echantillon["ticker_cours"].map(exclusions)
    return echantillon


def sauvegarder_donnees(dossier: Path, echantillon: pd.DataFrame, prix: pd.DataFrame, marche: pd.DataFrame) -> None:
    """Écrit les trois fichiers de l'échantillon brut : echantillon.csv, prix.csv, marche.csv."""
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    prix, marche = prix.copy(), marche.copy()
    prix.index.name = marche.index.name = "Date"
    echantillon.to_csv(dossier / "echantillon.csv", index=False)
    prix.to_csv(dossier / "prix.csv")
    marche.to_csv(dossier / "marche.csv")


def charger_donnees(dossier: Path):
    """Relit les trois fichiers de l'échantillon brut et contrôle leur cohérence."""
    dossier = Path(dossier)
    echantillon = pd.read_csv(dossier / "echantillon.csv")
    prix = pd.read_csv(dossier / "prix.csv", index_col="Date", parse_dates=True)
    marche = pd.read_csv(dossier / "marche.csv", index_col="Date", parse_dates=True)
    retenues = echantillon.loc[echantillon["exclusion"].isna(), "ticker_cours"]
    if set(retenues) != set(prix.columns):
        raise ValueError("Les banques de echantillon.csv et de prix.csv ne correspondent pas.")
    if not prix.index.equals(marche.index):
        raise ValueError("Les dates de prix.csv et de marche.csv diffèrent.")
    return echantillon, prix, marche
