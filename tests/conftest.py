"""Données simulées ayant la structure des fichiers de data/ (aucun appel d'API dans les tests)."""

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

DERNIERS_JOURS = {"SIVB": "2023-03-09", "SBNY": "2023-03-10", "FRC": "2023-04-28", "B004": "2023-04-25"}


def simuler_donnees(n_banques: int = 90, graine: int = 0):
    """Échantillon, prix et marché simulés : le choc de mars 2023 dépend des dépôts non assurés."""
    rng = np.random.default_rng(graine)
    dates = pd.bdate_range("2022-02-01", "2023-05-31", name="Date")
    r_spy = pd.Series(rng.normal(0.0004, 0.012, len(dates)), index=dates)
    r_kre = 1.1 * r_spy + rng.normal(0, 0.006, len(dates))
    marche = 100 * (1 + pd.DataFrame({"SPY": r_spy, "KRE": r_kre})).cumprod()

    tickers = ["SIVB", "SBNY", "FRC", "FCNCA", "FLG"] + [f"B{i:03d}" for i in range(n_banques - 5)]
    non_assures = rng.uniform(0.1, 0.8, len(tickers))
    non_assures[:3] = [0.95, 0.92, 0.9]                       # faillites : dépôts non assurés élevés
    evenement = (dates >= "2023-03-09") & (dates <= "2023-03-31")

    prix = {}
    for t, u in zip(tickers, non_assures):
        r = 0.0002 + rng.uniform(0.6, 1.4) * r_spy + rng.normal(0, 0.015, len(dates))
        r = r - evenement * 0.012 * u                         # rendement anormal proportionnel au risque
        serie = 50 * (1 + r).cumprod()
        if t in DERNIERS_JOURS:
            serie[serie.index > DERNIERS_JOURS[t]] = np.nan
        prix[t] = serie
    prix = pd.DataFrame(prix)

    depdom = rng.uniform(1e6, 5e7, len(tickers))
    actif = depdom * rng.uniform(1.1, 1.4, len(tickers))
    titres = actif * rng.uniform(0.1, 0.3, len(tickers))
    prets = actif * rng.uniform(0.4, 0.7, len(tickers))
    echantillon = pd.DataFrame({
        "CERT": np.arange(len(tickers)) + 1, "ticker": tickers, "ticker_cours": tickers,
        "nom_groupe": [f"Banque {t}" for t in tickers], "volet": "A",
        "ASSET": actif, "DEP": depdom * 1.05, "DEPDOM": depdom, "DEPUNA": depdom * non_assures,
        "EQ": actif * rng.uniform(0.07, 0.12, len(tickers)),
        "SC": titres, "SCMV": titres * (1 - rng.uniform(0.01, 0.12, len(tickers))),
        "CHBAL": actif * rng.uniform(0.02, 0.15, len(tickers)), "LNLSGR": prets,
        "LNRENRES": prets * rng.uniform(0.05, 0.2, len(tickers)),
        "LNREMULT": prets * rng.uniform(0.02, 0.1, len(tickers)),
        "LNRECONS": prets * rng.uniform(0.01, 0.05, len(tickers)),
        "statut": np.where(np.isin(tickers, ["SIVB", "SBNY"]), "partiel", "complet"),
        "exclusion": np.nan,
    })
    # Une banque exclue avant le calcul des cours (absente de prix.csv)
    exclue = echantillon.iloc[[-1]].assign(CERT=9999, ticker="IPO", ticker_cours="IPO",
                                           exclusion="introduction en bourse après 2022")
    echantillon = pd.concat([echantillon, exclue], ignore_index=True)
    return echantillon, prix, marche


@pytest.fixture(scope="session")
def donnees_simulees():
    return simuler_donnees()


@pytest.fixture
def dossier_donnees(tmp_path, donnees_simulees):
    from fragility.donnees import sauvegarder_donnees

    sauvegarder_donnees(tmp_path / "data", *donnees_simulees)
    return tmp_path / "data"
