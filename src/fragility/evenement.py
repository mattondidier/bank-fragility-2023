"""Étude d'événement (MacKinlay, 1997) : rendements, modèle de marché, CAR et BHAR."""

import numpy as np
import pandas as pd
import statsmodels.api as sm

from fragility.config import FENETRES, FIN_ESTIMATION, MIN_SEANCES_ESTIMATION, N_ESTIMATION, N_ESTIMATION_COURTE


def calculer_rendements(prix: pd.DataFrame) -> pd.DataFrame:
    """Rendements simples quotidiens R_t = P_t / P_{t-1} - 1, sans combler les trous."""
    return prix.sort_index().pct_change(fill_method=None)


def rendements_extremes(rendements: pd.DataFrame, seuil: float = 0.4) -> pd.Series:
    """Rendements quotidiens supérieurs au seuil en valeur absolue (contrôle qualité)."""
    empiles = rendements.stack()
    return empiles[empiles.abs() > seuil].sort_values()


def estimer_modele_marche(r_banque: pd.Series, r_marche: pd.Series, fin: str = FIN_ESTIMATION,
                          n: int = N_ESTIMATION, min_seances: int = MIN_SEANCES_ESTIMATION) -> dict:
    """MCO de R_banque sur R_marche sur les n séances de marché jusqu'à `fin`.

    Renvoie alpha, beta, sigma (écart type des résidus), r2, n_obs et part_nuls
    (part de rendements nuls, indicateur de faible liquidité).
    """
    seances = r_marche.loc[:fin].dropna().index[-n:]
    fenetre = pd.concat([r_banque.rename("y"), r_marche.rename("x")], axis=1).reindex(seances).dropna()
    if len(fenetre) < min(min_seances, n):
        return {"alpha": np.nan, "beta": np.nan, "sigma": np.nan, "r2": np.nan,
                "n_obs": len(fenetre), "part_nuls": np.nan}
    resultat = sm.OLS(fenetre["y"], sm.add_constant(fenetre["x"])).fit()
    return {"alpha": resultat.params["const"], "beta": resultat.params["x"],
            "sigma": np.sqrt(resultat.scale), "r2": resultat.rsquared,
            "n_obs": int(resultat.nobs), "part_nuls": (fenetre["y"] == 0).mean()}


def calculer_car(r_banque: pd.Series, r_marche: pd.Series, modele: dict, debut: str, fin: str) -> tuple:
    """CAR (somme des rendements anormaux), nombre de séances, t-stat et BHAR (rendement anormal composé)."""
    fenetre = pd.concat([r_banque.rename("y"), r_marche.rename("x")], axis=1).loc[debut:fin].dropna()
    normal = modele["alpha"] + modele["beta"] * fenetre["x"]
    ar = fenetre["y"] - normal
    car, n_seances = ar.sum(), len(ar)
    t = car / (modele["sigma"] * np.sqrt(n_seances)) if n_seances > 0 else np.nan
    bhar = np.prod(1 + fenetre["y"]) - np.prod(1 + normal) if n_seances > 0 else np.nan
    return car, n_seances, t, bhar


def etude_evenement(rendements: pd.DataFrame, r_marche: pd.Series, fenetres: dict = FENETRES,
                    n_estimation: int = N_ESTIMATION) -> pd.DataFrame:
    """Modèle de marché et CAR pour chaque banque : une ligne par banque."""
    lignes = []
    for ticker in rendements.columns:
        modele = estimer_modele_marche(rendements[ticker], r_marche, n=n_estimation)
        ligne = {"ticker_cours": ticker, **modele}
        for nom, (debut, fin) in fenetres.items():
            car, n_seances, t, bhar = calculer_car(rendements[ticker], r_marche, modele, debut, fin)
            ligne[nom], ligne[f"n_{nom}"], ligne[f"t_{nom}"] = car, n_seances, t
            ligne[nom.replace("car", "bhar")] = bhar
        lignes.append(ligne)
    return pd.DataFrame(lignes)


def calculer_tous_car(rendements: pd.DataFrame, rendements_marche: pd.DataFrame) -> pd.DataFrame:
    """CAR de référence (SPY, trois fenêtres) et robustesses : KRE comme marché, estimation sur 120 séances."""
    car_spy = etude_evenement(rendements, rendements_marche["SPY"])

    car_kre = etude_evenement(rendements, rendements_marche["KRE"], {"car": FENETRES["car"]})
    car_kre = car_kre[["ticker_cours", "beta", "car"]].rename(columns={"beta": "beta_kre", "car": "car_kre"})

    car_court = etude_evenement(rendements, rendements_marche["SPY"], {"car": FENETRES["car"]},
                                n_estimation=N_ESTIMATION_COURTE)
    car_court = car_court[["ticker_cours", "beta", "car"]].rename(columns={"beta": "beta_120", "car": "car_est120"})

    return car_spy.merge(car_kre, on="ticker_cours").merge(car_court, on="ticker_cours")
