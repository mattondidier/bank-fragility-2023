"""Test hors échantillon : classement des banques selon le CAR prédit par leur bilan."""

import numpy as np
import pandas as pd


def classer_fragilite(modele, estimation: pd.DataFrame, hors: pd.DataFrame) -> pd.DataFrame:
    """CAR prédit pour toutes les banques ; rang 1 = banque jugée la plus fragile."""
    tout = pd.concat([estimation.assign(echantillon="estimation"), hors.assign(echantillon="hors échantillon")])
    tout["car_predit"] = np.asarray(modele.predict(tout))
    tout["rang"] = tout["car_predit"].rank(method="min").astype(int)
    tout["percentile_fragilite"] = (1 - tout["car_predit"].rank(pct=True)) * 100
    return tout.sort_values("car_predit")


def classement_naif(classement: pd.DataFrame, variable: str = "non_assures") -> pd.DataFrame:
    """Référence naïve : classement selon une seule variable (plus elle est élevée, plus la banque est fragile)."""
    naif = classement.copy()
    naif["car_predit"] = -naif[variable]
    naif["rang"] = naif["car_predit"].rank(method="min").astype(int)
    return naif


def precision_classement(classement: pd.DataFrame, seuil: float = 0.10):
    """Matrice de confusion et précision : banques signalées (CAR prédit dans le décile le plus négatif)
    contre banques réellement sanctionnées (CAR observé dans le décile le plus négatif)."""
    estim = classement[classement["echantillon"] == "estimation"].copy()
    estim["signalee"] = estim["car_predit"] <= estim["car_predit"].quantile(seuil)
    estim["sanctionnee"] = estim["car"] <= estim["car"].quantile(seuil)
    matrice = pd.crosstab(estim["signalee"], estim["sanctionnee"],
                          rownames=["Signalée par le modèle"], colnames=["Réellement sanctionnée"])
    precision = (estim["signalee"] & estim["sanctionnee"]).sum() / estim["signalee"].sum()
    return matrice, precision


def comparer_classements(classements: dict, tickers: list, seuil: float = 0.10) -> pd.DataFrame:
    """Rang des banques `tickers` et précision du décile le plus fragile, pour chaque classement."""
    lignes = {}
    for nom, classement in classements.items():
        _, precision = precision_classement(classement, seuil)
        rangs = classement.set_index("ticker").loc[tickers, "rang"]
        lignes[nom] = {**{f"rang {t}": int(rangs[t]) for t in tickers}, "précision (décile)": precision}
    return pd.DataFrame.from_dict(lignes, orient="index")
