from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from fragility.config import HYPOTHESES
from fragility.regression import (
    bilan_synthese,
    calculer_vif,
    correction_holm,
    ligne_synthese,
    points_influents,
    tableau_synthese,
)


def faux_modele(coefs: dict, p: dict):
    return SimpleNamespace(params=pd.Series(coefs), pvalues=pd.Series(p))


def test_synthese_bon_signe_et_significatif():
    ligne = ligne_synthese("MCO", faux_modele({"x": -0.13}, {"x": 0.04}), "x", -1)
    assert ligne["p unilatérale"] == pytest.approx(0.02)
    assert ligne["Validée"] == "Oui"


def test_synthese_mauvais_signe_jamais_validee():
    ligne = ligne_synthese("MCO", faux_modele({"x": 0.13}, {"x": 0.001}), "x", -1)
    assert ligne["p unilatérale"] == pytest.approx(0.9995)
    assert ligne["Validée"] == "Non"


def test_synthese_compte_les_specifications_et_les_tests():
    variables = [v for _, v, _ in HYPOTHESES]
    modele = faux_modele({v: -0.1 for v in variables}, {v: 0.01 for v in variables})
    synthese = tableau_synthese({"A": modele, "B": modele}, tests_h1={"Permutation": (-0.1, 0.001)})
    bilan = bilan_synthese(synthese)
    assert bilan.loc[HYPOTHESES[0][0], "total"] == 3          # 2 spécifications + 1 test
    assert bilan.loc[HYPOTHESES[1][0], "total"] == 2
    assert bilan.loc["H3 — Capital", "validees"] == 0           # signe attendu positif


def test_correction_de_holm():
    variables = [v for _, v, _ in HYPOTHESES]
    modele = faux_modele(dict(zip(variables, [-0.1, -0.1, -0.1, 0.1])),
                         dict(zip(variables, [0.002, 0.4, 0.6, 0.08])))
    holm = correction_holm(modele)
    assert len(holm) == 4
    assert (holm["p ajustée (Holm)"] >= holm["p unilatérale"]).all()
    assert holm.loc[HYPOTHESES[0][0], "Validée après correction"] == "Oui"
    assert holm.loc["H3 — Capital", "Validée après correction"] == "Non"


def test_vif_proche_de_1_pour_des_variables_independantes():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(500, 3)), columns=["y", "a", "b"])
    vif = calculer_vif(smf.ols("y ~ a + b", data=df).fit())
    assert list(vif.index) == ["a", "b"]
    assert (vif["VIF"] < 1.1).all()


def test_points_influents_detecte_une_valeur_aberrante():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=100)})
    df["car"] = 0.5 * df["x"] + rng.normal(scale=0.1, size=100)
    df.loc[0, ["x", "car"]] = [6.0, -5.0]
    df["ticker"], df["nom_groupe"] = [f"T{i}" for i in range(100)], "groupe"
    tableau, seuil = points_influents(smf.ols("car ~ x", data=df).fit(), df)
    assert seuil == pytest.approx(4 / 100)
    assert tableau.iloc[0]["ticker"] == "T0" and tableau.iloc[0]["influent"]
