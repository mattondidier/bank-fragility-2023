from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from fragility.hors_echantillon import classement_naif, classer_fragilite, comparer_classements, precision_classement


def test_rang_1_pour_la_banque_la_plus_fragile():
    estimation = pd.DataFrame({"ticker": ["A", "B", "C"], "x": [0.1, 0.5, 0.3], "car": [-0.1, -0.3, -0.2]})
    hors = pd.DataFrame({"ticker": ["F"], "x": [0.9], "car": [np.nan]})
    modele = SimpleNamespace(predict=lambda df: -df["x"])
    classement = classer_fragilite(modele, estimation, hors)
    assert classement.iloc[0]["ticker"] == "F"
    assert classement.set_index("ticker")["rang"].to_dict() == {"F": 1, "B": 2, "C": 3, "A": 4}


def test_classement_naif_selon_une_variable():
    classement = pd.DataFrame({"ticker": ["A", "B"], "non_assures": [0.2, 0.7], "car_predit": [0.0, 0.0]})
    assert classement_naif(classement).set_index("ticker")["rang"].to_dict() == {"B": 1, "A": 2}


def test_precision_parfaite_quand_le_classement_est_exact():
    car = np.linspace(-0.5, 0.0, 50)
    classement = pd.DataFrame({"ticker": [f"T{i}" for i in range(50)], "car": car, "car_predit": car,
                               "echantillon": "estimation", "rang": np.arange(1, 51)})
    _, precision = precision_classement(classement)
    assert precision == pytest.approx(1.0)
    tableau = comparer_classements({"Exact": classement}, ["T0", "T49"])
    assert tableau.loc["Exact", "rang T0"] == 1 and tableau.loc["Exact", "rang T49"] == 50
