import numpy as np
import pandas as pd
import pytest

from fragility.variables import calculer_ratios, construire_jeu_final, preparer_donnees_regression


def bilan(**valeurs):
    base = {"DEPUNA": 40.0, "DEPDOM": 100.0, "SC": 50.0, "SCMV": 45.0, "EQ": 20.0, "ASSET": 200.0,
            "CHBAL": 10.0, "LNRENRES": 10.0, "LNREMULT": 5.0, "LNRECONS": 5.0, "LNLSGR": 100.0}
    return pd.DataFrame([{**base, **valeurs}])


def test_ratios_de_bilan():
    r = calculer_ratios(bilan()).iloc[0]
    assert r["non_assures"] == pytest.approx(0.40)
    assert r["perte_latente"] == pytest.approx(0.25)          # (50 - 45) / 20
    assert r["capital"] == pytest.approx(0.10)
    assert r["taille"] == pytest.approx(np.log(200))
    assert r["liquidite"] == pytest.approx(0.05)
    assert r["immo_commercial"] == pytest.approx(0.20)


def test_division_par_zero_devient_manquant():
    r = calculer_ratios(bilan(LNLSGR=0.0)).iloc[0]
    assert np.isnan(r["immo_commercial"])


def test_jeu_final_et_echantillon_d_estimation(donnees_simulees):
    from fragility.evenement import calculer_rendements, calculer_tous_car

    echantillon, prix, marche = donnees_simulees
    resultats_car = calculer_tous_car(calculer_rendements(prix), calculer_rendements(marche))
    jeu = construire_jeu_final(calculer_ratios(echantillon), resultats_car)

    assert len(jeu) == prix.shape[1]                          # la banque exclue a disparu
    assert set(jeu.loc[jeu["hors_echantillon"], "ticker"]) == {"SIVB", "SBNY", "FRC"}
    assert not jeu.loc[jeu["hors_echantillon"], "estimation"].any()

    donnees = preparer_donnees_regression(jeu)
    assert donnees["non_assures_c"].mean() == pytest.approx(0, abs=1e-12)
    assert donnees["perte_latente_c"].mean() == pytest.approx(0, abs=1e-12)
