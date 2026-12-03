import numpy as np
import pandas as pd
import pytest

from fragility.evenement import (
    calculer_car,
    calculer_rendements,
    estimer_modele_marche,
    etude_evenement,
    rendements_extremes,
)


@pytest.fixture
def marche_et_banque():
    """Banque simulée : R = 0,001 + 1,3 R_m + bruit, et +2 % de rendement anormal par jour du 09 au 31/03/2023."""
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2022-01-03", "2023-04-28")
    r_marche = pd.Series(rng.normal(0, 0.01, len(dates)), index=dates)
    bruit = pd.Series(rng.normal(0, 0.001, len(dates)), index=dates)
    choc = pd.Series(0.0, index=dates)
    choc.loc["2023-03-09":"2023-03-31"] = 0.02
    r_banque = 0.001 + 1.3 * r_marche + bruit + choc
    return r_banque, r_marche, choc


def test_rendements_simples():
    prix = pd.DataFrame({"A": [100.0, 110.0, 99.0]}, index=pd.bdate_range("2023-01-02", periods=3))
    r = calculer_rendements(prix)["A"]
    assert np.isnan(r.iloc[0])
    assert r.iloc[1] == pytest.approx(0.10)
    assert r.iloc[2] == pytest.approx(-0.10)


def test_rendements_sans_comblement_des_trous():
    prix = pd.DataFrame({"A": [100.0, np.nan, 120.0]}, index=pd.bdate_range("2023-01-02", periods=3))
    assert calculer_rendements(prix)["A"].isna().sum() == 3


def test_rendements_extremes():
    r = pd.DataFrame({"A": [0.01, -0.6, 0.5]})
    assert len(rendements_extremes(r)) == 2


def test_modele_de_marche_retrouve_les_parametres(marche_et_banque):
    r_banque, r_marche, _ = marche_et_banque
    modele = estimer_modele_marche(r_banque, r_marche, fin="2023-02-28", n=250)
    assert modele["n_obs"] == 250
    assert modele["alpha"] == pytest.approx(0.001, abs=2e-4)
    assert modele["beta"] == pytest.approx(1.3, abs=0.02)
    assert modele["r2"] > 0.99


def test_estimation_insuffisante_renvoie_nan(marche_et_banque):
    r_banque, r_marche, _ = marche_et_banque
    courte = r_banque.copy()
    courte.loc[:"2023-01-31"] = np.nan                    # moins de 120 séances avant le 28/02/2023
    modele = estimer_modele_marche(courte, r_marche, fin="2023-02-28", n=250)
    assert np.isnan(modele["beta"])
    assert modele["n_obs"] < 120


def test_car_egal_au_rendement_anormal_cumule(marche_et_banque):
    r_banque, r_marche, choc = marche_et_banque
    modele = estimer_modele_marche(r_banque, r_marche, fin="2023-02-28", n=250)
    car, n_seances, t, _ = calculer_car(r_banque, r_marche, modele, "2023-03-09", "2023-03-31")
    assert n_seances == len(choc.loc["2023-03-09":"2023-03-31"])
    assert car == pytest.approx(0.02 * n_seances, abs=0.01)
    assert t > 10


def test_bhar_rendement_compose(marche_et_banque):
    r_banque, r_marche, _ = marche_et_banque
    modele = {"alpha": 0.0, "beta": 1.0, "sigma": 0.01}
    _, _, _, bhar = calculer_car(r_banque, r_marche, modele, "2023-03-09", "2023-03-31")
    fenetre = slice("2023-03-09", "2023-03-31")
    attendu = np.prod(1 + r_banque.loc[fenetre]) - np.prod(1 + r_marche.loc[fenetre])
    assert bhar == pytest.approx(attendu)


def test_fenetre_vide_renvoie_nan(marche_et_banque):
    r_banque, r_marche, _ = marche_et_banque
    modele = {"alpha": 0.0, "beta": 1.0, "sigma": 0.01}
    car, n_seances, t, bhar = calculer_car(r_banque, r_marche, modele, "2024-01-01", "2024-01-31")
    assert n_seances == 0 and car == 0 and np.isnan(t) and np.isnan(bhar)


def test_etude_evenement_une_ligne_par_banque(marche_et_banque):
    r_banque, r_marche, _ = marche_et_banque
    rendements = pd.DataFrame({"A": r_banque, "B": r_banque * 0.5})
    resultat = etude_evenement(rendements, r_marche, {"car": ("2023-03-09", "2023-03-31")})
    assert list(resultat["ticker_cours"]) == ["A", "B"]
    assert {"alpha", "beta", "sigma", "car", "n_car", "t_car", "bhar"} <= set(resultat.columns)
