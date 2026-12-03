import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from fragility.inference import test_freedman_lane as freedman_lane
from fragility.inference import wild_bootstrap_hc3


def simuler(effet: float, n: int = 150, graine: int = 3):
    """y = effet × x + 0,5 z + erreurs hétéroscédastiques (variance croissante avec |z|)."""
    rng = np.random.default_rng(graine)
    x, z = rng.normal(size=n), rng.normal(size=n)
    y = effet * x + 0.5 * z + rng.normal(size=n) * (0.5 + np.abs(z))
    return smf.ols("y ~ x + z", data=pd.DataFrame({"y": y, "x": x, "z": z})).fit()


def test_t_freedman_lane_egal_au_t_des_mco():
    modele = simuler(-0.3)
    t, coef, _, _ = freedman_lane(modele, "x", n_simulations=10)
    assert t == pytest.approx(modele.tvalues["x"], rel=1e-10)
    assert coef == pytest.approx(modele.params["x"], rel=1e-10)


def test_t_wild_bootstrap_egal_au_t_hc3_de_statsmodels():
    modele = simuler(-0.3)
    hc3 = modele.model.fit(cov_type="HC3")
    t, _, _ = wild_bootstrap_hc3(modele, "x", n_simulations=10)
    assert t == pytest.approx(hc3.tvalues["x"], rel=1e-10)


@pytest.mark.parametrize("test", [freedman_lane, wild_bootstrap_hc3])
def test_effet_fort_p_value_minimale(test):
    resultat = test(simuler(-1.0), "x", n_simulations=199)
    assert resultat[-1] == pytest.approx(1 / 200)


@pytest.mark.parametrize("test", [freedman_lane, wild_bootstrap_hc3])
def test_sans_effet_p_value_non_significative(test):
    resultat = test(simuler(0.0), "x", n_simulations=199)
    assert resultat[-1] > 0.05


@pytest.mark.parametrize("test", [freedman_lane, wild_bootstrap_hc3])
def test_reproductible_avec_la_meme_graine(test):
    modele = simuler(-0.2)
    p1 = test(modele, "x", n_simulations=99, graine=7)[-1]
    p2 = test(modele, "x", n_simulations=99, graine=7)[-1]
    assert p1 == p2
    assert 0 < p1 <= 1
