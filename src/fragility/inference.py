"""Inférence par simulation de Monte Carlo : permutation de Freedman-Lane et wild bootstrap HC3."""

import numpy as np

from fragility.config import GRAINE, N_BOOTSTRAP, N_PERMUTATIONS


def _modele_restreint(modele, variable: str):
    """Matrices du modèle complet et ajustement du modèle restreint (sans `variable`, H0 imposée)."""
    X = np.asarray(modele.model.exog)
    y = np.asarray(modele.model.endog)
    j = modele.model.exog_names.index(variable)
    Z = np.delete(X, j, axis=1)
    beta_z, *_ = np.linalg.lstsq(Z, y, rcond=None)
    ajuste_z = Z @ beta_z
    return X, y, j, ajuste_z, y - ajuste_z


def test_freedman_lane(modele, variable: str, n_simulations: int = N_PERMUTATIONS, graine: int = GRAINE):
    """Test par permutation de Freedman-Lane pour le coefficient de `variable` d'un modèle MCO.

    Renvoie la statistique t observée, le coefficient, les t simulés sous H0
    et la p-value unilatérale (gauche).
    """
    X, y, j, ajuste_z, residus_z = _modele_restreint(modele, variable)
    inverse_xtx = np.linalg.inv(X.T @ X)
    degres_liberte = len(y) - X.shape[1]

    def statistique_t(y_):
        beta = inverse_xtx @ X.T @ y_
        residus = y_ - X @ beta
        variance = residus @ residus / degres_liberte
        return beta[j] / np.sqrt(variance * inverse_xtx[j, j]), beta[j]

    t_observe, coef_observe = statistique_t(y)
    generateur = np.random.default_rng(graine)
    t_simules = np.array([statistique_t(ajuste_z + generateur.permutation(residus_z))[0]
                          for _ in range(n_simulations)])
    p_unilaterale = (np.sum(t_simules <= t_observe) + 1) / (n_simulations + 1)
    return t_observe, coef_observe, t_simules, p_unilaterale


def wild_bootstrap_hc3(modele, variable: str, n_simulations: int = N_BOOTSTRAP, graine: int = GRAINE):
    """Wild bootstrap restreint (poids de Rademacher) avec statistique t HC3 pour `variable`.

    Renvoie le t HC3 observé, les t simulés sous H0 et la p-value unilatérale (gauche).
    """
    X, y, j, ajuste_z, residus_z = _modele_restreint(modele, variable)
    inverse_xtx = np.linalg.inv(X.T @ X)
    a = inverse_xtx @ X.T                       # ligne j : poids de chaque banque dans beta_j
    levier = np.einsum("ij,ji->i", X, a)        # diag(X (X'X)^-1 X')

    def t_hc3(y_):
        beta = a @ y_
        residus = y_ - X @ beta
        variance_j = np.sum(a[j] ** 2 * (residus / (1 - levier)) ** 2)
        return beta[j] / np.sqrt(variance_j)

    t_observe = t_hc3(y)
    generateur = np.random.default_rng(graine)
    t_simules = np.array([t_hc3(ajuste_z + generateur.choice([-1.0, 1.0], size=len(y)) * residus_z)
                          for _ in range(n_simulations)])
    p_unilaterale = (np.sum(t_simules <= t_observe) + 1) / (n_simulations + 1)
    return t_observe, t_simules, p_unilaterale
