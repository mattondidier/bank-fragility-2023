"""Chaîne complète sur données simulées : de data/ aux tableaux de résultats et aux figures."""

import pytest

from fragility.__main__ import main
from fragility.config import HORS_ECHANTILLON
from fragility.pipeline import ecrire_resultats, executer_analyse, tracer_figures_principales


@pytest.fixture
def resultats(dossier_donnees):
    return executer_analyse(dossier_donnees, n_permutations=99, n_bootstrap=99)


def test_audit_de_robustesse_complet(resultats):
    bilan = resultats["bilan"]
    assert len(resultats["specifications"]) == 13
    assert bilan["total"].tolist() == [15, 13, 13, 13]          # H1 : 13 spécifications + 2 tests par simulation
    assert bilan.iloc[0]["validees"] >= 12                       # effet simulé fort sur les dépôts non assurés


def test_echantillon_d_estimation(resultats):
    donnees = resultats["donnees_regression"]
    assert not donnees["ticker"].isin(HORS_ECHANTILLON).any()
    # CAR long : la banque radiée avant le 05/05/2023 est exclue de cette seule variante
    assert resultats["specifications"]["CAR long (HC3)"].nobs == len(donnees) - 1


def test_test_hors_echantillon(resultats):
    comparaison = resultats["comparaison_classements"]
    assert list(comparaison.index) == ["MCO", "Huber", "Dépôts non assurés seuls"]
    assert (comparaison[[f"rang {t}" for t in HORS_ECHANTILLON]] <= 10).all().all()


def test_ecriture_des_resultats(resultats, tmp_path):
    fichiers = ecrire_resultats(resultats, tmp_path / "resultats")
    assert len(fichiers) == 6 and all(f.exists() for f in fichiers)


def test_figures_principales(resultats, tmp_path):
    fichiers = tracer_figures_principales(resultats, tmp_path / "figures")
    assert [f.name for f in fichiers] == ["6_loess.png", "7_permutation_h1.png", "8_hors_echantillon.png"]


def test_ligne_de_commande(dossier_donnees, tmp_path, capsys):
    main(["--donnees", str(dossier_donnees), "--resultats", str(tmp_path / "resultats"), "--rapide"])
    sortie = capsys.readouterr().out
    assert "Nombre de spécifications où l'hypothèse est validée" in sortie
    assert (tmp_path / "resultats" / "synthese.csv").exists()
