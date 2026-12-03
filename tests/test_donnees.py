import numpy as np
import pandas as pd
import pytest

from fragility import donnees
from fragility.donnees import (
    banque_principale,
    charger_donnees,
    diagnostiquer_couverture,
    est_etat_us,
    normaliser_nom,
    sauvegarder_donnees,
    telecharger_tiingo,
    tronquer,
)


@pytest.mark.parametrize("brut, attendu", [
    ("WESTERN ALLIANCE BCORP", "WESTERN ALLIANCE BANCORP"),
    ("Western Alliance Bancorporation", "WESTERN ALLIANCE BANCORP"),
    ("ASSOCIATED BANC-CORP", "ASSOCIATED BANCORP"),
    ("BANK OF AMERICA CORP /DE/", "BANK OF AMERICA"),
    ("FIRST INTRST BANCSYSTEM", "FIRST INTERSTATE BANCSYSTEM"),
    ("CITIZENS FINL SERVICES INC", "CITIZENS FINANCIAL SERVICES"),
    ("JONES BANCSHARES L P", "JONES BANCSHARES"),
    ("ZIONS BCORP N A", "ZIONS BANCORP"),
    ("ZIONS BANCORPORATION, NATIONAL ASSOCIATION /UT/", "ZIONS BANCORP"),
])
def test_normalisation_des_noms(brut, attendu):
    assert normaliser_nom(brut) == attendu


@pytest.mark.parametrize("code, attendu", [("NY", True), ("CA", True), ("A1", False), ("X", False), (None, False)])
def test_etat_americain(code, attendu):
    assert est_etat_us(code) is attendu


def test_banque_principale_une_ligne_par_groupe():
    univers = pd.DataFrame({
        "CERT": ["1", "2", "3"], "NAME": ["Petite", "Grande", "Seule"], "ASSET": ["10", "90", "50"],
        "RSSDHCR": ["7", "7", "0"], "NAMEHCR": ["Holding", "Holding", ""],
    })
    groupes = banque_principale(univers)
    assert list(groupes["NAME"]) == ["Grande", "Seule"]
    assert list(groupes["nom_groupe"]) == ["Holding", "Seule"]
    assert groupes.loc[groupes["NAME"] == "Seule", "groupe"].item() == -3


def test_couverture_complet_partiel_absent():
    dates = pd.bdate_range("2022-01-03", "2023-04-28")
    marche = pd.Series(1.0, index=dates)
    prix = pd.DataFrame({"COMPLET": 1.0, "PARTIEL": 1.0, "ABSENT": np.nan}, index=dates)
    prix.loc["2023-03-10":, "PARTIEL"] = np.nan              # comme Signature
    statut = diagnostiquer_couverture(prix, marche)["statut"]
    assert statut.to_dict() == {"COMPLET": "complet", "PARTIEL": "partiel", "ABSENT": "absent"}


def test_troncature_a_la_derniere_cotation():
    serie = pd.Series(1.0, index=pd.bdate_range("2023-04-20", "2023-05-05"))
    assert tronquer(serie, "FRC").index.max() == pd.Timestamp("2023-04-28")
    assert tronquer(serie, "WAL").equals(serie)


def test_tiingo_alias_troncature_et_arret_a_la_limite(monkeypatch):
    appels = []

    def faux_cours(symbole, debut, fin):
        appels.append(symbole)
        if symbole == "LIMITE":
            raise donnees.LimiteTiingo("429")
        return pd.Series(1.0, index=pd.bdate_range("2023-03-01", "2023-05-31"), name=symbole)

    monkeypatch.setattr(donnees, "cours_tiingo", faux_cours)
    prix, fiches = telecharger_tiingo(["FRC", "SIVB", "LIMITE", "APRES"], "2023-03-01", "2023-05-31", pause=0,
                                      alias={"FRC": "FRCB", "LIMITE": "LIMITE"})
    assert appels == ["FRCB", "SIVB", "LIMITE"]                # arrêt propre : APRES n'est pas demandé
    assert list(prix.columns) == ["FRC", "SIVB"]
    assert str(fiches.loc["FRC", "dernier_cours"]) == "2023-04-28"
    assert str(fiches.loc["SIVB", "dernier_cours"]) == "2023-03-09"


def test_identifiant_absent_message_clair(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TIINGO_API_KEY", raising=False)
    with pytest.raises(KeyError, match="TIINGO_API_KEY"):
        donnees.variable_environnement("TIINGO_API_KEY")


def test_sauvegarde_et_relecture(tmp_path, donnees_simulees):
    echantillon, prix, marche = donnees_simulees
    sauvegarder_donnees(tmp_path, echantillon, prix, marche)
    e, p, m = charger_donnees(tmp_path)
    assert e.shape == echantillon.shape
    assert p.shape == prix.shape and m.shape == marche.shape


def test_relecture_refuse_des_fichiers_incoherents(tmp_path, donnees_simulees):
    echantillon, prix, marche = donnees_simulees
    sauvegarder_donnees(tmp_path, echantillon, prix.drop(columns="B010"), marche)
    with pytest.raises(ValueError, match="ne correspondent pas"):
        charger_donnees(tmp_path)
