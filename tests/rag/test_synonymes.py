"""Tests unitaires de src/rag/synonymes.py."""

from src.rag.synonymes import etendre_requete_synonymes


def test_synonymes_fr_en_et_noms_scientifiques():
    res = etendre_requete_synonymes("Qu'est-ce que la corynesporiose ?")
    assert "corynesporiose" in res["classes_detectees"]
    termes_min = [t.lower() for t in res["termes_expansion"]]
    assert "target spot" in termes_min
    assert "corynespora cassiicola" in termes_min
    assert res["question_etendue"].startswith("Qu'est-ce que la corynesporiose ?")


def test_distinction_virus_tomv_tmv_tobrfv():
    r_tomv = etendre_requete_synonymes("Symptômes du ToMV sur tomate")
    assert "tomv" in r_tomv["classes_detectees"]
    assert "tobrfv" not in r_tomv["classes_detectees"]
    assert "tmv" not in r_tomv["classes_detectees"]

    r_tobrfv = etendre_requete_synonymes("Prévention du ToBRFV")
    assert "tobrfv" in r_tobrfv["classes_detectees"]
    assert "tomv" not in r_tobrfv["classes_detectees"]


def test_symptome_general_ne_declenche_pas_diagnostic():
    res = etendre_requete_synonymes("Mes feuilles sont jaunes depuis 3 jours, ne pas traiter ?")
    assert res["classes_detectees"] == []
    assert "ne pas traiter" in res["question_etendue"]


def test_expansion_concepts_generaux_multilingues():
    res = etendre_requete_synonymes("Pourquoi éviter l'aspersion en serre ?")
    termes = [t.lower() for t in res["termes_expansion"]]
    assert "overhead irrigation" in termes
    assert "greenhouse" in termes
