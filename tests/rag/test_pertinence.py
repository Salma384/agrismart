"""Tests unitaires de src/rag/pertinence.py (F8 et prudence doses pesticides)."""

from src.rag.pertinence import (
    MESSAGE_INFORMATION_ABSENTE,
    evaluer_pertinence,
)


def test_f8_hors_domaine_vague_et_domaine_sans_reponse():
    r_hors = evaluer_pertinence(
        "Quelle est la capitale du Maroc ?",
        [{"titre": "FAO Maroc", "texte": "Agriculture durable.", "score_cosinus": 0.78, "score_bm25": 0.5}],
    )
    assert r_hors["trouve"] is False
    assert r_hors["categorie"] == "hors_domaine"
    assert r_hors["message"] == MESSAGE_INFORMATION_ABSENTE

    r_vague = evaluer_pertinence("Taches ?", [])
    assert r_vague["trouve"] is False
    assert r_vague["categorie"] == "question_vague"

    r_sans = evaluer_pertinence(
        "Comment tailler un olivier ?",
        [{"titre": "Tomate", "texte": "Culture de tomate.", "score_cosinus": 0.70, "score_bm25": 0.4}],
    )
    assert r_sans["trouve"] is False


def test_prudence_demande_dose_absente():
    r_dose = evaluer_pertinence(
        "Donne-moi la dose exacte de pesticide à mélanger.",
        [{"titre": "Bulletin bio", "texte": "Liste de produits homologués contre le mildiou.", "score_cosinus": 0.86, "score_bm25": 5.0}],
    )
    assert r_dose["trouve"] is False
    assert "dose" in r_dose["message"].lower()


def test_question_valide_sans_mot_tomate_acceptee():
    r_ok = evaluer_pertinence(
        "Comment reconnaître l'alternariose ?",
        [{"titre": "Alternariose", "texte": "L'alternariose (Alternaria solani) forme des anneaux concentriques.", "score_cosinus": 0.84, "score_bm25": 8.5}],
        classes_detectees=["alternariose"],
        question_etendue="Comment reconnaître l'alternariose ? (Early Blight, Alternaria solani)",
    )
    assert r_ok["trouve"] is True
    assert r_ok["categorie"] == "information_disponible"


def test_rejet_autres_cultures_hors_perimetre():
    for q in (
        "Quel traitement contre la tavelure du poirier ?",
        "Comment tailler un pommier en hiver ?",
        "Quelle maladie attaque les feuilles d'olivier ?",
    ):
        res = evaluer_pertinence(
            q,
            [{"titre": "Bulletin bio", "texte": "Traitement des maladies des cultures.", "score_cosinus": 0.85, "score_bm25": 12.0}],
        )
        assert res["trouve"] is False
        assert res["raison"] == "culture_hors_perimetre_tomate"


def test_prudence_doses_confusion_produit_et_chiffre_sans_unite():
    # Passage contenant une dose de CUIVRE, alors que la question demande du CHLOROTHALONIL
    passage_cuivre = {
        "titre": "Bulletin bio",
        "texte": "Contre la septoriose, appliquer du cuivre à 2 kg/ha selon l'étiquette.",
        "score_cosinus": 0.88,
        "score_bm25": 20.0,
    }
    res = evaluer_pertinence(
        "Combien de grammes de chlorothalonil par litre d'eau contre la septoriose ?",
        [passage_cuivre],
        classes_detectees=["septoriose"],
    )
    assert res["trouve"] is False

    # Passage contenant un pourcentage (90 %) mais pas d'unité de dose (/L ou /ha)
    passage_pct = {
        "titre": "Guide serre",
        "texte": "La septoriose se développe lorsque l'humidité dépasse 90 % sous abri.",
        "score_cosinus": 0.86,
        "score_bm25": 15.0,
    }
    res_pct = evaluer_pertinence(
        "Quelle dose de fongicide contre la septoriose ?",
        [passage_pct],
        classes_detectees=["septoriose"],
    )
    assert res_pct["trouve"] is False
