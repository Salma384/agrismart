"""Tests unitaires de src/rag/reranking.py."""

from src.rag.reranking import reranker_candidats


def test_reranking_favorise_correspondance_classe_et_concepts():
    candidats = [
        {
            "id_chunk": "C1",
            "titre": "Guide général",
            "texte": "Arrosage des cultures en plein champ.",
            "score_rrf": 0.032,
            "score_cosinus": 0.85,
            "score_bm25": 10.0,
        },
        {
            "id_chunk": "C2",
            "titre": "Fiche Corynesporiose",
            "texte": "La corynesporiose (Corynespora cassiicola) provoque des taches en cible.",
            "score_rrf": 0.031,
            "score_cosinus": 0.86,
            "score_bm25": 18.0,
        },
    ]
    res = reranker_candidats(
        "Qu'est-ce que la corynesporiose ? (Corynespora cassiicola)",
        candidats,
        classes_detectees=["corynesporiose"],
    )
    assert res[0]["id_chunk"] == "C2"
    assert res[0]["score_rerank"] > res[1]["score_rerank"]


def test_reranking_liste_vide():
    assert reranker_candidats("mildiou ?", []) == []
