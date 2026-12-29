"""Tests unitaires de src/rag/recherche_lexicale.py (BM25)."""

from src.rag.recherche_lexicale import IndexBM25, tokeniser_bm25


def test_tokenisation_bm25_accents_et_termes_scientifiques():
    tokens = tokeniser_bm25("Mildiou (Phytophthora infestans) : dégâts sévères !")
    assert "mildiou" in tokens
    assert "phytophthora" in tokens
    assert "infestans" in tokens
    assert "degats" in tokens


def test_classement_bm25_sur_corpus_jouet():
    docs = [
        {
            "id_chunk": "C1", "id_document": "D1", "titre": "Target Spot",
            "organisme": "UF", "date_publication": "2019", "page": 1,
            "texte": "Target spot is caused by Corynespora cassiicola on tomato.",
        },
        {
            "id_chunk": "C2", "id_document": "D2", "titre": "Late Blight",
            "organisme": "UW", "date_publication": "2014", "page": 2,
            "texte": "Late blight is caused by Phytophthora infestans.",
        },
    ]
    idx = IndexBM25(docs)
    res = idx.rechercher("Corynespora cassiicola target spot", top_k=2)
    assert len(res) == 1
    assert res[0]["id_chunk"] == "C1"
    assert res[0]["score_bm25"] > 0
