"""Tests unitaires de src/rag/recherche.py (RRF, déduplication, contrat F6/F8)."""

from __future__ import annotations

import pytest

from src.rag import indexation, recherche
from src.rag.pertinence import ParametresPertinence
from src.rag.recherche_lexicale import IndexBM25
from tests.rag.test_embeddings import _FauxModeleE5
from tests.rag.test_indexation import _preparer_embeddings_test


def test_fusion_rrf_et_deduplication():
    sem = [
        {"id_chunk": "C1", "id_document": "D1", "page": 1, "titre": "T1", "organisme": "O", "date_publication": "2020", "texte": "mildiou tomate symptomes feuilles", "score": 0.9},
        {"id_chunk": "C2", "id_document": "D1", "page": 1, "titre": "T1", "organisme": "O", "date_publication": "2020", "texte": "mildiou tomate symptomes feuilles", "score": 0.89},
        {"id_chunk": "C3", "id_document": "D2", "page": 4, "titre": "T2", "organisme": "O", "date_publication": "2021", "texte": "alternariose anneaux concentriques", "score": 0.85},
    ]
    lex = [
        {"id_chunk": "C3", "id_document": "D2", "page": 4, "titre": "T2", "organisme": "O", "date_publication": "2021", "texte": "alternariose anneaux concentriques", "score_bm25": 6.0, "rang_bm25": 1},
    ]
    fusionnes = recherche.fusionner_rrf(sem, lex, rrf_k=60)
    assert len(fusionnes) == 3
    dedup = recherche._reduire_redondance_et_diversifier(fusionnes, top_k=5, seuil_jaccard=0.65, max_par_doc=2)
    ids = [d["id_chunk"] for d in dedup]
    assert "C2" not in ids  # Doublon quasi-identique supprimé


def test_recherche_hybride_et_contrat_agent_et_panne(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        recherche.recherche_rag("   ")

    vecteurs_path, corr_src, rapport_emb, chunks_jsonl = _preparer_embeddings_test(tmp_path, n=3, dim=4)
    idx_path = tmp_path / "agrismart.faiss"
    corr_dst = tmp_path / "idx_corr.jsonl"
    manifeste_path = tmp_path / "manifeste.json"
    rapport_idx = tmp_path / "rapport_idx.json"

    indexation.construire_index_faiss(
        vecteurs_path=vecteurs_path,
        correspondance_src=corr_src,
        rapport_emb_path=rapport_emb,
        chunks_jsonl=chunks_jsonl,
        index_path=idx_path,
        correspondance_dst=corr_dst,
        manifeste_path=manifeste_path,
        rapport_idx_path=rapport_idx,
    )
    idx, corr, _ = indexation.charger_index_et_correspondance(idx_path, corr_dst, manifeste_path)
    corr[0]["texte"] = "Le mildiou de la tomate provoque des taches brunes sur les feuilles."
    bm25 = IndexBM25(corr)
    modele = _FauxModeleE5(dim=4)

    cfg_test = recherche.ConfigurationRecherche(
        params_pertinence=ParametresPertinence(seuil_cosinus_min=0.4, seuil_bm25_min=0.4, ratio_chevauchement_lexical_min=0.1)
    )
    res = recherche.rechercher_passages(
        "Symptômes du mildiou de la tomate ?",
        mode="hybride",
        config=cfg_test,
        modele=modele,
        index_faiss=idx,
        correspondance=corr,
        index_bm25=bm25,
    )
    assert res["trouve"] is True
    assert len(res["passages"]) >= 1

    # Panne technique distincte de F8
    def panne(*args, **kwargs):
        raise FileNotFoundError("Index absent")

    monkeypatch.setattr(recherche, "_obtenir_index_faiss_en_memoire", panne)
    with pytest.raises(FileNotFoundError):
        recherche.recherche_rag("Mildiou de la tomate ?")
