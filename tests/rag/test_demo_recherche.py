"""Tests unitaires de src/rag/demo_recherche.py (sans accès réseau)."""

from __future__ import annotations

import numpy as np
import pytest

from src.rag import demo_recherche, indexation
from tests.rag.test_embeddings import _FauxModeleE5
from tests.rag.test_indexation import _preparer_embeddings_test


def test_recherche_unique_question_vide_et_index_absent(tmp_path):
    with pytest.raises(FileNotFoundError):
        indexation.charger_index_et_correspondance(
            tmp_path / "absent.faiss",
            tmp_path / "absent.jsonl",
            tmp_path / "absent_m.json",
        )

    vecteurs_path, corr_src, rapport_emb, chunks_jsonl = _preparer_embeddings_test(tmp_path, n=2, dim=4)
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
    modele = _FauxModeleE5(dim=4)

    with pytest.raises(ValueError, match="vide"):
        demo_recherche.executer_recherche_unique("   ", modele, idx, corr)

    res = demo_recherche.executer_recherche_unique("Quelle est la capitale du Japon ?", modele, idx, corr, top_k=5)
    assert len(res["resultats"]) == 2
    assert set(res["resultats"][0].keys()) >= {"rang", "score", "id_document", "id_chunk", "titre", "page", "extrait"}


def test_benchmark_demo_recherche(tmp_path):
    vecteurs_path, corr_src, rapport_emb, chunks_jsonl = _preparer_embeddings_test(tmp_path, n=3, dim=4)
    idx_path = tmp_path / "agrismart.faiss"
    corr_dst = tmp_path / "idx_corr.jsonl"
    manifeste_path = tmp_path / "manifeste.json"
    rapport_idx = tmp_path / "rapport_idx.json"
    sortie_bench = tmp_path / "bench.json"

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

    modele = _FauxModeleE5(dim=4)
    rapport = demo_recherche.executer_benchmark(
        questions=("Question 1", "Question 2"),
        index_path=idx_path,
        correspondance_path=corr_dst,
        manifeste_path=manifeste_path,
        sortie_json=sortie_bench,
        modele_injecte=modele,
    )
    assert len(rapport["recherches"]) == 2
    assert sortie_bench.exists()
