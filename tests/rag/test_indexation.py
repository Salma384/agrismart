"""Tests unitaires de src/rag/indexation.py (petit index FAISS synthétique)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.rag import indexation


def _preparer_embeddings_test(tmp_path: Path, n: int = 3, dim: int = 4):
    vecs = np.eye(max(n, dim), dtype=np.float32)[:n, :dim]
    vecteurs_path = tmp_path / "vecteurs.npy"
    np.save(vecteurs_path, vecs)

    corr_src = tmp_path / "emb_corr.jsonl"
    lignes = [
        {
            "position": i,
            "id_segment": f"DOC001_P0001_C000{i+1}",
            "id_chunk": f"DOC001_P0001_C000{i+1}",
            "id_page": "DOC001_P0001",
            "id_document": "DOC001",
            "titre": "Guide Tomate",
            "organisme": "FAO",
            "date_publication": "2020",
            "url": "https://example.org/a.pdf",
            "licence": "Public",
            "page": i + 1,
            "langue": "fr",
            "theme": "mildiou",
            "texte": f"Passage numéro {i+1}",
        }
        for i in range(n)
    ]
    corr_src.write_text("\n".join(json.dumps(l) for l in lignes), encoding="utf-8")

    chunks_jsonl = tmp_path / "chunks.jsonl"
    chunks_jsonl.write_text("chunk_dummy\n", encoding="utf-8")

    from src.rag.embeddings import calculer_sha256_fichier

    rapport_emb = tmp_path / "rapport_emb.json"
    rapport_emb.write_text(
        json.dumps(
            {
                "modele": "modele-test",
                "dimension": dim,
                "nombre_chunks_sources": n,
                "empreinte_chunks_sha256": calculer_sha256_fichier(chunks_jsonl),
            }
        ),
        encoding="utf-8",
    )
    return vecteurs_path, corr_src, rapport_emb, chunks_jsonl


def test_construction_recherche_et_rechargement_faiss(tmp_path):
    vecteurs_path, corr_src, rapport_emb, chunks_jsonl = _preparer_embeddings_test(tmp_path, n=3, dim=4)
    idx_path = tmp_path / "agrismart.faiss"
    corr_dst = tmp_path / "idx_corr.jsonl"
    manifeste_path = tmp_path / "manifeste.json"
    rapport_idx = tmp_path / "rapport_idx.json"

    rapport = indexation.construire_index_faiss(
        vecteurs_path=vecteurs_path,
        correspondance_src=corr_src,
        rapport_emb_path=rapport_emb,
        chunks_jsonl=chunks_jsonl,
        index_path=idx_path,
        correspondance_dst=corr_dst,
        manifeste_path=manifeste_path,
        rapport_idx_path=rapport_idx,
    )
    assert rapport["nombre_vecteurs"] == 3
    assert rapport["controles_integrite"]["ntotal_egal_vecteurs"] is True

    idx, corr, _ = indexation.charger_index_et_correspondance(idx_path, corr_dst, manifeste_path)
    requete = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    res = indexation.rechercher_vecteur(requete, idx, corr, top_k=5)  # < 5 passages dans le corpus
    assert len(res) == 3
    assert res[0]["page"] == 2
    assert res[0]["score"] == pytest.approx(1.0, abs=1e-5)

    with pytest.raises(ValueError, match="Dimension requête"):
        indexation.rechercher_vecteur(np.array([1.0, 0.0], dtype=np.float32), idx, corr)

    # Détection d'un index obsolète
    chunks_jsonl.write_text("modifie\n", encoding="utf-8")
    with pytest.raises(ValueError, match="obsolète"):
        indexation.verifier_index_faiss(idx_path, corr_dst, manifeste_path, vecteurs_path, chunks_jsonl)
