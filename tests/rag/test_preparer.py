"""Tests unitaires de src/rag/preparer.py (sans accès réseau ni modèle réel)."""

from __future__ import annotations

import json
from pathlib import Path

from src.rag import preparer


def test_verifier_pipeline_complet_mocke(monkeypatch):
    monkeypatch.setattr(preparer, "executer_collecte", lambda verifier_seulement=True: {"resume": {"valides_localement": 2}})
    monkeypatch.setattr(preparer, "verifier_extraction", lambda: {"valide": True, "pages_nettoyees": 10})
    monkeypatch.setattr(preparer, "verifier_decoupage", lambda: {"valide": True, "nombre_total_chunks": 20})
    monkeypatch.setattr(preparer, "verifier_embeddings", lambda: {"valide": True, "nombre_vecteurs": 20})
    monkeypatch.setattr(preparer, "verifier_index_faiss", lambda: {"valide": True, "nombre_vecteurs": 20})

    bilan = preparer.verifier_pipeline_complet()
    assert bilan["valide"] is True
    assert bilan["indexation"]["nombre_vecteurs"] == 20


def test_preparer_pipeline_complet_orchestration(tmp_path, monkeypatch):
    monkeypatch.setattr(preparer, "executer_collecte", lambda verifier_seulement=False: {"resume": {"valides_localement": 2}})
    monkeypatch.setattr(preparer, "executer_extraction", lambda: {"resume": {"pages_extraites": 10}})
    monkeypatch.setattr(preparer, "executer_decoupage", lambda: {"resume": {"nombre_total_chunks": 20}})
    monkeypatch.setattr(
        preparer,
        "executer_embeddings",
        lambda hors_ligne=False: {"modele": "e5-small", "dimension": 384, "nombre_vecteurs": 20},
    )
    monkeypatch.setattr(
        preparer,
        "construire_index_faiss",
        lambda reconstruire=False: {"type_index": "IndexFlatIP", "nombre_vecteurs": 20, "controles_integrite": {"ok": True}},
    )

    rapport_path = tmp_path / "rapport_prep.json"
    rapport = preparer.preparer_pipeline_complet(rapport_path=rapport_path)
    assert rapport["indexation"]["nombre_vecteurs"] == 20
    assert rapport_path.exists()
    assert json.loads(rapport_path.read_text(encoding="utf-8"))["embeddings"]["dimension"] == 384
