"""Tests unitaires de src/rag/embeddings.py (doubles locaux sans réseau)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.rag import embeddings


class _FauxTokenizer:
    def encode(self, texte: str, add_special_tokens: bool = True) -> list[int]:
        tokens = texte.split()
        return ([101] + list(range(len(tokens))) + [102]) if add_special_tokens else list(range(len(tokens)))


class _FauxModeleE5:
    def __init__(self, dim: int = 8, max_seq_length: int = 20):
        self._dim = dim
        self.max_seq_length = max_seq_length
        self.tokenizer = _FauxTokenizer()
        self.appels: list[list[str]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self._dim

    def encode(self, textes, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False):
        self.appels.append(list(textes))
        vecs = np.ones((len(textes), self._dim), dtype=np.float32)
        for i, t in enumerate(textes):
            vecs[i, 0] = float(len(t) % 10 + 1)
        if normalize_embeddings:
            normes = np.linalg.norm(vecs, axis=1, keepdims=True)
            vecs = vecs / normes
        return vecs


def test_prefixes_e5_sans_doublon():
    assert embeddings.prefixer_passage("mildiou") == "passage: mildiou"
    assert embeddings.prefixer_passage("passage: mildiou") == "passage: mildiou"
    assert embeddings.prefixer_requete("Quelle maladie ?") == "query: Quelle maladie ?"
    assert embeddings.prefixer_requete("query: Quelle maladie ?") == "query: Quelle maladie ?"
    with pytest.raises(ValueError):
        embeddings.prefixer_requete("   ")


def test_validation_vecteurs_nan_inf_et_norme():
    ok = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    assert embeddings.valider_vecteurs(ok, 2)["nombre_vecteurs"] == 2

    avec_nan = np.array([[np.nan, 0.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="NaN"):
        embeddings.valider_vecteurs(avec_nan)

    avec_inf = np.array([[np.inf, 0.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="infinies"):
        embeddings.valider_vecteurs(avec_inf)


def test_limite_tokens_redecoupage_tracable():
    tok = _FauxTokenizer()
    chunks = [{"id_chunk": "C1", "texte": " ".join(f"mot{i}" for i in range(45))}]
    segs = embeddings.verifier_et_decouper_selon_tokens(chunks, tok, max_seq_length=25)
    assert len(segs) > 1
    assert segs[0]["id_segment"] == "C1_S1"


def test_executer_et_verifier_embeddings_et_detection_obsolete(tmp_path):
    chunks_jsonl = tmp_path / "chunks.jsonl"
    vecteurs_npy = tmp_path / "vecteurs.npy"
    corr_jsonl = tmp_path / "correspondance.jsonl"
    rapport_json = tmp_path / "rapport_embeddings.json"

    chunk = {
        "id_chunk": "DOC001_P0001_C0001",
        "id_page": "DOC001_P0001",
        "id_document": "DOC001",
        "numero_chunk": 1,
        "titre": "Guide",
        "organisme": "FAO",
        "date_publication": "2020",
        "url": "https://example.org/a.pdf",
        "licence": "Public",
        "page": 1,
        "langue": "fr",
        "theme": "mildiou",
        "texte": "Symptômes du mildiou de la tomate.",
    }
    chunks_jsonl.write_text(json.dumps(chunk) + "\n", encoding="utf-8")

    faux_modele = _FauxModeleE5(dim=8, max_seq_length=128)
    rapport = embeddings.executer_embeddings(
        chunks_jsonl=chunks_jsonl,
        vecteurs_path=vecteurs_npy,
        correspondance_path=corr_jsonl,
        rapport_path=rapport_json,
        nom_modele="modele-test",
        batch_size=2,
        modele_injecte=faux_modele,
    )
    assert rapport["dimension"] == 8
    assert rapport["nombre_vecteurs"] == 1
    assert faux_modele.appels[0][0].startswith("passage: ")
    assert embeddings.verifier_embeddings(chunks_jsonl, vecteurs_npy, corr_jsonl, rapport_json)["valide"]

    # Modifier chunks.jsonl doit rendre les embeddings obsolètes
    chunks_jsonl.write_text(json.dumps({**chunk, "texte": "Modifié"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="obsolètes"):
        embeddings.verifier_embeddings(chunks_jsonl, vecteurs_npy, corr_jsonl, rapport_json)


def test_import_ne_telecharge_pas_modele(monkeypatch):
    import sentence_transformers

    def interdit(*args, **kwargs):
        raise AssertionError("Ne doit pas charger SentenceTransformer à l'import")

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", interdit)
    import importlib

    importlib.reload(embeddings)
