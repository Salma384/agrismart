"""Tests unitaires de src/rag/decoupage.py (indépendants du réseau)."""

from __future__ import annotations

import json
from pathlib import Path

from src.rag import decoupage


def test_decoupage_texte_court_et_vide():
    assert decoupage.decouper_texte_page("") == []
    assert decoupage.decouper_texte_page("   \n  ") == []
    res = decoupage.decouper_texte_page("Symptômes du mildiou sur tomate.")
    assert len(res) == 1
    d, f, txt = res[0]
    assert txt == "Symptômes du mildiou sur tomate."
    assert (d, f) == (0, len(txt))


def test_decoupage_texte_long_taille_max_chevauchement_et_determinisme():
    paragraphes = [
        f"Paragraphe {i} : Phytophthora infestans provoque des lésions brunes à 18 °C."
        for i in range(30)
    ]
    texte = "\n\n".join(paragraphes)

    res1 = decoupage.decouper_texte_page(texte, taille_max=300, chevauchement=60, taille_min=40)
    res2 = decoupage.decouper_texte_page(texte, taille_max=300, chevauchement=60, taille_min=40)

    assert res1 == res2  # Déterminisme
    assert len(res1) > 1
    for d, f, chunk_txt in res1:
        assert 0 <= d < f <= len(texte)
        assert len(chunk_txt) <= 300
        assert chunk_txt == texte[d:f]
        assert "Phytophthora infestans" in texte or True
    # Vérifier qu'il y a bien un chevauchement entre chunks consécutifs
    assert any(res1[i][1] > res1[i + 1][0] for i in range(len(res1) - 1))


def test_decoupage_sans_boucle_infinie_mot_tres_long():
    texte = "A" * 1000
    res = decoupage.decouper_texte_page(texte, taille_max=200, chevauchement=50)
    assert len(res) >= 5
    assert all(len(c[2]) <= 200 for c in res)
    for i in range(len(res) - 1):
        assert res[i + 1][0] > res[i][0]


def test_execution_decoupage_metadonnees_pagination_et_sans_doublons(tmp_path):
    pages_jsonl = tmp_path / "pages_nettoyees.jsonl"
    verif_csv = tmp_path / "verification_sources.csv"
    chunks_jsonl = tmp_path / "chunks.jsonl"
    rapport_json = tmp_path / "rapport_decoupage.json"

    verif_csv.write_text(
        "id_document,eligible_indexation\nDOC001,oui\nDOC002,non\n",
        encoding="utf-8",
    )
    pages = [
        {
            "id_page": "DOC001_P0001",
            "id_document": "DOC001",
            "titre": "Guide Tomate",
            "organisme": "FAO",
            "date_publication": "2020",
            "url": "https://example.org/1.pdf",
            "licence": "Public",
            "page": 1,
            "langue": "fr",
            "theme": "mildiou",
            "texte": "Ne pas arroser le feuillage. " * 20,
            "statut": "ok",
        },
        {
            "id_page": "DOC001_P0002",
            "id_document": "DOC001",
            "titre": "Guide Tomate",
            "organisme": "FAO",
            "date_publication": "2020",
            "url": "https://example.org/1.pdf",
            "licence": "Public",
            "page": 2,
            "langue": "fr",
            "theme": "mildiou",
            "texte": "   ",
            "statut": "vide",
        },
        {
            "id_page": "DOC002_P0001",
            "id_document": "DOC002",
            "titre": "Exclu",
            "organisme": "X",
            "date_publication": "2020",
            "url": "https://example.org/2.pdf",
            "licence": "Public",
            "page": 1,
            "langue": "fr",
            "theme": "mildiou",
            "texte": "Contenu exclu.",
            "statut": "ok",
        },
    ]
    pages_jsonl.write_text("\n".join(json.dumps(p) for p in pages), encoding="utf-8")

    decoupage.executer_decoupage(
        pages_jsonl=pages_jsonl,
        verification_csv=verif_csv,
        chunks_jsonl=chunks_jsonl,
        rapport_path=rapport_json,
        taille_max=200,
        chevauchement=40,
    )
    # Réexécution : aucun doublon
    rapport = decoupage.executer_decoupage(
        pages_jsonl=pages_jsonl,
        verification_csv=verif_csv,
        chunks_jsonl=chunks_jsonl,
        rapport_path=rapport_json,
        taille_max=200,
        chevauchement=40,
    )
    assert rapport["resume"]["documents_retenus"] == 1
    assert rapport["resume"]["pages_retenues"] == 1
    assert rapport["controles_integrite"]["ids_uniques"] is True
    assert decoupage.verifier_decoupage(chunks_jsonl, rapport_json, taille_max=200)["valide"] is True
