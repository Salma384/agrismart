"""Tests unitaires de src/rag/extraction.py (fixtures temporaires uniquement)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pymupdf
import pytest

from src.rag import collecte, extraction


def _creer_pdf_multipages(chemin: Path, textes_pages: list[str]) -> Path:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for txt in textes_pages:
        page = doc.new_page()
        if txt:
            page.insert_text((72, 72), txt)
    doc.save(chemin)
    doc.close()
    return chemin


def _ecrire_inventaire_et_verif(
    tmp_path: Path,
    lignes_inv: list[dict[str, str]],
    lignes_verif: list[dict[str, str]],
) -> tuple[Path, Path]:
    inv_path = tmp_path / "inventaire.csv"
    with inv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(collecte.COLONNES_ATTENDUES))
        w.writeheader()
        w.writerows(lignes_inv)

    verif_path = tmp_path / "verification_sources.csv"
    cols_verif = [
        "id_document", "statut_technique", "statut_metadonnees", "statut_pertinence",
        "statut_droits_utilisation", "statut_redistribution", "source_verification_droits",
        "date_verification", "eligible_indexation", "observations",
    ]
    with verif_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols_verif)
        w.writeheader()
        w.writerows(lignes_verif)

    return inv_path, verif_path


def _entree_inv(id_doc: str, statut: str = "verifie") -> dict[str, str]:
    return {
        "id_document": id_doc,
        "titre": f"Titre {id_doc}",
        "organisme": "FAO",
        "date_publication": "2024",
        "url": "https://example.org/doc.pdf",
        "licence": "Acces public",
        "nom_fichier": f"fao/{id_doc}.pdf",
        "langue": "fr",
        "theme": "mildiou",
        "date_consultation": "2026-12-29",
        "statut_verification": statut,
    }


def _entree_verif(id_doc: str, eligible: str = "oui") -> dict[str, str]:
    return {
        "id_document": id_doc,
        "statut_technique": "valide",
        "statut_metadonnees": "verifie",
        "statut_pertinence": "pertinent",
        "statut_droits_utilisation": "consultation_academique_publique",
        "statut_redistribution": "non_verifiee",
        "source_verification_droits": "Test",
        "date_verification": "2026-12-29",
        "eligible_indexation": eligible,
        "observations": "Test",
    }


def test_import_sans_effets_de_bord(monkeypatch):
    def interdiction(*args, **kwargs):
        raise AssertionError("Aucune extraction automatique à l'import")

    monkeypatch.setattr(pymupdf, "open", interdiction)
    import importlib

    importlib.reload(extraction)


def test_extraction_multipages_pagination_metadonnees_et_page_vide(tmp_path):
    corpus_dir = tmp_path / "raw"
    sortie_dir = tmp_path / "out"
    _creer_pdf_multipages(
        corpus_dir / "fao" / "DOC001.pdf",
        ["Page une sur le mildiou.", "", "Page trois sur Alternaria solani."],
    )
    inv_path, verif_path = _ecrire_inventaire_et_verif(
        tmp_path, [_entree_inv("DOC001")], [_entree_verif("DOC001", "oui")]
    )

    rapport = extraction.executer_extraction(
        chemin_csv=inv_path,
        verification_csv=verif_path,
        corpus_dir=corpus_dir,
        sortie_dir=sortie_dir,
    )
    assert rapport["resume"]["documents_autorises_traites"] == 1
    assert rapport["resume"]["pages_extraites"] == 3
    assert rapport["resume"]["pages_vides"] == 1

    lignes = [
        json.loads(l)
        for l in (sortie_dir / "pages_nettoyees.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [l["page"] for l in lignes] == [1, 2, 3]
    assert [l["id_page"] for l in lignes] == ["DOC001_P0001", "DOC001_P0002", "DOC001_P0003"]
    assert lignes[0]["titre"] == "Titre DOC001"
    assert lignes[1]["statut"] == "vide"

    bilan = extraction.verifier_extraction(sortie_dir)
    assert bilan["valide"] is True


def test_exclusion_documents_non_eligibles_et_gestion_erreurs(tmp_path):
    corpus_dir = tmp_path / "raw"
    sortie_dir = tmp_path / "out"
    _creer_pdf_multipages(corpus_dir / "fao" / "DOC001.pdf", ["Document valide."])
    _creer_pdf_multipages(corpus_dir / "fao" / "DOC002.pdf", ["Document exclu."])
    # DOC003 absent sur disque ; DOC004 corrompu
    corrompu = corpus_dir / "fao" / "DOC004.pdf"
    corrompu.parent.mkdir(parents=True, exist_ok=True)
    corrompu.write_bytes(b"NOT_A_PDF_CORRUPTED")

    inv_path, verif_path = _ecrire_inventaire_et_verif(
        tmp_path,
        [_entree_inv("DOC001"), _entree_inv("DOC002"), _entree_inv("DOC003"), _entree_inv("DOC004")],
        [_entree_verif("DOC001", "oui"), _entree_verif("DOC002", "non"), _entree_verif("DOC003", "oui"), _entree_verif("DOC004", "oui")],
    )

    rapport = extraction.executer_extraction(
        chemin_csv=inv_path,
        verification_csv=verif_path,
        corpus_dir=corpus_dir,
        sortie_dir=sortie_dir,
    )
    assert rapport["resume"]["documents_autorises_traites"] == 1
    assert rapport["resume"]["documents_exclus"] == 1
    assert rapport["resume"]["documents_en_erreur"] == 2
    assert len(rapport["erreurs"]) == 2


def test_reexecution_sans_doublons(tmp_path):
    corpus_dir = tmp_path / "raw"
    sortie_dir = tmp_path / "out"
    _creer_pdf_multipages(corpus_dir / "fao" / "DOC001.pdf", ["Contenu unique."])
    inv_path, verif_path = _ecrire_inventaire_et_verif(
        tmp_path, [_entree_inv("DOC001")], [_entree_verif("DOC001", "oui")]
    )

    extraction.executer_extraction(inv_path, verif_path, corpus_dir, sortie_dir)
    extraction.executer_extraction(inv_path, verif_path, corpus_dir, sortie_dir)

    bilan = extraction.verifier_extraction(sortie_dir)
    assert bilan["pages_nettoyees"] == 1


def test_filtrage_pages_autorisees_conserve_pagination_originale(tmp_path):
    corpus_dir = tmp_path / "raw"
    _creer_pdf_multipages(
        corpus_dir / "fao" / "DOC038.pdf",
        ["Page 1 ble.", "Page 2 tomate.", "Page 3 orge.", "Page 4 tomate."],
    )
    entree = collecte.EntreeInventaire(**_entree_inv("DOC038"))
    brutes, nettoyees, stats = extraction.extraire_document(
        entree, corpus_dir=corpus_dir, pages_autorisees=frozenset({2, 4})
    )
    assert stats["nb_pages"] == 4
    assert stats["pages_retenues"] == 2
    assert stats["pages_exclues_hors_sujet"] == 2
    assert [r["page"] for r in nettoyees] == [2, 4]
    assert [r["id_page"] for r in nettoyees] == ["DOC038_P0002", "DOC038_P0004"]
