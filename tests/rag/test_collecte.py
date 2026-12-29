"""Tests unitaires de src/rag/collecte.py (fichiers temporaires et simulations réseau)."""

from __future__ import annotations

import csv
import io
import urllib.error
from pathlib import Path

import pymupdf
import pytest

from src.rag import collecte


def _creer_pdf_valide(chemin: Path, texte: str = "Mildiou de la tomate Phytophthora infestans.") -> Path:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), texte)
    doc.save(chemin)
    doc.close()
    return chemin


def _ecrire_csv(chemin: Path, lignes: list[dict[str, str]], colonnes=collecte.COLONNES_ATTENDUES) -> Path:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with chemin.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(colonnes))
        writer.writeheader()
        for ligne in lignes:
            writer.writerow(ligne)
    return chemin


def _ligne_modele(id_doc: str = "DOC001", url: str = "https://example.org/doc.pdf", statut: str = "verifie") -> dict[str, str]:
    return {
        "id_document": id_doc,
        "titre": "Guide tomate",
        "organisme": "FAO",
        "date_publication": "2024",
        "url": url,
        "licence": "Acces public",
        "nom_fichier": f"fao/{id_doc}.pdf",
        "langue": "fr",
        "theme": "mildiou",
        "date_consultation": "2026-12-29",
        "statut_verification": statut,
    }


def test_import_ne_declenche_aucun_acces_reseau(monkeypatch):
    def interdiction(*args, **kwargs):
        raise AssertionError("Accès réseau interdit à l'import")

    monkeypatch.setattr("urllib.request.urlopen", interdiction)
    import importlib

    importlib.reload(collecte)


def test_lecture_et_validation_colonnes(tmp_path):
    csv_ok = _ecrire_csv(tmp_path / "ok.csv", [_ligne_modele()])
    entrees = collecte.charger_inventaire(csv_ok)
    assert len(entrees) == 1
    assert entrees[0].id_document == "DOC001"

    csv_bad = _ecrire_csv(tmp_path / "bad.csv", [], colonnes=("id_document", "titre"))
    with pytest.raises(ValueError, match="Colonnes manquantes"):
        collecte.charger_inventaire(csv_bad)


def test_detection_ids_dupliques_et_url_invalide(tmp_path):
    csv_dup = _ecrire_csv(tmp_path / "dup.csv", [_ligne_modele("DOC001"), _ligne_modele("DOC001")])
    with pytest.raises(ValueError, match="dupliqué"):
        collecte.charger_inventaire(csv_dup)

    csv_url = _ecrire_csv(tmp_path / "url.csv", [_ligne_modele("DOC001", url="ftp://invalid.org/a.pdf")])
    with pytest.raises(ValueError, match="URL invalide"):
        collecte.charger_inventaire(csv_url)


def test_validation_pdf_correct_et_rejet_faux_pdf(tmp_path):
    pdf_ok = _creer_pdf_valide(tmp_path / "valide.pdf")
    analyse_ok = collecte.analyser_pdf(pdf_ok)
    assert analyse_ok["valide"] is True
    assert analyse_ok["nb_pages"] == 1
    assert analyse_ok["texte_extractible"] is True
    assert len(analyse_ok["sha256"]) == 64

    faux_pdf = tmp_path / "faux.pdf"
    faux_pdf.write_text("<html><body>Erreur 404</body></html>", encoding="utf-8")
    analyse_faux = collecte.analyser_pdf(faux_pdf)
    assert analyse_faux["valide"] is False
    assert "HTML" in analyse_faux["erreur"]


def test_detection_doublons_sha256_et_verification_locale(tmp_path):
    corpus_dir = tmp_path / "raw"
    _creer_pdf_valide(corpus_dir / "fao" / "DOC001.pdf", texte="Contenu identique pour test.")
    _creer_pdf_valide(corpus_dir / "fao" / "DOC002.pdf", texte="Contenu identique pour test.")
    # On copie exactement les octets pour garantir le même SHA-256
    (corpus_dir / "fao" / "DOC002.pdf").write_bytes((corpus_dir / "fao" / "DOC001.pdf").read_bytes())

    csv_path = _ecrire_csv(
        tmp_path / "inv.csv",
        [_ligne_modele("DOC001"), _ligne_modele("DOC002")],
    )
    rapport_path = tmp_path / "rapport.json"
    rapport = collecte.executer_collecte(
        chemin_csv=csv_path,
        corpus_dir=corpus_dir,
        rapport_path=rapport_path,
        verifier_seulement=True,
    )
    assert rapport["resume"]["valides_localement"] == 2
    assert rapport["resume"]["doublons_sha256"] == 1
    assert rapport_path.exists()


def test_gestion_fichier_existant_sans_ecrasement(tmp_path, monkeypatch):
    cible = _creer_pdf_valide(tmp_path / "existant.pdf", texte="Original intact.")
    avant = cible.read_bytes()

    def ne_doit_pas_telecharger(*args, **kwargs):
        raise AssertionError("Ne doit pas appeler urlopen si le fichier valide existe déjà")

    monkeypatch.setattr("urllib.request.urlopen", ne_doit_pas_telecharger)
    res = collecte.telecharger_fichier("https://example.org/doc.pdf", cible)
    assert res["statut"] == "deja_present"
    assert cible.read_bytes() == avant


def test_gestion_erreur_telechargement_et_nettoyage(tmp_path, monkeypatch):
    cible = tmp_path / "echec.pdf"

    def erreur_http(*args, **kwargs):
        raise urllib.error.HTTPError("https://example.org/doc.pdf", 404, "Not Found", {}, None)

    monkeypatch.setattr("urllib.request.urlopen", erreur_http)
    res = collecte.telecharger_fichier(
        "https://example.org/doc.pdf", cible, max_tentatives=1
    )
    assert res["statut"] == "erreur_reseau"
    assert not cible.exists()
    assert not cible.with_suffix(".pdf.part").exists()
