"""Tests unitaires de src/rag/fiche_pdf.py (20 tests F15 sans réseau)."""

from __future__ import annotations

import io
from pathlib import Path

import pymupdf
import pytest
from PIL import Image

from src.rag import fiche_pdf
from src.rag.schemas import Citation, DonneesFichePDF


def _image_jpeg_bytes(largeur: int = 120, hauteur: int = 80) -> bytes:
    img = Image.new("RGB", (largeur, hauteur), color=(40, 120, 60))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _image_png_bytes(largeur: int = 80, hauteur: int = 120) -> bytes:
    img = Image.new("RGB", (largeur, hauteur), color=(60, 140, 80))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _donnees_base(**kwargs) -> DonneesFichePDF:
    defaut = {
        "diagnostic": "Mildiou",
        "score_confiance": 0.82,
        "conseils": ["Aérer la serre et supprimer les feuilles atteintes."],
        "dates_controle": ["2027-01-05"],
        "sources": [Citation(titre="Guide Tomate", date="2023-06-20", page=5, id_document="DOC036")],
        "photo_octets": _image_jpeg_bytes(),
        "culture": "Tomate",
    }
    defaut.update(kwargs)
    return DonneesFichePDF(**defaut)


def _texte_pdf(octets: bytes) -> tuple[int, int, str]:
    with pymupdf.open(stream=octets, filetype="pdf") as doc:
        nb_pages = len(doc)
        nb_images = sum(len(p.get_images()) for p in doc)
        texte = "\n".join(p.get_text("text") for p in doc)
    return nb_pages, nb_images, texte


def test_01_generation_pdf_valide():
    octets = fiche_pdf.generer_fiche_pdf(_donnees_base())
    assert octets.startswith(b"%PDF-")


def test_02_retour_octets_pdf():
    octets = fiche_pdf.generer_fiche_pdf(_donnees_base())
    assert isinstance(octets, bytes) and len(octets) > 1000


def test_03_presence_photo_jpeg_et_png():
    _, nb_img_jpg, _ = _texte_pdf(fiche_pdf.generer_fiche_pdf(_donnees_base(photo_octets=_image_jpeg_bytes())))
    _, nb_img_png, _ = _texte_pdf(fiche_pdf.generer_fiche_pdf(_donnees_base(photo_octets=_image_png_bytes())))
    assert nb_img_jpg >= 1
    assert nb_img_png >= 1


def test_04_presence_diagnostic():
    _, _, txt = _texte_pdf(fiche_pdf.generer_fiche_pdf(_donnees_base(diagnostic="Alternariose sévère")))
    assert "Alternariose sévère" in txt


def test_05_conversion_confiance_pourcentage():
    _, _, txt = _texte_pdf(fiche_pdf.generer_fiche_pdf(_donnees_base(score_confiance=0.823)))
    assert "82.3 %" in txt


def test_06_presence_conseils():
    _, _, txt = _texte_pdf(fiche_pdf.generer_fiche_pdf(_donnees_base(conseils=["Privilégier le goutte-à-goutte."])))
    assert "goutte-à-goutte" in txt


def test_07_presence_dates_controle():
    _, _, txt = _texte_pdf(fiche_pdf.generer_fiche_pdf(_donnees_base(dates_controle=["2027-02-10"])))
    assert "2027-02-10" in txt


def test_08_presence_references():
    _, _, txt = _texte_pdf(fiche_pdf.generer_fiche_pdf(_donnees_base()))
    assert "Guide Tomate" in txt and "2023-06-20" in txt and "page 5" in txt


def test_09_gestion_accents_et_echappement_xml():
    _, _, txt = _texte_pdf(
        fiche_pdf.generer_fiche_pdf(
            _donnees_base(conseils=["Éviter l'excès d'humidité <80%> & protéger les feuilles."])
        )
    )
    assert "Éviter" in txt
    assert "<80%>" in txt


def test_10_deduplication_sources():
    c = Citation(titre="Guide Tomate", date="2023", page=2, id_document="DOC036")
    _, _, txt = _texte_pdf(fiche_pdf.generer_fiche_pdf(_donnees_base(sources=[c, c])))
    assert txt.count("[1]") == 1
    assert "[2]" not in txt


def test_11_url_incorrecte_ignoree_sans_erreur():
    octets = fiche_pdf.generer_fiche_pdf(
        _donnees_base(urls_sources={"DOC036": "javascript:alert(1)"})
    )
    _, _, txt = _texte_pdf(octets)
    assert "Lien officiel" not in txt


def test_12_photo_absente():
    _, nb_img, txt = _texte_pdf(
        fiche_pdf.generer_fiche_pdf(_donnees_base(photo_octets=None, chemin_photo="/inexistant/img.jpg"))
    )
    assert nb_img == 0
    assert "introuvable" in txt.lower()


def test_13_image_corrompue():
    _, nb_img, txt = _texte_pdf(
        fiche_pdf.generer_fiche_pdf(_donnees_base(photo_octets=b"PAS_UNE_IMAGE"))
    )
    assert nb_img == 0
    assert "corrompue" in txt.lower() or "illisible" in txt.lower()


def test_14_donnees_incompletes_mode_partiel():
    d = DonneesFichePDF(
        diagnostic="Information insuffisante",
        score_confiance=None,
        conseils=[],
        dates_controle=[],
        sources=[],
        est_partiel=True,
    )
    _, _, txt = _texte_pdf(fiche_pdf.generer_fiche_pdf(d))
    assert "Fiche partielle" in txt
    assert "Date de prochain contrôle non disponible" in txt


def test_15_diagnostic_incertain():
    _, _, txt = _texte_pdf(fiche_pdf.generer_fiche_pdf(_donnees_base(doute_diagnostic=True)))
    assert "Diagnostic incertain" in txt


def test_16_textes_longs_et_17_multipage():
    longs_conseils = [f"Conseil détaillé numéro {i} : " + ("surveiller le feuillage " * 15) for i in range(1, 22)]
    nb_pages, _, txt = _texte_pdf(fiche_pdf.generer_fiche_pdf(_donnees_base(conseils=longs_conseils)))
    assert nb_pages >= 2
    assert "Page 2" in txt


def test_18_protection_chemins_dangereux(tmp_path):
    with pytest.raises(ValueError, match="non sécurisé"):
        fiche_pdf.sauvegarder_fiche_pdf(_donnees_base(), nom_fichier="../evil.pdf", dossier_sortie=tmp_path)

    p = fiche_pdf.sauvegarder_fiche_pdf(_donnees_base(), nom_fichier="rapport_ok.pdf", dossier_sortie=tmp_path)
    assert p.exists()
    with pytest.raises(FileExistsError):
        fiche_pdf.sauvegarder_fiche_pdf(_donnees_base(), nom_fichier="rapport_ok.pdf", dossier_sortie=tmp_path)


def test_19_absence_fichier_cree_a_l_import(tmp_path, monkeypatch):
    monkeypatch.setattr(fiche_pdf, "FICHES_PDF_DIR", tmp_path / "fiches")
    import importlib

    importlib.reload(fiche_pdf)
    assert not (tmp_path / "fiches").exists()


def test_20_absence_appel_reseau(monkeypatch):
    def interdit(*args, **kwargs):
        raise AssertionError("Aucun appel réseau autorisé lors de la génération PDF")

    monkeypatch.setattr("urllib.request.urlopen", interdit)
    octets = fiche_pdf.generer_fiche_pdf(_donnees_base(chemin_photo="https://example.org/photo.jpg", photo_octets=None))
    _, nb_img, txt = _texte_pdf(octets)
    assert nb_img == 0
    assert "refusé" in txt.lower()


def test_21_coherence_fiche_partielle_sans_photo_et_repli_police(monkeypatch):
    d = DonneesFichePDF(
        diagnostic="Diagnostic non disponible — aucune photo fournie.",
        score_confiance=None,
        doute_diagnostic=False,
        conseils=[],
        dates_controle=[],
        sources=[],
        est_partiel=True,
    )
    # Simuler l'absence de polices Windows/Linux pour tester le repli portable Helvetica
    monkeypatch.setattr(fiche_pdf.Path, "exists", lambda self: False)
    octets = fiche_pdf.generer_fiche_pdf(d)
    _, nb_img, txt = _texte_pdf(octets)
    assert nb_img == 0
    assert "aucune photo fournie" in txt.lower()
    assert "photo floue" not in txt.lower()
