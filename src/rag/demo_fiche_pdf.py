"""Démonstration et validation visuelle de la génération PDF F15 (Membre B).

Utilisation :
    python -m src.rag.demo_fiche_pdf
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

from src.rag.configuration import FICHES_PDF_DIR
from src.rag.fiche_pdf import sauvegarder_fiche_pdf
from src.rag.schemas import Citation, DonneesFichePDF


def _creer_photo_illustrative() -> bytes:
    """Crée une image JPEG illustrative en mémoire (aucun diagnostic réel)."""
    img = Image.new("RGB", (640, 440), color=(235, 245, 235))
    draw = ImageDraw.Draw(img)
    # Feuille stylisée illustrative (non réelle)
    draw.ellipse((140, 70, 500, 370), fill=(52, 130, 74), outline=(25, 91, 57), width=4)
    draw.line((320, 90, 320, 385), fill=(210, 235, 210), width=4)
    draw.ellipse((220, 170, 285, 225), fill=(110, 78, 52))
    draw.ellipse((350, 230, 415, 290), fill=(95, 68, 45))
    draw.text((20, 412), "ILLUSTRATION SCHEMATIQUE (non analysee par Vision)", fill=(25, 91, 57))
    tampon = io.BytesIO()
    img.save(tampon, format="JPEG", quality=90)
    return tampon.getvalue()


def generer_et_valider_demos() -> dict[str, object]:
    """Génère les fiches de démonstration et leurs aperçus PNG pour inspection visuelle."""
    donnees_completes = DonneesFichePDF(
        id_fiche="DEMO-2026-001",
        culture="Tomate sous serre",
        date_generation="2026-12-29 18:10",
        diagnostic="Mildiou de la tomate (Phytophthora infestans) — exemple illustratif",
        score_confiance=0.82,
        autres_classes=[
            {"maladie": "Alternariose", "score": 0.11},
            {"maladie": "Septoriose", "score": 0.04},
        ],
        photo_octets=_creer_photo_illustrative(),
        conseils=[
            "Supprimer et détruire les folioles atteintes dès l'apparition du feutrage blanchâtre à la face inférieure [1].",
            "Éviter l'arrosage par aspersion ; privilégier l'irrigation localisée au goutte-à-goutte et aérer la serre pour abaisser l'hygrométrie [1, 2].",
            "Surveiller l'évolution des conditions fraîches et humides avant toute décision de traitement préventif homologué [2].",
        ],
        dates_controle=["2027-01-02", "2027-01-05"],
        actions_controle=[
            {
                "date": "2027-01-02",
                "action": "Inspection visuelle de la face inférieure des feuilles",
                "source": "Calendrier suivi (illustratif)",
            },
            {
                "date": "2027-01-05",
                "action": "Contrôle de l'hygrométrie sous abri et des nouvelles pousses",
                "source": "Calendrier suivi (illustratif)",
            },
        ],
        sources=[
            Citation(
                titre="La tomate de serre, une plante hôte pour le mildiou (Phytophthora infestans)",
                date="2003-06-13",
                page=2,
                id_document="DOC010",
            ),
            Citation(
                titre="Fiche technique sur la tomate",
                date="2023-06-20",
                page=5,
                id_document="DOC036",
            ),
        ],
        organismes_sources={
            "DOC010": "MAPAQ / Agri-Réseau",
            "DOC036": "INRA Maroc",
        },
        urls_sources={
            "DOC010": "https://www.agrireseau.net/lab/documents/mildiou%20tomate.pdf",
            "DOC036": "https://www.inra.org.ma/sites/default/files/publications/fichetechniques/tomate.pdf",
        },
        mode_demonstration=True,
    )

    chemin_demo = sauvegarder_fiche_pdf(
        donnees_completes,
        nom_fichier="fiche_demo.pdf",
        dossier_sortie=FICHES_PDF_DIR,
        ecraser=True,
    )

    # Deuxième fiche : cas partiel sans photo ni calendrier
    donnees_partielles = DonneesFichePDF(
        id_fiche="DEMO-2026-002",
        culture="Tomate",
        date_generation="2026-12-29 18:10",
        diagnostic="Diagnostic non disponible — aucune photo fournie.",
        score_confiance=None,
        doute_diagnostic=False,
        conseils=[],
        dates_controle=[],
        sources=[],
        mode_demonstration=True,
        est_partiel=True,
    )
    chemin_partiel = sauvegarder_fiche_pdf(
        donnees_partielles,
        nom_fichier="fiche_demo_partielle.pdf",
        dossier_sortie=FICHES_PDF_DIR,
        ecraser=True,
    )

    previews_dir = FICHES_PDF_DIR / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)
    captures: list[str] = []
    verifs: dict[str, dict[str, object]] = {}

    for nom_label, pdf_path in [("fiche_demo", chemin_demo), ("fiche_demo_partielle", chemin_partiel)]:
        with pymupdf.open(pdf_path) as doc:
            rect = doc[0].rect
            texte_total = "\n".join(p.get_text("text") for p in doc)
            nb_images = sum(len(p.get_images()) for p in doc)
            for idx, page in enumerate(doc, start=1):
                pix = page.get_pixmap(dpi=150)
                out_png = previews_dir / f"{nom_label}_p{idx}.png"
                pix.save(out_png)
                captures.append(str(out_png))
            verifs[nom_label] = {
                "chemin": str(pdf_path),
                "taille_octets": pdf_path.stat().st_size,
                "nb_pages": len(doc),
                "largeur_pt": round(rect.width, 1),
                "hauteur_pt": round(rect.height, 1),
                "nb_images": nb_images,
                "longueur_texte": len(texte_total),
                "contient_accents": any(c in texte_total for c in "éèàç"),
            }

    return {"verifications": verifs, "captures": captures}


def main() -> int:
    res = generer_et_valider_demos()
    for nom, info in res["verifications"].items():
        print(f"[{nom}] {info}")
    print("Captures PNG :", res["captures"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
