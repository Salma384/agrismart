"""Génération locale de fiches PDF de suivi phytosanitaire (F15, Membre B).

Utilise ReportLab Platypus sans aucune dépendance à Streamlit, Ollama ou Vision.
Ne déclenche aucune écriture disque ni aucun accès réseau lors de l'import.
"""

from __future__ import annotations

import io
import re
import urllib.parse
import uuid
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

from PIL import Image as PILImage, ImageOps
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.rag.configuration import FICHES_PDF_DIR
from src.rag.schemas import Citation, DonneesFichePDF

# Palette visuelle agricole AgriSmart
VERT_FONCE = colors.HexColor("#195B39")
VERT_PRINCIPAL = colors.HexColor("#23864D")
VERT_CLAIR = colors.HexColor("#EFF6F0")
TEXTE_SOMBRE = colors.HexColor("#25352B")
FOND_BLANC = colors.HexColor("#FFFFFF")
ORANGE_AVERT = colors.HexColor("#D97706")
FOND_AVERT = colors.HexColor("#FFFBEB")
GRIS_BORDURE = colors.HexColor("#CBD5E1")

TAILLE_MAX_IMAGE_OCTETS: int = 10 * 1024 * 1024
DIMENSION_MAX_IMAGE_PX: int = 1600
_NOM_FICHIER_SUR_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _enregistrer_polices() -> tuple[str, str]:
    """Enregistre une police TrueType compatible Unicode/accents (Windows et Linux)."""
    if "AgriSans" in pdfmetrics.getRegisteredFontNames():
        return "AgriSans", "AgriSansBold"
    polices_candidates = [
        # Windows
        (Path("C:/Windows/Fonts/arial.ttf"), Path("C:/Windows/Fonts/arialbd.ttf")),
        (Path("C:/Windows/Fonts/calibri.ttf"), Path("C:/Windows/Fonts/calibrib.ttf")),
        # Linux (DejaVu Sans / Liberation Sans)
        (Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")),
        (Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"), Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf")),
    ]
    for f_reg, f_bold in polices_candidates:
        if f_reg.exists() and f_bold.exists():
            try:
                pdfmetrics.registerFont(TTFont("AgriSans", str(f_reg)))
                pdfmetrics.registerFont(TTFont("AgriSansBold", str(f_bold)))
                return "AgriSans", "AgriSansBold"
            except Exception:
                pass
    return "Helvetica", "Helvetica-Bold"


def _nettoyer_texte_xml(texte: Any) -> str:
    """Échappe strictement les caractères XML/HTML pour ReportLab Paragraph."""
    if texte is None:
        return ""
    propre = escape(str(texte), quote=True)
    return propre.replace("\n", "<br/>")


def _valider_url_http(url: str) -> str | None:
    """Retourne l'URL si elle est HTTP ou HTTPS valide, sinon None."""
    if not url or not isinstance(url, str):
        return None
    u = url.strip()
    analyse = urllib.parse.urlparse(u)
    if analyse.scheme in {"http", "https"} and bool(analyse.netloc):
        return u
    return None


def _preparer_image_reportlab(
    chemin_photo: str | None = None,
    photo_octets: bytes | None = None,
    largeur_max_mm: float = 82.0,
    hauteur_max_mm: float = 62.0,
) -> tuple[RLImage | None, str | None]:
    """Charge, oriente (EXIF) et redimensionne une image JPG/PNG sans accès réseau."""
    donnees_brutes: bytes | None = None
    if photo_octets is not None:
        donnees_brutes = photo_octets
    elif chemin_photo:
        if chemin_photo.strip().lower().startswith(("http://", "https://")):
            return None, "Chargement d'image depuis une URL externe refusé par sécurité."
        p = Path(chemin_photo)
        if not p.exists() or not p.is_file():
            return None, "Photo absente ou introuvable."
        if p.stat().st_size > TAILLE_MAX_IMAGE_OCTETS:
            return None, "Photo trop volumineuse (supérieure à 10 Mo)."
        donnees_brutes = p.read_bytes()

    if not donnees_brutes:
        return None, "Aucune photo fournie."
    if len(donnees_brutes) > TAILLE_MAX_IMAGE_OCTETS:
        return None, "Photo trop volumineuse (supérieure à 10 Mo)."

    try:
        with PILImage.open(io.BytesIO(donnees_brutes)) as img:
            if img.format not in {"JPEG", "PNG"}:
                return None, f"Format d'image non supporté ({img.format})."
            img_corrigee = ImageOps.exif_transpose(img).convert("RGB")
            img_corrigee.thumbnail((DIMENSION_MAX_IMAGE_PX, DIMENSION_MAX_IMAGE_PX))
            w_px, h_px = img_corrigee.size
            if w_px <= 0 or h_px <= 0:
                return None, "Dimensions d'image invalides."

            tampon = io.BytesIO()
            img_corrigee.save(tampon, format="JPEG", quality=88)
            tampon.seek(0)

        ratio = min((largeur_max_mm * mm) / w_px, (hauteur_max_mm * mm) / h_px)
        return RLImage(tampon, width=w_px * ratio, height=h_px * ratio), None
    except Exception:
        return None, "Image illisible ou corrompue."


def _dedupliquer_sources(sources: list[Citation]) -> list[Citation]:
    """Supprime les citations strictement dupliquées en conservant l'ordre."""
    vues: set[tuple[str, str, Any, Any]] = set()
    uniques: list[Citation] = []
    for s in sources:
        cle = (s.titre.strip(), s.date.strip(), s.page, s.section)
        if cle not in vues:
            vues.add(cle)
            uniques.append(s)
    return uniques


def _dessiner_entete_pied(canvas: Any, doc: Any) -> None:
    """Dessine l'en-tête et le pied de page numéroté sur chaque page A4."""
    canvas.saveState()
    police, police_gras = _enregistrer_polices()
    largeur, hauteur = A4

    # Barre supérieure verte
    canvas.setFillColor(VERT_FONCE)
    canvas.rect(0, hauteur - 14 * mm, largeur, 14 * mm, fill=1, stroke=0)
    canvas.setFillColor(FOND_BLANC)
    canvas.setFont(police_gras, 11)
    canvas.drawString(18 * mm, hauteur - 9.5 * mm, "AgriSmart")
    canvas.setFont(police, 9)
    canvas.drawRightString(largeur - 18 * mm, hauteur - 9.5 * mm, "Fiche de suivi phytosanitaire")

    # Pied de page
    canvas.setStrokeColor(GRIS_BORDURE)
    canvas.setLineWidth(0.5)
    canvas.line(18 * mm, 14 * mm, largeur - 18 * mm, 14 * mm)
    canvas.setFillColor(TEXTE_SOMBRE)
    canvas.setFont(police, 8)
    canvas.drawString(18 * mm, 9.5 * mm, "AgriSmart — Aide à la décision agricole")
    canvas.drawRightString(largeur - 18 * mm, 9.5 * mm, f"Page {doc.page}")
    canvas.restoreState()


def generer_fiche_pdf(donnees: DonneesFichePDF) -> bytes:
    """Génère une fiche PDF de suivi phytosanitaire (F15) et retourne ses octets."""
    if not isinstance(donnees, DonneesFichePDF):
        raise TypeError("donnees doit être une instance de DonneesFichePDF.")

    police, police_gras = _enregistrer_polices()
    styles = getSampleStyleSheet()

    style_titre = ParagraphStyle(
        "AgriTitre",
        parent=styles["Heading1"],
        fontName=police_gras,
        fontSize=16,
        textColor=VERT_FONCE,
        spaceAfter=2 * mm,
    )
    style_section = ParagraphStyle(
        "AgriSection",
        parent=styles["Heading2"],
        fontName=police_gras,
        fontSize=11,
        textColor=VERT_FONCE,
        backColor=VERT_CLAIR,
        borderPadding=(4, 6, 4, 6),
        spaceBefore=4 * mm,
        spaceAfter=2.5 * mm,
    )
    style_corps = ParagraphStyle(
        "AgriCorps",
        parent=styles["Normal"],
        fontName=police,
        fontSize=9.5,
        leading=13.5,
        textColor=TEXTE_SOMBRE,
    )
    style_petit = ParagraphStyle(
        "AgriPetit",
        parent=styles["Normal"],
        fontName=police,
        fontSize=8.5,
        leading=11.5,
        textColor=TEXTE_SOMBRE,
    )
    style_avert = ParagraphStyle(
        "AgriAvert",
        parent=styles["Normal"],
        fontName=police_gras,
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#92400E"),
    )

    tampon = io.BytesIO()
    doc = SimpleDocTemplate(
        tampon,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=20 * mm,
        bottomMargin=19 * mm,
        title="AgriSmart - Fiche de suivi phytosanitaire",
    )

    elements: list[Any] = []

    # Bandeau démonstration si activé
    if donnees.mode_demonstration:
        bandeau = Table(
            [[Paragraph("<b>EXEMPLE DE DÉMONSTRATION — DONNÉES ILLUSTRATIVES</b>", style_avert)]],
            colWidths=[174 * mm],
        )
        bandeau.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), FOND_AVERT),
                ("BOX", (0, 0), (-1, -1), 1, ORANGE_AVERT),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ])
        )
        elements.append(bandeau)
        elements.append(Spacer(1, 3 * mm))

    elements.append(Paragraph("Fiche de suivi phytosanitaire", style_titre))

    # SECTION 1 — IDENTIFICATION
    id_fiche = donnees.id_fiche.strip() or f"AGRI-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    date_gen = donnees.date_generation.strip() or datetime.now().strftime("%Y-%m-%d %H:%M")
    culture = donnees.culture.strip() or "Non précisée"
    statut_fiche = "Fiche partielle (données incomplètes)" if donnees.est_partiel else "Fiche complète F15"

    elements.append(Paragraph("1. Identification de la fiche", style_section))
    tab_id = Table(
        [
            [
                Paragraph(f"<b>Identifiant :</b> {_nettoyer_texte_xml(id_fiche)}", style_corps),
                Paragraph(f"<b>Date de génération :</b> {_nettoyer_texte_xml(date_gen)}", style_corps),
            ],
            [
                Paragraph(f"<b>Culture concernée :</b> {_nettoyer_texte_xml(culture)}", style_corps),
                Paragraph(f"<b>Statut :</b> {_nettoyer_texte_xml(statut_fiche)}", style_corps),
            ],
        ],
        colWidths=[87 * mm, 87 * mm],
    )
    tab_id.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), FOND_BLANC),
            ("GRID", (0, 0), (-1, -1), 0.5, GRIS_BORDURE),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ])
    )
    elements.append(tab_id)

    # SECTION 2 & 3 — PHOTO ANALYSÉE + DIAGNOSTIC
    elements.append(Paragraph("2. Photo analysée &amp; 3. Diagnostic", style_section))
    img_rl, err_img = _preparer_image_reportlab(
        chemin_photo=donnees.chemin_photo,
        photo_octets=donnees.photo_octets,
    )
    bloc_photo: Any = (
        img_rl
        if img_rl is not None
        else Paragraph(f"<i>{_nettoyer_texte_xml(err_img or 'Photo non disponible.')}</i>", style_petit)
    )

    lignes_diag: list[Any] = [
        Paragraph(f"<b>Maladie probable :</b> {_nettoyer_texte_xml(donnees.diagnostic)}", style_corps),
        Spacer(1, 2 * mm),
    ]
    if donnees.score_confiance is not None:
        lignes_diag.append(
            Paragraph(f"<b>Confiance (Vision) :</b> {donnees.score_confiance * 100:.1f} %", style_corps)
        )
    else:
        lignes_diag.append(Paragraph("<b>Confiance (Vision) :</b> Non disponible", style_corps))

    if donnees.doute_diagnostic:
        lignes_diag.append(Spacer(1, 1.5 * mm))
        lignes_diag.append(
            Paragraph("<b>Statut :</b> Diagnostic incertain — nouvelle photo nette recommandée.", style_avert)
        )

    if donnees.autres_classes:
        lignes_diag.append(Spacer(1, 2 * mm))
        autres_txt = ", ".join(
            f"{c.get('maladie', '?')} ({float(c.get('score', 0.0)) * 100:.1f} %)"
            for c in donnees.autres_classes
        )
        lignes_diag.append(Paragraph(f"<b>Autres classes :</b> {_nettoyer_texte_xml(autres_txt)}", style_petit))

    tab_visuel = Table([[bloc_photo, lignes_diag]], colWidths=[86 * mm, 88 * mm])
    tab_visuel.setStyle(
        TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ALIGN", (0, 0), (0, 0), "CENTER"),
            ("BOX", (0, 0), (-1, -1), 0.5, GRIS_BORDURE),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ])
    )
    elements.append(KeepTogether(tab_visuel))

    if donnees.chemin_gradcam or donnees.gradcam_octets:
        img_gc, _ = _preparer_image_reportlab(
            chemin_photo=donnees.chemin_gradcam,
            photo_octets=donnees.gradcam_octets,
            largeur_max_mm=70.0,
            hauteur_max_mm=50.0,
        )
        if img_gc is not None:
            elements.append(Spacer(1, 2 * mm))
            elements.append(KeepTogether([Paragraph("<b>Carte d'attention Grad-CAM :</b>", style_petit), img_gc]))

    # SECTION 4 — CONSEILS AGRICOLES
    elements.append(Paragraph("4. Conseils agricoles (conduite à tenir)", style_section))
    if donnees.conseils:
        for idx, conseil in enumerate(donnees.conseils, start=1):
            elements.append(Paragraph(f"<b>{idx}.</b> {_nettoyer_texte_xml(conseil)}", style_corps))
            elements.append(Spacer(1, 1.5 * mm))
    else:
        elements.append(
            Paragraph("<i>Aucun conseil documenté disponible pour cette demande (F8).</i>", style_corps)
        )

    # SECTION 5 — DATES DE CONTRÔLE
    elements.append(Paragraph("5. Dates de contrôle", style_section))
    if donnees.actions_controle:
        lignes_cal = [[
            Paragraph("<b>Date</b>", style_petit),
            Paragraph("<b>Action prévue</b>", style_petit),
            Paragraph("<b>Source</b>", style_petit),
        ]]
        for ac in donnees.actions_controle:
            lignes_cal.append([
                Paragraph(_nettoyer_texte_xml(ac.get("date", "")), style_petit),
                Paragraph(_nettoyer_texte_xml(ac.get("action", "Contrôle visuel")), style_petit),
                Paragraph(_nettoyer_texte_xml(ac.get("source", "")), style_petit),
            ])
        tab_cal = Table(lignes_cal, colWidths=[30 * mm, 94 * mm, 50 * mm])
        tab_cal.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), VERT_CLAIR),
                ("GRID", (0, 0), (-1, -1), 0.5, GRIS_BORDURE),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ])
        )
        elements.append(tab_cal)
    elif donnees.dates_controle:
        for d in donnees.dates_controle:
            elements.append(Paragraph(f"• Prochain contrôle prévu : <b>{_nettoyer_texte_xml(d)}</b>", style_corps))
    else:
        elements.append(Paragraph("<i>Date de prochain contrôle non disponible.</i>", style_corps))

    # SECTION 6 — SOURCES DOCUMENTAIRES
    elements.append(Paragraph("6. Sources documentaires", style_section))
    sources_uniques = _dedupliquer_sources(donnees.sources)
    if sources_uniques:
        for idx, src in enumerate(sources_uniques, start=1):
            org = donnees.organismes_sources.get(src.id_document, "")
            org_txt = f" — {_nettoyer_texte_xml(org)}" if org else ""
            loc = f"page {src.page}" if src.page is not None else f"section {src.section}"
            url_valide = _valider_url_http(donnees.urls_sources.get(src.id_document, ""))
            lien_html = (
                f' | <link href="{escape(url_valide, quote=True)}" color="#23864D"><u>Lien officiel</u></link>'
                if url_valide
                else ""
            )
            elements.append(
                Paragraph(
                    f"<b>[{idx}]</b> {_nettoyer_texte_xml(src.titre)}{org_txt} "
                    f"({_nettoyer_texte_xml(src.date)}, {_nettoyer_texte_xml(loc)}){lien_html}",
                    style_petit,
                )
            )
            elements.append(Spacer(1, 1.2 * mm))
    else:
        elements.append(Paragraph("<i>Aucune source documentaire associée.</i>", style_petit))

    # SECTION 7 — AVERTISSEMENT
    elements.append(Spacer(1, 4 * mm))
    bloc_avert = Table(
        [[Paragraph(f"<b>Avertissement :</b> {_nettoyer_texte_xml(donnees.avertissement)}", style_avert)]],
        colWidths=[174 * mm],
    )
    bloc_avert.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), FOND_AVERT),
            ("BOX", (0, 0), (-1, -1), 0.8, ORANGE_AVERT),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ])
    )
    elements.append(KeepTogether(bloc_avert))

    doc.build(elements, onFirstPage=_dessiner_entete_pied, onLaterPages=_dessiner_entete_pied)
    return tampon.getvalue()


def sauvegarder_fiche_pdf(
    donnees: DonneesFichePDF,
    nom_fichier: str | None = None,
    dossier_sortie: Path = FICHES_PDF_DIR,
    ecraser: bool = False,
) -> Path:
    """Sauvegarde volontairement une fiche PDF dans un dossier local sécurisé."""
    dossier_resolu = dossier_sortie.resolve()
    dossier_resolu.mkdir(parents=True, exist_ok=True)

    if nom_fichier is None:
        nom_propre = f"fiche_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.pdf"
    else:
        base = Path(nom_fichier).name
        if base != nom_fichier or ".." in nom_fichier:
            raise ValueError("Nom de fichier non sécurisé (traversée de répertoire interdite).")
        nom_propre = _NOM_FICHIER_SUR_RE.sub("_", base)
        if not nom_propre.lower().endswith(".pdf"):
            nom_propre += ".pdf"

    cible = (dossier_resolu / nom_propre).resolve()
    if cible.parent != dossier_resolu:
        raise ValueError("Chemin de sortie hors du dossier autorisé.")
    if cible.exists() and not ecraser:
        raise FileExistsError(f"Le fichier existe déjà : {cible.name}")

    octets = generer_fiche_pdf(donnees)
    tmp = cible.with_suffix(".tmp.pdf")
    tmp.write_bytes(octets)
    tmp.replace(cible)
    return cible
