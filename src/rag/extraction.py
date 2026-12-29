"""Extraction reproductible page par page des PDF agricoles avec PyMuPDF (Membre B).

Utilisation :
    python -m src.rag.extraction
    python -m src.rag.extraction --verifier
    python -m src.rag.extraction --document DOC003

Ce module ne déclenche aucune extraction lors d'un simple import.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import pymupdf

from src.rag.collecte import (
    EntreeInventaire,
    charger_inventaire,
    chemin_cible_document,
)
from src.rag.configuration import (
    CORPUS_BRUT_DIR,
    DONNEES_TRAITEES_DIR,
    DOSSIER_DATA,
    INVENTAIRE_CSV,
)
from src.rag.nettoyage import nettoyer_document

VERIFICATION_SOURCES_CSV: Path = DOSSIER_DATA / "rag" / "verification_sources.csv"
EXTRACTION_DIR: Path = DONNEES_TRAITEES_DIR / "extraction"
PAGES_BRUTES_JSONL: Path = EXTRACTION_DIR / "pages_brutes.jsonl"
PAGES_NETTOYEES_JSONL: Path = EXTRACTION_DIR / "pages_nettoyees.jsonl"
RAPPORT_EXTRACTION_JSON: Path = EXTRACTION_DIR / "rapport_extraction.json"

SEUIL_CARACTERES_OCR: int = 30

# Pour les rapports multidisciplinaires, ne retenir que les numéros de pages (1-indexed)
# relatifs à la tomate afin d'exclure les sections hors sujet tout en conservant la pagination.
PAGES_AUTORISEES_PAR_DOCUMENT: dict[str, frozenset[int]] = {
    "DOC038": frozenset({56, 68}),
}


def charger_verification_sources(
    chemin_csv: Path = VERIFICATION_SOURCES_CSV,
) -> dict[str, dict[str, str]]:
    """Charge le fichier complémentaire de vérification des sources si présent."""
    if not chemin_csv.exists():
        return {}
    resultats: dict[str, dict[str, str]] = {}
    with chemin_csv.open("r", encoding="utf-8", newline="") as f:
        for ligne in csv.DictReader(f):
            id_doc = (ligne.get("id_document") or "").strip()
            if id_doc:
                resultats[id_doc] = {k: (v or "").strip() for k, v in ligne.items()}
    return resultats


def determiner_eligibilite(
    entree: EntreeInventaire,
    verifications: dict[str, dict[str, str]],
) -> tuple[bool, str]:
    """Détermine si un document est éligible à l'extraction et retourne la justification."""
    if entree.statut_verification in {"non_exploitable", "doublon", "inaccessible"}:
        return False, f"Statut inventaire : {entree.statut_verification}"

    if entree.id_document in verifications:
        verif = verifications[entree.id_document]
        eligible = verif.get("eligible_indexation", "").lower() == "oui"
        if not eligible:
            obs = verif.get("observations") or verif.get("statut_metadonnees") or "non éligible"
            return False, f"Non éligible ({obs})"
        return True, "Éligible (vérification des sources validée)"

    if entree.statut_verification == "verifie":
        return True, "Éligible (statut inventaire : verifie)"
    return False, f"Statut inventaire non validé : {entree.statut_verification}"


def _construire_enregistrement_page(
    entree: EntreeInventaire,
    numero_page: int,
    texte: str,
    statut: str,
) -> dict[str, Any]:
    return {
        "id_page": f"{entree.id_document}_P{numero_page:04d}",
        "id_document": entree.id_document,
        "titre": entree.titre,
        "organisme": entree.organisme,
        "date_publication": entree.date_publication,
        "url": entree.url,
        "licence": entree.licence,
        "langue": entree.langue,
        "theme": entree.theme,
        "page": numero_page,
        "texte": texte,
        "nombre_caracteres": len(texte),
        "nombre_mots": len(texte.split()),
        "statut": statut,
    }


def _statut_page(texte_brut: str) -> str:
    longueur = len(texte_brut.strip())
    if longueur == 0:
        return "vide"
    if longueur < SEUIL_CARACTERES_OCR:
        return "peu_textuelle"
    return "ok"


def extraire_document(
    entree: EntreeInventaire,
    corpus_dir: Path = CORPUS_BRUT_DIR,
    pages_autorisees: frozenset[int] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Extrait et nettoie les pages d'un document PDF sans modifier l'original."""
    chemin_pdf = chemin_cible_document(entree, corpus_dir)
    if not chemin_pdf.exists():
        raise FileNotFoundError(f"Fichier PDF absent : {chemin_pdf}")

    if pages_autorisees is None:
        pages_autorisees = PAGES_AUTORISEES_PAR_DOCUMENT.get(entree.id_document)

    pages_brutes_txt: list[str] = []
    with pymupdf.open(chemin_pdf) as doc:
        if len(doc) == 0:
            raise ValueError(f"Le PDF ne contient aucune page : {chemin_pdf}")
        for page in doc:
            pages_brutes_txt.append(page.get_text("text"))

    pages_nettoyees_txt = nettoyer_document(pages_brutes_txt)

    enregistrements_bruts: list[dict[str, Any]] = []
    enregistrements_nettoyes: list[dict[str, Any]] = []
    pages_vides = 0
    pages_ocr = 0
    pages_exclues_hors_sujet = 0
    chars_bruts = 0
    chars_nettoyes = 0
    mots_nettoyes = 0

    for idx, (brut, nettoye) in enumerate(zip(pages_brutes_txt, pages_nettoyees_txt), start=1):
        if pages_autorisees is not None and idx not in pages_autorisees:
            pages_exclues_hors_sujet += 1
            continue
        statut = _statut_page(brut)
        if statut == "vide":
            pages_vides += 1
            pages_ocr += 1
        elif statut == "peu_textuelle":
            pages_ocr += 1

        rec_brut = _construire_enregistrement_page(entree, idx, brut, statut)
        rec_nettoye = _construire_enregistrement_page(entree, idx, nettoye, statut)
        enregistrements_bruts.append(rec_brut)
        enregistrements_nettoyes.append(rec_nettoye)

        chars_bruts += rec_brut["nombre_caracteres"]
        chars_nettoyes += rec_nettoye["nombre_caracteres"]
        mots_nettoyes += rec_nettoye["nombre_mots"]

    stats_doc = {
        "id_document": entree.id_document,
        "titre": entree.titre,
        "langue": entree.langue,
        "nb_pages": len(pages_brutes_txt),
        "pages_retenues": len(enregistrements_nettoyes),
        "pages_exclues_hors_sujet": pages_exclues_hors_sujet,
        "pages_vides": pages_vides,
        "pages_verification_ocr": pages_ocr,
        "caracteres_avant_nettoyage": chars_bruts,
        "caracteres_apres_nettoyage": chars_nettoyes,
        "mots_apres_nettoyage": mots_nettoyes,
        "statut": "ok",
    }
    return enregistrements_bruts, enregistrements_nettoyes, stats_doc


def _ecrire_jsonl_atomique(chemin: Path, enregistrements: list[dict[str, Any]]) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_suffix(chemin.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for rec in enregistrements:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(chemin)


def _ecrire_json_atomique(chemin: Path, contenu: dict[str, Any]) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_suffix(chemin.suffix + ".tmp")
    tmp.write_text(json.dumps(contenu, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(chemin)


def executer_extraction(
    chemin_csv: Path = INVENTAIRE_CSV,
    verification_csv: Path = VERIFICATION_SOURCES_CSV,
    corpus_dir: Path = CORPUS_BRUT_DIR,
    sortie_dir: Path = EXTRACTION_DIR,
    id_document_cible: str | None = None,
) -> dict[str, Any]:
    """Exécute l'extraction et le nettoyage sur les documents éligibles."""
    debut = time.perf_counter()
    entrees = charger_inventaire(chemin_csv)
    verifications = charger_verification_sources(verification_csv)

    if id_document_cible is not None:
        entrees = [e for e in entrees if e.id_document == id_document_cible]
        if not entrees:
            raise ValueError(f"Document introuvable dans l'inventaire : {id_document_cible}")

    toutes_brutes: list[dict[str, Any]] = []
    toutes_nettoyees: list[dict[str, Any]] = []
    documents_exclus: list[dict[str, str]] = []
    stats_documents: list[dict[str, Any]] = []
    erreurs: list[dict[str, str]] = []

    totaux = {
        "documents_disponibles": len(entrees),
        "documents_autorises_traites": 0,
        "documents_exclus": 0,
        "documents_en_erreur": 0,
        "total_pages": 0,
        "pages_extraites": 0,
        "pages_vides": 0,
        "pages_verification_ocr": 0,
        "caracteres_avant_nettoyage": 0,
        "caracteres_apres_nettoyage": 0,
        "nombre_mots": 0,
    }

    for entree in entrees:
        eligible, motif = determiner_eligibilite(entree, verifications)
        if not eligible:
            totaux["documents_exclus"] += 1
            documents_exclus.append(
                {
                    "id_document": entree.id_document,
                    "titre": entree.titre,
                    "motif": motif,
                }
            )
            continue

        try:
            brutes, nettoyees, stats = extraire_document(entree, corpus_dir)
        except Exception as exc:
            totaux["documents_en_erreur"] += 1
            erreurs.append(
                {
                    "id_document": entree.id_document,
                    "erreur": str(exc),
                }
            )
            continue

        toutes_brutes.extend(brutes)
        toutes_nettoyees.extend(nettoyes := nettoyees)
        stats_documents.append(stats)

        totaux["documents_autorises_traites"] += 1
        totaux["total_pages"] += stats["nb_pages"]
        totaux["pages_extraites"] += len(nettoyes)
        totaux["pages_vides"] += stats["pages_vides"]
        totaux["pages_verification_ocr"] += stats["pages_verification_ocr"]
        totaux["caracteres_avant_nettoyage"] += stats["caracteres_avant_nettoyage"]
        totaux["caracteres_apres_nettoyage"] += stats["caracteres_apres_nettoyage"]
        totaux["nombre_mots"] += stats["mots_apres_nettoyage"]

    duree = round(time.perf_counter() - debut, 3)
    rapport = {
        "mode": "document_unique" if id_document_cible else "corpus_complet",
        "duree_secondes": duree,
        "resume": totaux,
        "documents_exclus": documents_exclus,
        "statistiques_par_document": stats_documents,
        "erreurs": erreurs,
    }

    if id_document_cible is None:
        _ecrire_jsonl_atomique(sortie_dir / "pages_brutes.jsonl", toutes_brutes)
        _ecrire_jsonl_atomique(sortie_dir / "pages_nettoyees.jsonl", toutes_nettoyees)
        _ecrire_json_atomique(sortie_dir / "rapport_extraction.json", rapport)

    return rapport


def verifier_extraction(sortie_dir: Path = EXTRACTION_DIR) -> dict[str, Any]:
    """Contrôle l'intégrité des fichiers JSONL et du rapport générés."""
    brutes_path = sortie_dir / "pages_brutes.jsonl"
    nettoyees_path = sortie_dir / "pages_nettoyees.jsonl"
    rapport_path = sortie_dir / "rapport_extraction.json"

    for p in (brutes_path, nettoyees_path, rapport_path):
        if not p.exists():
            raise FileNotFoundError(f"Fichier d'extraction manquant : {p}")

    def _lire_jsonl(chemin: Path) -> list[dict[str, Any]]:
        lignes: list[dict[str, Any]] = []
        ids_vus: set[str] = set()
        with chemin.open("r", encoding="utf-8") as f:
            for idx, ligne in enumerate(f, start=1):
                obj = json.loads(ligne)
                id_page = obj.get("id_page")
                if not id_page:
                    raise ValueError(f"id_page manquant à la ligne {idx} de {chemin.name}")
                if id_page in ids_vus:
                    raise ValueError(f"id_page dupliqué ({id_page}) dans {chemin.name}")
                ids_vus.add(id_page)
                lignes.append(obj)
        return lignes

    brutes = _lire_jsonl(brutes_path)
    nettoyees = _lire_jsonl(nettoyees_path)
    if len(brutes) != len(nettoyees):
        raise ValueError(
            f"Nombre de lignes incohérent : brutes={len(brutes)} vs nettoyees={len(nettoyees)}"
        )

    rapport = json.loads(rapport_path.read_text(encoding="utf-8"))
    return {
        "valide": True,
        "pages_brutes": len(brutes),
        "pages_nettoyees": len(nettoyees),
        "documents_traites": rapport["resume"]["documents_autorises_traites"],
    }


def main(argv: list[str] | None = None) -> int:
    parseur = argparse.ArgumentParser(
        description="Extraction et nettoyage des documents PDF d'AgriSmart (RAG)."
    )
    parseur.add_argument(
        "--verifier",
        action="store_true",
        help="Contrôle l'intégrité des fichiers JSONL et du rapport d'extraction.",
    )
    parseur.add_argument(
        "--document",
        type=str,
        default=None,
        help="Identifiant d'un document unique à analyser sans écraser les résultats globaux.",
    )
    args = parseur.parse_args(argv)

    if args.verifier:
        bilan = verifier_extraction()
        print(
            f"[verification_extraction] Valide={bilan['valide']} | "
            f"Pages brutes={bilan['pages_brutes']} | "
            f"Pages nettoyées={bilan['pages_nettoyees']} | "
            f"Documents traités={bilan['documents_traites']}"
        )
        return 0

    rapport = executer_extraction(id_document_cible=args.document)
    r = rapport["resume"]
    print(
        f"[{rapport['mode']}] Disponibles={r['documents_disponibles']} | "
        f"Traités={r['documents_autorises_traites']} | "
        f"Exclus={r['documents_exclus']} | Erreurs={r['documents_en_erreur']} | "
        f"Pages={r['pages_extraites']} (vides={r['pages_vides']}, OCR={r['pages_verification_ocr']}) | "
        f"Chars: {r['caracteres_avant_nettoyage']} -> {r['caracteres_apres_nettoyage']} | "
        f"Mots={r['nombre_mots']} | Durée={rapport['duree_secondes']}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
