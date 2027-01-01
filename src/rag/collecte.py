"""Script reproductible de collecte et de contrôle qualité du corpus RAG (Membre B).

Utilisation :
    python -m src.rag.collecte
    python -m src.rag.collecte --verifier

Ce module ne déclenche aucun téléchargement lors d'un simple import.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pymupdf

from src.rag.configuration import (
    CORPUS_BRUT_DIR,
    DONNEES_TRAITEES_DIR,
    INVENTAIRE_CSV,
)

COLONNES_ATTENDUES: tuple[str, ...] = (
    "id_document",
    "titre",
    "organisme",
    "date_publication",
    "url",
    "licence",
    "nom_fichier",
    "langue",
    "theme",
    "date_consultation",
    "statut_verification",
)

STATUTS_VALIDES: frozenset[str] = frozenset(
    {"verifie", "a_verifier", "inaccessible", "doublon", "non_exploitable"}
)
STATUTS_TELECHARGEABLES: frozenset[str] = frozenset({"verifie", "a_verifier"})
SOUS_DOSSIERS_VALIDES: tuple[str, ...] = ("fao", "onssa", "inra", "autres")

RAPPORT_COLLECTE_JSON: Path = DONNEES_TRAITEES_DIR / "rapport_collecte.json"


@dataclass
class EntreeInventaire:
    """Ligne validée de data/rag/inventaire.csv."""

    id_document: str
    titre: str
    organisme: str
    date_publication: str
    url: str
    licence: str
    nom_fichier: str
    langue: str
    theme: str
    date_consultation: str
    statut_verification: str


def valider_url(url: str) -> bool:
    """Vérifie qu'une URL est une adresse HTTP ou HTTPS publique syntaxiquement valide."""
    if not url or not isinstance(url, str):
        return False
    analyse = urllib.parse.urlparse(url.strip())
    return analyse.scheme in {"http", "https"} and bool(analyse.netloc)


def determiner_sous_dossier(organisme: str) -> str:
    """Détermine le sous-dossier cible (fao, onssa, inra, autres) selon l'organisme."""
    org = organisme.strip().lower()
    if "fao" in org:
        return "fao"
    if "onssa" in org:
        return "onssa"
    if "inra" in org:
        return "inra"
    return "autres"


def chemin_cible_document(
    entree: EntreeInventaire,
    corpus_dir: Path = CORPUS_BRUT_DIR,
) -> Path:
    """Construit le chemin local normalisé d'un document dans data/raw/rag/."""
    nom = entree.nom_fichier.strip().replace("\\", "/")
    if not nom:
        raise ValueError(f"nom_fichier manquant pour {entree.id_document}.")
    if "/" in nom:
        relatif = Path(nom)
    else:
        relatif = Path(determiner_sous_dossier(entree.organisme)) / nom
    return corpus_dir / relatif


def charger_inventaire(chemin_csv: Path = INVENTAIRE_CSV) -> list[EntreeInventaire]:
    """Lit et valide l'inventaire CSV (colonnes, identifiants uniques, URL, statuts)."""
    if not chemin_csv.exists():
        raise FileNotFoundError(f"Inventaire introuvable : {chemin_csv}")

    with chemin_csv.open("r", encoding="utf-8", newline="") as f:
        lecteur = csv.DictReader(f)
        if lecteur.fieldnames is None:
            raise ValueError("Le fichier inventaire.csv est vide.")
        manquantes = [c for c in COLONNES_ATTENDUES if c not in lecteur.fieldnames]
        if manquantes:
            raise ValueError(f"Colonnes manquantes dans inventaire.csv : {manquantes}")

        entrees: list[EntreeInventaire] = []
        ids_vus: set[str] = set()
        for numero_ligne, ligne in enumerate(lecteur, start=2):
            id_doc = (ligne.get("id_document") or "").strip()
            if not id_doc:
                raise ValueError(f"id_document vide à la ligne {numero_ligne}.")
            if id_doc in ids_vus:
                raise ValueError(f"id_document dupliqué : {id_doc}")
            ids_vus.add(id_doc)

            url = (ligne.get("url") or "").strip()
            if not valider_url(url):
                raise ValueError(f"URL invalide pour {id_doc} : {url!r}")

            statut = (ligne.get("statut_verification") or "").strip()
            if statut and statut not in STATUTS_VALIDES:
                raise ValueError(
                    f"statut_verification invalide pour {id_doc} : {statut!r}"
                )

            entrees.append(
                EntreeInventaire(
                    id_document=id_doc,
                    titre=(ligne.get("titre") or "").strip(),
                    organisme=(ligne.get("organisme") or "").strip(),
                    date_publication=(ligne.get("date_publication") or "").strip(),
                    url=url,
                    licence=(ligne.get("licence") or "").strip(),
                    nom_fichier=(ligne.get("nom_fichier") or "").strip(),
                    langue=(ligne.get("langue") or "").strip(),
                    theme=(ligne.get("theme") or "").strip(),
                    date_consultation=(ligne.get("date_consultation") or "").strip(),
                    statut_verification=statut or "a_verifier",
                )
            )
    return entrees


def calculer_sha256(chemin: Path) -> str:
    """Calcule l'empreinte SHA-256 hexadécimale d'un fichier."""
    h = hashlib.sha256()
    with chemin.open("rb") as f:
        for bloc in iter(lambda: f.read(65536), b""):
            h.update(bloc)
    return h.hexdigest()


def est_contenu_html(entete: bytes, content_type: str = "") -> bool:
    """Détecte une page HTML présentée à tort comme un PDF."""
    ct = content_type.lower()
    if "text/html" in ct or "application/xhtml" in ct:
        return not entete.lstrip().startswith(b"%PDF-")
    debut = entete.lstrip()[:64].lower()
    return debut.startswith((b"<!doctype html", b"<html", b"<head", b"<body"))


def analyser_pdf(chemin_pdf: Path) -> dict[str, Any]:
    """Valide un fichier PDF avec PyMuPDF et mesure ses indicateurs techniques."""
    if not chemin_pdf.exists():
        return {"valide": False, "erreur": "Fichier absent"}

    taille = chemin_pdf.stat().st_size
    if taille == 0:
        return {"valide": False, "taille_octets": 0, "erreur": "Fichier vide"}

    with chemin_pdf.open("rb") as f:
        entete = f.read(128)
    if est_contenu_html(entete):
        return {
            "valide": False,
            "taille_octets": taille,
            "erreur": "Contenu HTML détecté au lieu d'un PDF",
        }
    if not entete.lstrip().startswith(b"%PDF-"):
        return {
            "valide": False,
            "taille_octets": taille,
            "erreur": "En-tête %PDF- absent",
        }

    try:
        with pymupdf.open(chemin_pdf) as doc:
            nb_pages = len(doc)
            if nb_pages == 0:
                return {
                    "valide": False,
                    "taille_octets": taille,
                    "nb_pages": 0,
                    "erreur": "PDF sans page",
                }
            longueur_texte = 0
            pages_scannees = 0
            for page in doc:
                texte = page.get_text("text").strip()
                longueur_texte += len(texte)
                if len(texte) < 30:
                    pages_scannees += 1
    except Exception as exc:
        return {
            "valide": False,
            "taille_octets": taille,
            "erreur": f"Erreur PyMuPDF : {exc}",
        }

    return {
        "valide": True,
        "taille_octets": taille,
        "nb_pages": nb_pages,
        "texte_extractible": longueur_texte > 0,
        "longueur_texte": longueur_texte,
        "pages_vides_ou_scannees": pages_scannees,
        "presence_pages_scannees": pages_scannees > 0,
        "sha256": calculer_sha256(chemin_pdf),
    }


def telecharger_fichier(
    url: str,
    destination: Path,
    timeout: int = 30,
    max_tentatives: int = 2,
    delai_tentative: float = 1.0,
) -> dict[str, Any]:
    """Télécharge un PDF public vers destination sans écraser un fichier valide existant."""
    if destination.exists():
        analyse_existante = analyser_pdf(destination)
        if analyse_existante.get("valide"):
            return {"statut": "deja_present", "analyse": analyse_existante}

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporaire = destination.with_suffix(destination.suffix + ".part")

    derniere_erreur = ""
    for tentative in range(1, max_tentatives + 1):
        try:
            requete = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "AgriSmart-CorpusCollector/1.0 (Academic Research)",
                    "Accept": "application/pdf,*/*;q=0.8",
                },
            )
            with urllib.request.urlopen(requete, timeout=timeout) as reponse:
                code_http = getattr(reponse, "status", 200)
                if code_http >= 400:
                    raise urllib.error.HTTPError(
                        url, code_http, f"HTTP {code_http}", reponse.headers, None
                    )
                content_type = reponse.headers.get("Content-Type", "")
                premier_bloc = reponse.read(65536)
                if est_contenu_html(premier_bloc, content_type):
                    return {
                        "statut": "rejete_html",
                        "erreur": f"Réponse HTML reçue (Content-Type={content_type!r})",
                    }
                with temporaire.open("wb") as f:
                    f.write(premier_bloc)
                    while True:
                        bloc = reponse.read(65536)
                        if not bloc:
                            break
                        f.write(bloc)

            analyse = analyser_pdf(temporaire)
            if not analyse.get("valide"):
                temporaire.unlink(missing_ok=True)
                return {
                    "statut": "pdf_invalide",
                    "erreur": analyse.get("erreur", "PDF invalide"),
                }

            temporaire.replace(destination)
            return {"statut": "telecharge", "analyse": analyse}

        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
            temporaire.unlink(missing_ok=True)
            derniere_erreur = str(exc)
            if tentative < max_tentatives:
                time.sleep(delai_tentative)

    return {"statut": "erreur_reseau", "erreur": derniere_erreur}


def executer_collecte(
    chemin_csv: Path = INVENTAIRE_CSV,
    corpus_dir: Path = CORPUS_BRUT_DIR,
    rapport_path: Path = RAPPORT_COLLECTE_JSON,
    verifier_seulement: bool = False,
    timeout: int = 30,
) -> dict[str, Any]:
    """Exécute la collecte (ou la vérification locale) et produit le rapport JSON."""
    entrees = charger_inventaire(chemin_csv)
    corpus_dir.mkdir(parents=True, exist_ok=True)
    for sous_dossier in SOUS_DOSSIERS_VALIDES:
        (corpus_dir / sous_dossier).mkdir(parents=True, exist_ok=True)
    rapport_path.parent.mkdir(parents=True, exist_ok=True)

    sha256_vus: dict[str, str] = {}
    details: list[dict[str, Any]] = []
    compteurs = {
        "total_inventaire": len(entrees),
        "telecharges": 0,
        "deja_presents": 0,
        "valides_localement": 0,
        "ignores_statut": 0,
        "absents": 0,
        "erreurs": 0,
        "doublons_sha256": 0,
        "total_pages": 0,
        "taille_totale_octets": 0,
    }

    for entree in entrees:
        cible = chemin_cible_document(entree, corpus_dir)
        info: dict[str, Any] = {
            "id_document": entree.id_document,
            "titre": entree.titre,
            "organisme": entree.organisme,
            "statut_inventaire": entree.statut_verification,
            "chemin_local": str(cible.relative_to(corpus_dir).as_posix()),
        }

        if entree.statut_verification not in STATUTS_TELECHARGEABLES:
            compteurs["ignores_statut"] += 1
            info["etat_collecte"] = "ignore_statut"
            details.append(info)
            continue

        if verifier_seulement:
            if not cible.exists():
                compteurs["absents"] += 1
                info["etat_collecte"] = "absent"
                details.append(info)
                continue
            analyse = analyser_pdf(cible)
            info["etat_collecte"] = "present" if analyse.get("valide") else "invalide"
        else:
            res_dl = telecharger_fichier(entree.url, cible, timeout=timeout)
            info["etat_collecte"] = res_dl["statut"]
            if res_dl["statut"] == "telecharge":
                compteurs["telecharges"] += 1
                analyse = res_dl["analyse"]
            elif res_dl["statut"] == "deja_present":
                compteurs["deja_presents"] += 1
                analyse = res_dl["analyse"]
            else:
                compteurs["erreurs"] += 1
                info["erreur"] = res_dl.get("erreur", "")
                details.append(info)
                continue

        if analyse.get("valide"):
            compteurs["valides_localement"] += 1
            compteurs["total_pages"] += analyse["nb_pages"]
            compteurs["taille_totale_octets"] += analyse["taille_octets"]
            empreinte = analyse["sha256"]
            if empreinte in sha256_vus:
                compteurs["doublons_sha256"] += 1
                analyse["doublon_sha256"] = True
                analyse["doublon_de"] = sha256_vus[empreinte]
            else:
                sha256_vus[empreinte] = entree.id_document
                analyse["doublon_sha256"] = False
        else:
            compteurs["erreurs"] += 1

        info["analyse"] = analyse
        details.append(info)

    rapport = {
        "mode": "verification_locale" if verifier_seulement else "telechargement",
        "inventaire_csv": str(chemin_csv),
        "corpus_dir": str(corpus_dir),
        "resume": compteurs,
        "documents": details,
    }
    rapport_path.write_text(
        json.dumps(rapport, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return rapport


def main(argv: list[str] | None = None) -> int:
    parseur = argparse.ArgumentParser(
        description="Collecte et vérification du corpus documentaire AgriSmart (RAG)."
    )
    parseur.add_argument(
        "--verifier",
        action="store_true",
        help="Vérifie uniquement les fichiers locaux sans téléchargement réseau.",
    )
    parseur.add_argument(
        "--timeout",
        type=int,
        default=30,
        help="Délai d'attente HTTP en secondes (défaut : 30).",
    )
    args = parseur.parse_args(argv)

    rapport = executer_collecte(
        verifier_seulement=args.verifier,
        timeout=args.timeout,
    )
    r = rapport["resume"]
    print(
        f"[{rapport['mode']}] Inventaire={r['total_inventaire']} | "
        f"Valides={r['valides_localement']} | Téléchargés={r['telecharges']} | "
        f"Déjà présents={r['deja_presents']} | Absents={r['absents']} | "
        f"Erreurs={r['erreurs']} | Doublons SHA-256={r['doublons_sha256']} | "
        f"Pages={r['total_pages']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
