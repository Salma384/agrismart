"""Découpage intelligent et déterministe des pages nettoyées en chunks (Étape 08).

Utilisation :
    python -m src.rag.decoupage
    python -m src.rag.decoupage --verifier

Ce module ne déclenche aucun traitement lors d'un simple import.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from src.rag.configuration import (
    CHEVAUCHEMENT_CARACTERES,
    CHUNKS_JSONL,
    RAPPORT_DECOUPAGE_JSON,
    TAILLE_MIN_MORCEAU_CARACTERES,
    TAILLE_MORCEAU_CARACTERES,
)
from src.rag.extraction import (
    PAGES_NETTOYEES_JSONL,
    VERIFICATION_SOURCES_CSV,
    charger_verification_sources,
)
from src.rag.schemas import ChunkDocumentaire


def est_page_exploitable(texte: str) -> bool:
    """Vérifie qu'une page nettoyée contient du texte exploitable (au moins 2 caractères alphanumériques)."""
    if not texte or not texte.strip():
        return False
    return sum(1 for ch in texte if ch.isalnum()) >= 2


def _trouver_meilleure_coupure(texte: str, debut: int, fin_max: int) -> int:
    """Cherche la meilleure frontière de coupure avant fin_max : paragraphe > phrase > mot > caractère."""
    if fin_max >= len(texte):
        return len(texte)

    fenetre = texte[debut:fin_max]
    seuil_min = max(1, len(fenetre) // 3)

    # 1. Paragraphe (\n\n)
    pos = fenetre.rfind("\n\n")
    if pos >= seuil_min:
        return debut + pos + 2

    # 2. Fin de phrase (. ! ? suivi d'espace ou fin de ligne)
    for sep in (". ", "! ", "? ", ".\n", "!\n", "?\n"):
        pos = fenetre.rfind(sep)
        if pos >= seuil_min:
            return debut + pos + len(sep)

    # 3. Retour à la ligne simple ou frontière de mot
    pos_nl = fenetre.rfind("\n")
    if pos_nl >= seuil_min:
        return debut + pos_nl + 1

    pos_sp = fenetre.rfind(" ")
    if pos_sp >= seuil_min:
        return debut + pos_sp + 1

    # 4. Dernier recours : coupure stricte au caractère
    return fin_max


def _trouver_debut_chevauchement(texte: str, debut_courant: int, fin_courante: int, chevauchement: int) -> int:
    """Calcule le point de départ du chunk suivant en s'alignant sur une frontière de mot."""
    if chevauchement <= 0:
        return fin_courante
    cible = max(debut_courant + 1, fin_courante - chevauchement)
    if cible >= fin_courante:
        return fin_courante

    # Avancer au début de mot suivant pour éviter de couper un mot
    espace = texte.find(" ", cible, fin_courante)
    if espace != -1 and espace + 1 < fin_courante:
        return espace + 1
    return cible


def decouper_texte_page(
    texte: str,
    taille_max: int = TAILLE_MORCEAU_CARACTERES,
    chevauchement: int = CHEVAUCHEMENT_CARACTERES,
    taille_min: int = TAILLE_MIN_MORCEAU_CARACTERES,
) -> list[tuple[int, int, str]]:
    """Découpe le texte d'une page en tuples (debut_caractere, fin_caractere, texte_chunk)."""
    if taille_max < 1:
        raise ValueError("taille_max doit être >= 1.")
    if chevauchement < 0 or chevauchement >= taille_max:
        raise ValueError("chevauchement doit être dans [0, taille_max[.")
    if not est_page_exploitable(texte):
        return []

    n = len(texte)
    if n <= taille_max:
        debut_s = len(texte) - len(texte.lstrip())
        fin_s = len(texte.rstrip())
        return [(debut_s, fin_s, texte[debut_s:fin_s])] if (fin_s - debut_s) >= 30 else []

    spans: list[tuple[int, int]] = []
    debut = 0
    while debut < n:
        while debut < n and texte[debut].isspace():
            debut += 1
        if debut >= n:
            break

        fin_max = min(n, debut + taille_max)
        fin = _trouver_meilleure_coupure(texte, debut, fin_max)
        if fin <= debut:
            fin = fin_max

        # Ajuster la fin pour ne pas laisser d'espaces de fin
        fin_trim = fin
        while fin_trim > debut and texte[fin_trim - 1].isspace():
            fin_trim -= 1

        if fin_trim > debut:
            # Fusionner un petit fragment final avec le chunk précédent si la limite max le permet
            if (
                fin >= n
                and spans
                and (fin_trim - debut) < taille_min
                and (fin_trim - spans[-1][0]) <= taille_max
            ):
                spans[-1] = (spans[-1][0], fin_trim)
                break
            spans.append((debut, fin_trim))

        if fin >= n:
            break

        prochain_debut = _trouver_debut_chevauchement(texte, debut, fin, chevauchement)
        # Progression stricte garantie
        if prochain_debut <= debut:
            prochain_debut = fin
        debut = prochain_debut

    return [
        (d, f, texte[d:f])
        for d, f in spans
        if texte[d:f].strip() and (f - d) >= 30
    ]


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


def executer_decoupage(
    pages_jsonl: Path = PAGES_NETTOYEES_JSONL,
    verification_csv: Path = VERIFICATION_SOURCES_CSV,
    chunks_jsonl: Path = CHUNKS_JSONL,
    rapport_path: Path = RAPPORT_DECOUPAGE_JSON,
    taille_max: int = TAILLE_MORCEAU_CARACTERES,
    chevauchement: int = CHEVAUCHEMENT_CARACTERES,
    taille_min: int = TAILLE_MIN_MORCEAU_CARACTERES,
) -> dict[str, Any]:
    """Découpe toutes les pages nettoyées éligibles en chunks déterministes."""
    debut = time.perf_counter()
    if not pages_jsonl.exists():
        raise FileNotFoundError(f"Fichier introuvable : {pages_jsonl}")

    verifications = charger_verification_sources(verification_csv)
    pages = [
        json.loads(ligne)
        for ligne in pages_jsonl.read_text(encoding="utf-8").splitlines()
        if ligne.strip()
    ]

    docs_disponibles: set[str] = set()
    docs_retenus: set[str] = set()
    docs_exclus: set[str] = set()
    pages_retenues = 0
    pages_exclues = 0

    chunks_dicts: list[dict[str, Any]] = []
    chunks_par_doc: Counter[str] = Counter()
    chunks_par_langue: Counter[str] = Counter()
    tailles: list[int] = []
    chevauchements_reels: list[int] = []
    erreurs: list[str] = []

    for page_obj in pages:
        id_doc = page_obj["id_document"]
        docs_disponibles.add(id_doc)

        if id_doc in verifications and verifications[id_doc].get("eligible_indexation", "").lower() != "oui":
            docs_exclus.add(id_doc)
            pages_exclues += 1
            continue

        texte_page = page_obj.get("texte", "")
        if not est_page_exploitable(texte_page):
            pages_exclues += 1
            continue

        spans = decouper_texte_page(
            texte_page,
            taille_max=taille_max,
            chevauchement=chevauchement,
            taille_min=taille_min,
        )
        if not spans:
            pages_exclues += 1
            continue

        docs_retenus.add(id_doc)
        pages_retenues += 1

        prev_fin: int | None = None
        for idx_chunk, (d, f, chunk_txt) in enumerate(spans, start=1):
            if prev_fin is not None and prev_fin > d:
                chevauchements_reels.append(prev_fin - d)
            prev_fin = f

            chunk = ChunkDocumentaire(
                id_chunk=f"{page_obj['id_page']}_C{idx_chunk:04d}",
                id_page=page_obj["id_page"],
                id_document=id_doc,
                numero_chunk=idx_chunk,
                titre=page_obj["titre"],
                organisme=page_obj["organisme"],
                date_publication=page_obj["date_publication"],
                url=page_obj["url"],
                licence=page_obj["licence"],
                page=int(page_obj["page"]),
                langue=page_obj["langue"],
                theme=page_obj["theme"],
                texte=chunk_txt,
                debut_caractere=d,
                fin_caractere=f,
                nombre_caracteres=len(chunk_txt),
                nombre_mots=len(chunk_txt.split()),
            )
            chunks_dicts.append(chunk.vers_dict())
            chunks_par_doc[id_doc] += 1
            chunks_par_langue[page_obj["langue"]] += 1
            tailles.append(chunk.nombre_caracteres)

    _ecrire_jsonl_atomique(chunks_jsonl, chunks_dicts)

    duree = round(time.perf_counter() - debut, 3)
    rapport = {
        "parametres": {
            "taille_max_caracteres": taille_max,
            "chevauchement_cible_caracteres": chevauchement,
            "taille_min_caracteres": taille_min,
        },
        "duree_secondes": duree,
        "resume": {
            "documents_disponibles": len(docs_disponibles),
            "documents_retenus": len(docs_retenus),
            "documents_exclus": len(docs_exclus),
            "pages_disponibles": len(pages),
            "pages_retenues": pages_retenues,
            "pages_exclues": pages_exclues,
            "nombre_total_chunks": len(chunks_dicts),
            "taille_minimale": min(tailles) if tailles else 0,
            "taille_maximale": max(tailles) if tailles else 0,
            "taille_moyenne": round(statistics.mean(tailles), 2) if tailles else 0.0,
            "taille_mediane": round(statistics.median(tailles), 2) if tailles else 0.0,
            "chevauchement_moyen_reel": (
                round(statistics.mean(chevauchements_reels), 2) if chevauchements_reels else 0.0
            ),
        },
        "chunks_par_document": dict(sorted(chunks_par_doc.items())),
        "chunks_par_langue": dict(sorted(chunks_par_langue.items())),
        "erreurs": erreurs,
        "controles_integrite": {
            "ids_uniques": len({c["id_chunk"] for c in chunks_dicts}) == len(chunks_dicts),
            "aucun_chunk_vide": all(c["nombre_caracteres"] > 0 for c in chunks_dicts),
            "respect_taille_max": all(c["nombre_caracteres"] <= taille_max for c in chunks_dicts),
        },
    }
    _ecrire_json_atomique(rapport_path, rapport)
    return rapport


def verifier_decoupage(
    chunks_jsonl: Path = CHUNKS_JSONL,
    rapport_path: Path = RAPPORT_DECOUPAGE_JSON,
    taille_max: int = TAILLE_MORCEAU_CARACTERES,
) -> dict[str, Any]:
    """Vérifie l'intégrité du fichier chunks.jsonl et de son rapport."""
    for p in (chunks_jsonl, rapport_path):
        if not p.exists():
            raise FileNotFoundError(f"Fichier manquant : {p}")

    ids_vus: set[str] = set()
    nb_chunks = 0
    with chunks_jsonl.open("r", encoding="utf-8") as f:
        for idx, ligne in enumerate(f, start=1):
            obj = json.loads(ligne)
            id_c = obj.get("id_chunk")
            if not id_c or id_c in ids_vus:
                raise ValueError(f"id_chunk invalide ou dupliqué à la ligne {idx}: {id_c!r}")
            ids_vus.add(id_c)
            if not obj.get("texte", "").strip():
                raise ValueError(f"Chunk vide détecté : {id_c}")
            if obj["nombre_caracteres"] > taille_max:
                raise ValueError(f"Chunk dépassant {taille_max} caractères : {id_c}")
            nb_chunks += 1

    rapport = json.loads(rapport_path.read_text(encoding="utf-8"))
    if nb_chunks != rapport["resume"]["nombre_total_chunks"]:
        raise ValueError("Incohérence entre chunks.jsonl et rapport_decoupage.json")

    return {"valide": True, "nombre_total_chunks": nb_chunks}


def main(argv: list[str] | None = None) -> int:
    parseur = argparse.ArgumentParser(description="Découpage intelligent en chunks (AgriSmart RAG).")
    parseur.add_argument("--verifier", action="store_true", help="Vérifie l'intégrité des chunks.")
    args = parseur.parse_args(argv)

    if args.verifier:
        bilan = verifier_decoupage()
        print(f"[verification_decoupage] Valide={bilan['valide']} | Chunks={bilan['nombre_total_chunks']}")
        return 0

    rapport = executer_decoupage()
    r = rapport["resume"]
    print(
        f"[decoupage] Docs={r['documents_retenus']}/{r['documents_disponibles']} | "
        f"Pages={r['pages_retenues']}/{r['pages_disponibles']} (exclues={r['pages_exclues']}) | "
        f"Chunks={r['nombre_total_chunks']} | "
        f"Taille min/moy/med/max={r['taille_minimale']}/{r['taille_moyenne']}/{r['taille_mediane']}/{r['taille_maximale']} | "
        f"Chevauchement moy={r['chevauchement_moyen_reel']} | Durée={rapport['duree_secondes']}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
