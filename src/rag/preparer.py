"""Orchestrateur reproductible de préparation du pipeline RAG (Membre B).

Utilisations :
    python -m src.rag.preparer
    python -m src.rag.preparer --verifier
    python -m src.rag.preparer --reconstruire

Réutilise collecte, extraction, decoupage, embeddings et indexation sans dupliquer leur logique.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from src.rag.collecte import executer_collecte
from src.rag.configuration import DONNEES_TRAITEES_DIR
from src.rag.decoupage import executer_decoupage, verifier_decoupage
from src.rag.embeddings import executer_embeddings, verifier_embeddings
from src.rag.extraction import executer_extraction, verifier_extraction
from src.rag.indexation import construire_index_faiss, verifier_index_faiss

RAPPORT_PREPARATION_JSON: Path = DONNEES_TRAITEES_DIR / "rapport_preparation.json"


def verifier_pipeline_complet() -> dict[str, Any]:
    """Contrôle l'intégrité de toutes les ressources locales sans téléchargement ni calcul."""
    bilan_collecte = executer_collecte(verifier_seulement=True)
    bilan_extraction = verifier_extraction()
    bilan_decoupage = verifier_decoupage()
    bilan_embeddings = verifier_embeddings()
    bilan_index = verifier_index_faiss()

    return {
        "mode": "verification",
        "valide": (
            bilan_extraction["valide"]
            and bilan_decoupage["valide"]
            and bilan_embeddings["valide"]
            and bilan_index["valide"]
        ),
        "collecte": bilan_collecte["resume"],
        "extraction": bilan_extraction,
        "decoupage": bilan_decoupage,
        "embeddings": bilan_embeddings,
        "indexation": bilan_index,
    }


def preparer_pipeline_complet(
    reconstruire: bool = False,
    hors_ligne: bool = False,
    rapport_path: Path = RAPPORT_PREPARATION_JSON,
) -> dict[str, Any]:
    """Exécute les étapes de préparation RAG en réutilisant les ressources valides."""
    r_collecte = executer_collecte(verifier_seulement=False)
    r_extraction = executer_extraction()
    r_decoupage = executer_decoupage()
    r_embeddings = executer_embeddings(hors_ligne=hors_ligne)
    r_indexation = construire_index_faiss(reconstruire=reconstruire)

    rapport = {
        "mode": "reconstruction" if reconstruire else "preparation",
        "collecte": r_collecte["resume"],
        "extraction": r_extraction["resume"],
        "decoupage": r_decoupage["resume"],
        "embeddings": {
            "modele": r_embeddings["modele"],
            "dimension": r_embeddings["dimension"],
            "nombre_vecteurs": r_embeddings["nombre_vecteurs"],
        },
        "indexation": {
            "type_index": r_indexation["type_index"],
            "nombre_vecteurs": r_indexation["nombre_vecteurs"],
            "controles_integrite": r_indexation["controles_integrite"],
        },
    }
    rapport_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = rapport_path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(rapport, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(rapport_path)
    return rapport


def main(argv: list[str] | None = None) -> int:
    parseur = argparse.ArgumentParser(description="Préparation et vérification du pipeline RAG AgriSmart.")
    parseur.add_argument("--verifier", action="store_true", help="Vérifie l'intégrité locale sans calcul.")
    parseur.add_argument("--reconstruire", action="store_true", help="Force la reconstruction de l'index FAISS.")
    parseur.add_argument("--hors-ligne", action="store_true", help="Utilise uniquement le cache local Hugging Face.")
    args = parseur.parse_args(argv)

    if args.verifier:
        bilan = verifier_pipeline_complet()
        print(
            f"[preparer --verifier] Valide={bilan['valide']} | "
            f"Docs valides={bilan['collecte']['valides_localement']} | "
            f"Pages={bilan['extraction']['pages_nettoyees']} | "
            f"Chunks={bilan['decoupage']['nombre_total_chunks']} | "
            f"Vecteurs FAISS={bilan['indexation']['nombre_vecteurs']}"
        )
        return 0 if bilan["valide"] else 1

    rapport = preparer_pipeline_complet(reconstruire=args.reconstruire, hors_ligne=args.hors_ligne)
    print(
        f"[preparer] Docs={rapport['collecte']['valides_localement']} | "
        f"Pages={rapport['extraction']['pages_extraites']} | "
        f"Chunks={rapport['decoupage']['nombre_total_chunks']} | "
        f"Index={rapport['indexation']['nombre_vecteurs']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
