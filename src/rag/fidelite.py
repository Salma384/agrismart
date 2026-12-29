"""Préparation et calcul de la grille d'évaluation humaine de fidélité (20 réponses)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from src.rag.configuration import DOSSIER_DATA, RACINE_PROJET

GRILLE_FIDELITE_CSV: Path = RACINE_PROJET / "docs" / "rag" / "grille_evaluation_fidelite.csv"

COLONNES_GRILLE_FIDELITE: tuple[str, ...] = (
    "id_question",
    "question",
    "reponse",
    "references",
    "evaluation_membre_1",
    "evaluation_membre_2",
    "citation_correcte_membre_1",
    "citation_correcte_membre_2",
    "commentaire_membre_1",
    "commentaire_membre_2",
    "decision_finale",
)

STATUTS_NON_EVALUE = frozenset({"", "non_evalue", "en_attente"})


def preparer_grille_fidelite(
    reponses_jsonl: Path,
    sortie_csv: Path = GRILLE_FIDELITE_CSV,
    nb_lignes: int = 20,
) -> Path:
    """Initialise la grille CSV de fidélité (20 réponses) sans inventer de notation."""
    if not reponses_jsonl.exists():
        raise FileNotFoundError(f"Fichier de réponses introuvable : {reponses_jsonl}")

    lignes = [
        json.loads(l)
        for l in reponses_jsonl.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ][:nb_lignes]

    sortie_csv.parent.mkdir(parents=True, exist_ok=True)
    with sortie_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(COLONNES_GRILLE_FIDELITE))
        writer.writeheader()
        for item in lignes:
            refs = " ; ".join(
                f"{r.get('id_document')} ({r.get('titre')}, {r.get('date_publication')}, p.{r.get('page')})"
                for r in item.get("references", [])
            )
            rep = item.get("reponse") or f"[En attente de génération Ollama : {item.get('erreur', 'non disponible')}]"
            writer.writerow(
                {
                    "id_question": item["id_question"],
                    "question": item["question"],
                    "reponse": rep,
                    "references": refs or "Aucune référence (abstention)",
                    "evaluation_membre_1": "non_evalue",
                    "evaluation_membre_2": "non_evalue",
                    "citation_correcte_membre_1": "non_evalue",
                    "citation_correcte_membre_2": "non_evalue",
                    "commentaire_membre_1": "",
                    "commentaire_membre_2": "",
                    "decision_finale": "non_evalue",
                }
            )
    return sortie_csv


def calculer_resultats_fidelite(grille_csv: Path = GRILLE_FIDELITE_CSV) -> dict[str, Any]:
    """Calcule les résultats uniquement après saisie effective des évaluations humaines."""
    if not grille_csv.exists():
        raise FileNotFoundError(f"Grille introuvable : {grille_csv}")

    with grille_csv.open("r", encoding="utf-8", newline="") as f:
        lignes = list(csv.DictReader(f))

    evaluees = [
        l for l in lignes
        if l.get("evaluation_membre_1", "").strip().lower() not in STATUTS_NON_EVALUE
        and l.get("evaluation_membre_2", "").strip().lower() not in STATUTS_NON_EVALUE
        and l.get("decision_finale", "").strip().lower() not in STATUTS_NON_EVALUE
    ]

    if not evaluees:
        return {
            "statut": "évaluation en attente",
            "nb_total": len(lignes),
            "nb_evaluees": 0,
            "taux_fidelite": None,
            "objectif_16_sur_20_atteint": False,
        }

    fideles = sum(
        1 for l in evaluees if l.get("decision_finale", "").strip().lower() in {"fidele", "oui", "1", "true"}
    )
    taux = round(fideles / len(evaluees), 4)
    return {
        "statut": "evaluee" if len(evaluees) == len(lignes) else "partiellement_evaluee",
        "nb_total": len(lignes),
        "nb_evaluees": len(evaluees),
        "nb_fideles": fideles,
        "taux_fidelite": taux,
        "objectif_16_sur_20_atteint": fideles >= 16 and len(evaluees) >= 20,
    }
