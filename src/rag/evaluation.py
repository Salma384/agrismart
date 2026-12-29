"""Évaluation scientifique Recall@5, Precision@1/5, Hit@5 et MRR (Membre B).

Utilisations :
    python -m src.rag.evaluation
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any

from src.rag.configuration import (
    DONNEES_TRAITEES_DIR,
    DOSSIER_DATA,
    INDEX_MANIFESTE_JSON,
    MODELE_EMBEDDINGS_DEFAUT,
    TOP_K,
)
from src.rag.embeddings import charger_modele_embeddings
from src.rag.indexation import charger_index_et_correspondance
from src.rag.recherche import ConfigurationRecherche, rechercher_passages
from src.rag.recherche_lexicale import obtenir_index_bm25

QUESTIONS_TEST_RAG_JSONL: Path = DOSSIER_DATA / "eval" / "questions_test_rag.jsonl"
EVALUATION_DIR: Path = DONNEES_TRAITEES_DIR / "evaluation"


def _passage_correspond(retrouve: dict[str, Any], attendu: dict[str, Any]) -> bool:
    """Vérifie si un passage retrouvé correspond à un passage attendu."""
    if attendu.get("id_chunk") and retrouve.get("id_chunk") == attendu["id_chunk"]:
        return True
    return (
        retrouve.get("id_document") == attendu.get("id_document")
        and int(retrouve.get("page", -1)) == int(attendu.get("page", -2))
    )


def calculer_metriques_question(
    passages_retrouves: list[dict[str, Any]],
    passages_attendus: list[dict[str, Any]],
    k: int = 5,
) -> dict[str, float]:
    """Calcule Precision@1, Precision@5, Recall@5, Hit@5 et RR pour une question."""
    top_k = passages_retrouves[:k]
    if not passages_attendus:
        return {"precision_1": 0.0, "precision_5": 0.0, "recall_5": 0.0, "hit_5": 0.0, "rr": 0.0}

    # Associer chaque attendu à son meilleur rang retrouvé (sans double comptage)
    attendus_retrouves = 0
    for att in passages_attendus:
        if any(_passage_correspond(ret, att) for ret in top_k):
            attendus_retrouves += 1

    pertinents_dans_top_k = 0
    premier_rang_pertinent: int | None = None
    for rang, ret in enumerate(top_k, start=1):
        if any(_passage_correspond(ret, att) for att in passages_attendus):
            pertinents_dans_top_k += 1
            if premier_rang_pertinent is None:
                premier_rang_pertinent = rang

    p1 = 1.0 if (top_k and any(_passage_correspond(top_k[0], att) for att in passages_attendus)) else 0.0
    p5 = pertinents_dans_top_k / k
    r5 = attendus_retrouves / len(passages_attendus)
    hit5 = 1.0 if attendus_retrouves > 0 else 0.0
    rr = (1.0 / premier_rang_pertinent) if premier_rang_pertinent is not None else 0.0

    return {
        "precision_1": p1,
        "precision_5": p5,
        "recall_5": r5,
        "hit_5": hit5,
        "rr": rr,
    }


def agreger_metriques(
    resultats_questions: list[dict[str, Any]],
    cle_metriques: str = "metriques_brutes",
) -> dict[str, float]:
    """Agrège les métriques et latences sur l'ensemble des questions."""
    if not resultats_questions:
        return {}
    durees = sorted(r["duree_secondes"] for r in resultats_questions)
    idx_p95 = min(len(durees) - 1, max(0, int(0.95 * len(durees)) - 1))
    return {
        "nb_questions": len(resultats_questions),
        "precision_1": round(statistics.mean(r[cle_metriques]["precision_1"] for r in resultats_questions), 4),
        "precision_5": round(statistics.mean(r[cle_metriques]["precision_5"] for r in resultats_questions), 4),
        "recall_5": round(statistics.mean(r[cle_metriques]["recall_5"] for r in resultats_questions), 4),
        "hit_5": round(statistics.mean(r[cle_metriques]["hit_5"] for r in resultats_questions), 4),
        "mrr": round(statistics.mean(r[cle_metriques]["rr"] for r in resultats_questions), 4),
        "temps_moyen_s": round(statistics.mean(durees), 4),
        "temps_median_s": round(statistics.median(durees), 4),
        "temps_p95_s": round(durees[idx_p95], 4),
    }


def charger_questions_evaluation(chemin_jsonl: Path = QUESTIONS_TEST_RAG_JSONL) -> list[dict[str, Any]]:
    """Charge et valide l'unicité des identifiants du jeu d'évaluation."""
    if not chemin_jsonl.exists():
        raise FileNotFoundError(f"Jeu d'évaluation introuvable : {chemin_jsonl}")
    lignes = [
        json.loads(l)
        for l in chemin_jsonl.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    ids = [l["id"] for l in lignes]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Identifiants dupliqués détectés dans {chemin_jsonl}")
    return lignes


def executer_evaluation_rag(
    questions_path: Path = QUESTIONS_TEST_RAG_JSONL,
    sortie_dir: Path = EVALUATION_DIR,
    config: ConfigurationRecherche = ConfigurationRecherche(),
) -> dict[str, Any]:
    """Évalue sémantique seule, lexicale seule et hybride sur les 40 questions."""
    questions = charger_questions_evaluation(questions_path)
    modele = charger_modele_embeddings(MODELE_EMBEDDINGS_DEFAUT, hors_ligne=True)
    index_faiss, correspondance, manifeste = charger_index_et_correspondance()
    index_bm25 = obtenir_index_bm25()

    sortie_dir.mkdir(parents=True, exist_ok=True)
    fichiers_modes = {
        "semantique": sortie_dir / "resultats_semantique.json",
        "lexical": sortie_dir / "resultats_lexicale.json",
        "hybride": sortie_dir / "resultats_hybride.json",
    }

    synthese_modes: dict[str, Any] = {}
    erreurs_recherche: list[dict[str, Any]] = []

    for mode, chemin_sortie in fichiers_modes.items():
        details_q: list[dict[str, Any]] = []
        for q in questions:
            res = rechercher_passages(
                question=q["question"],
                mode=mode,
                config=config,
                modele=modele,
                index_faiss=index_faiss,
                correspondance=correspondance,
                index_bm25=index_bm25,
                avec_synonymes=(mode == "hybride"),
            )
            bruts = res["candidats_bruts_top5"]
            avec_f8 = res["passages"]  # vide si rejeté par F8

            m_brut = calculer_metriques_question(bruts, q["passages_attendus"], k=TOP_K)
            m_f8 = calculer_metriques_question(avec_f8, q["passages_attendus"], k=TOP_K)

            item = {
                "id": q["id"],
                "question": q["question"],
                "categorie": q["categorie"],
                "difficulte": q["difficulte"],
                "trouve_f8": res["trouve"],
                "categorie_f8": res["categorie_f8"],
                "duree_secondes": res["duree_secondes"],
                "passages_attendus": q["passages_attendus"],
                "top5_retrouves": [
                    {
                        "id_document": p["id_document"],
                        "id_chunk": p["id_chunk"],
                        "page": p["page"],
                        "score_cosinus": round(float(p.get("score_cosinus", 0.0)), 4),
                        "score_bm25": round(float(p.get("score_bm25", 0.0)), 4),
                        "score_rrf": round(float(p.get("score_rrf", 0.0)), 6),
                    }
                    for p in bruts
                ],
                "metriques_brutes": m_brut,
                "metriques_avec_f8": m_f8,
            }
            details_q.append(item)

            if mode == "hybride" and (m_brut["recall_5"] < 1.0 or not res["trouve"]):
                erreurs_recherche.append(item)

        resume_brut = agreger_metriques(details_q, "metriques_brutes")
        resume_f8 = agreger_metriques(details_q, "metriques_avec_f8")
        synthese_modes[mode] = {
            "retrieval_brut": resume_brut,
            "pipeline_avec_f8": resume_f8,
        }
        chemin_sortie.write_text(
            json.dumps(
                {
                    "mode": mode,
                    "retrieval_brut": resume_brut,
                    "pipeline_avec_f8": resume_f8,
                    "questions": details_q,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    # Export CSV comparatif
    csv_path = sortie_dir / "comparaison_recherche.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "methode", "evaluation", "nb_questions", "precision_1", "precision_5",
            "recall_5", "hit_5", "mrr", "temps_moyen_s", "temps_median_s", "temps_p95_s",
        ])
        for mode, stats in synthese_modes.items():
            for phase in ("retrieval_brut", "pipeline_avec_f8"):
                s = stats[phase]
                writer.writerow([
                    mode, phase, s["nb_questions"], s["precision_1"], s["precision_5"],
                    s["recall_5"], s["hit_5"], s["mrr"], s["temps_moyen_s"],
                    s["temps_median_s"], s["temps_p95_s"],
                ])

    (sortie_dir / "erreurs_recherche.json").write_text(
        json.dumps(erreurs_recherche, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    rapport_global = {
        "jeu_test": str(questions_path),
        "nb_questions": len(questions),
        "empreinte_index": {
            "modele": manifeste.get("modele"),
            "nombre_vecteurs": manifeste.get("nombre_vecteurs"),
            "empreinte_chunks_sha256": manifeste.get("empreinte_chunks_sha256"),
            "empreinte_index_sha256": manifeste.get("empreinte_index_sha256"),
        },
        "objectif_recall_5": 0.80,
        "objectif_atteint_hybride_brut": synthese_modes["hybride"]["retrieval_brut"]["recall_5"] >= 0.80,
        "objectif_atteint_hybride_f8": synthese_modes["hybride"]["pipeline_avec_f8"]["recall_5"] >= 0.80,
        "resultats": synthese_modes,
    }
    (sortie_dir / "rapport_evaluation_rag.json").write_text(
        json.dumps(rapport_global, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return rapport_global


def main() -> int:
    rapport = executer_evaluation_rag()
    for mode, stats in rapport["resultats"].items():
        b = stats["retrieval_brut"]
        f8 = stats["pipeline_avec_f8"]
        print(
            f"[{mode:10s}] BRUT: P@1={b['precision_1']:.4f} P@5={b['precision_5']:.4f} "
            f"R@5={b['recall_5']:.4f} Hit@5={b['hit_5']:.4f} MRR={b['mrr']:.4f} "
            f"(t_moy={b['temps_moyen_s']}s) | "
            f"F8: R@5={f8['recall_5']:.4f} Hit@5={f8['hit_5']:.4f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
