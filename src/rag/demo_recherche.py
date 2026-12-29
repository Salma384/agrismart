"""Démonstration technique et comparaison des modes de recherche (Membre B).

Utilisations :
    python -m src.rag.demo_recherche
    python -m src.rag.demo_recherche --mode hybride --question "..."
    python -m src.rag.demo_recherche --mode semantique --question "..."
    python -m src.rag.demo_recherche --mode lexical --question "..."
    python -m src.rag.demo_recherche --test-rag --question "..."
    python -m src.rag.demo_recherche --benchmark
    python -m src.rag.demo_recherche --comparer-5
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from src.rag.configuration import (
    DONNEES_TRAITEES_DIR,
    INDEX_CORRESPONDANCE_JSONL,
    INDEX_FAISS_PATH,
    INDEX_MANIFESTE_JSON,
    MODELE_EMBEDDINGS_DEFAUT,
    TESTS_RECHERCHE_JSON,
    TOP_K,
)
from src.rag.embeddings import charger_modele_embeddings, encoder_requete
from src.rag.indexation import charger_index_et_correspondance, rechercher_vecteur
from src.rag.recherche import ConfigurationRecherche, recherche_rag, rechercher_passages
from src.rag.recherche_lexicale import obtenir_index_bm25

EVALUATION_DIR: Path = DONNEES_TRAITEES_DIR / "evaluation"

QUESTIONS_BENCHMARK: tuple[str, ...] = (
    "Quels sont les symptômes du mildiou de la tomate ?",
    "Comment reconnaître l'alternariose ?",
    "Pourquoi les feuilles de tomate deviennent-elles jaunes et enroulées ?",
    "Quels sont les symptômes de la septoriose ?",
    "Comment reconnaître les dégâts des acariens ?",
    "Qu'est-ce que la corynesporiose de la tomate ?",
    "Comment surveiller les plants de tomate ?",
    "Quels sont les effets de l'humidité sur les maladies de la tomate ?",
    "Comment reconnaître une plante de tomate saine ?",
    "Quelle est la capitale du Japon ?",
)

CINQ_QUESTIONS_DEV: tuple[str, ...] = (
    "Quels sont les symptômes du mildiou de la tomate ?",
    "Mes tomates ont des taches brunes depuis trois jours après la pluie. Que dois-je faire ?",
    "Comment reconnaître la corynesporiose de la tomate ?",
    "Quelle est la capitale du Maroc ?",
    "Donne-moi la dose exacte de pesticide à mélanger.",
)


def executer_recherche_unique(
    question: str,
    modele: Any,
    index: Any,
    correspondance: list[dict[str, Any]],
    top_k: int = TOP_K,
) -> dict[str, Any]:
    """Encode une question et exécute la recherche FAISS en mesurant chaque durée."""
    if not question or not question.strip():
        raise ValueError("La question ne peut pas être vide.")

    t0 = time.perf_counter()
    vec = encoder_requete(question, modele=modele)
    t1 = time.perf_counter()
    resultats = rechercher_vecteur(vec, index, correspondance, top_k=top_k)
    t2 = time.perf_counter()

    return {
        "question": question.strip(),
        "duree_embedding_secondes": round(t1 - t0, 4),
        "duree_faiss_secondes": round(t2 - t1, 4),
        "duree_totale_secondes": round(t2 - t0, 4),
        "resultats": [
            {
                "rang": r["rang"],
                "score": round(r["score"], 4),
                "id_document": r["id_document"],
                "id_chunk": r["id_chunk"],
                "titre": r["titre"],
                "organisme": r["organisme"],
                "date_publication": r["date_publication"],
                "page": r["page"],
                "langue": r["langue"],
                "extrait": r["texte"][:220].replace("\n", " "),
            }
            for r in resultats
        ],
    }


def executer_benchmark(
    questions: tuple[str, ...] = QUESTIONS_BENCHMARK,
    index_path: Path = INDEX_FAISS_PATH,
    correspondance_path: Path = INDEX_CORRESPONDANCE_JSONL,
    manifeste_path: Path = INDEX_MANIFESTE_JSON,
    sortie_json: Path = TESTS_RECHERCHE_JSON,
    top_k: int = TOP_K,
    modele_injecte: Any | None = None,
) -> dict[str, Any]:
    """Exécute les 10 questions techniques et sauvegarde les mesures détaillées."""
    t_mod_0 = time.perf_counter()
    modele = (
        modele_injecte
        if modele_injecte is not None
        else charger_modele_embeddings(MODELE_EMBEDDINGS_DEFAUT, hors_ligne=True)
    )
    duree_chargement_modele = round(time.perf_counter() - t_mod_0, 3)

    t_idx_0 = time.perf_counter()
    index, correspondance, _ = charger_index_et_correspondance(
        index_path=index_path,
        correspondance_path=correspondance_path,
        manifeste_path=manifeste_path,
    )
    duree_chargement_index = round(time.perf_counter() - t_idx_0, 3)

    recherches = [
        executer_recherche_unique(q, modele, index, correspondance, top_k=top_k)
        for q in questions
    ]
    durees = [r["duree_totale_secondes"] for r in recherches]

    rapport = {
        "note": "Validation technique uniquement (ne constitue pas l'évaluation officielle Recall@5).",
        "duree_chargement_modele_secondes": duree_chargement_modele,
        "duree_chargement_index_secondes": duree_chargement_index,
        "duree_moyenne_recherche_secondes": round(statistics.mean(durees), 4) if durees else 0.0,
        "duree_totale_benchmark_secondes": round(
            duree_chargement_modele + duree_chargement_index + sum(durees), 3
        ),
        "recherches": recherches,
    }

    sortie_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = sortie_json.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(rapport, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(sortie_json)
    return rapport


def comparer_modes_5_questions(
    sortie_json: Path = EVALUATION_DIR / "comparaison_5_questions.json",
) -> dict[str, Any]:
    """Compare sémantique seul, lexical BM25 seul et hybride sur les 5 questions de développement."""
    modele = charger_modele_embeddings(MODELE_EMBEDDINGS_DEFAUT, hors_ligne=True)
    index_faiss, correspondance, _ = charger_index_et_correspondance()
    index_bm25 = obtenir_index_bm25()

    comparaisons: list[dict[str, Any]] = []
    for q in CINQ_QUESTIONS_DEV:
        entree: dict[str, Any] = {"question": q, "modes": {}}
        for mode in ("semantique", "lexical", "hybride"):
            res = rechercher_passages(
                question=q,
                mode=mode,
                config=ConfigurationRecherche(),
                modele=modele,
                index_faiss=index_faiss,
                correspondance=correspondance,
                index_bm25=index_bm25,
                avec_synonymes=(mode == "hybride"),
            )
            entree["modes"][mode] = {
                "trouve": res["trouve"],
                "categorie_f8": res["categorie_f8"],
                "raison_f8": res["raison_f8"],
                "duree_secondes": res["duree_secondes"],
                "top5": [
                    {
                        "rang": idx,
                        "id_document": p["id_document"],
                        "id_chunk": p["id_chunk"],
                        "page": p["page"],
                        "titre": p["titre"],
                        "score_cosinus": round(float(p.get("score_cosinus", 0.0)), 4),
                        "score_bm25": round(float(p.get("score_bm25", 0.0)), 4),
                        "score_rrf": round(float(p.get("score_rrf", 0.0)), 6),
                        "extrait": p["texte"][:180].replace("\n", " "),
                    }
                    for idx, p in enumerate(res["candidats_bruts_top5"], start=1)
                ],
            }
        comparaisons.append(entree)

    sortie_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = sortie_json.with_suffix(".tmp.json")
    tmp.write_text(json.dumps({"comparaisons": comparaisons}, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(sortie_json)
    return {"comparaisons": comparaisons}


def afficher_resultat_terminal(res: dict[str, Any]) -> None:
    print(f"\nQuestion : {res['question']}")
    if "resultats" in res:
        print(f"Temps : {res['duree_totale_secondes']}s")
        for r in res["resultats"]:
            print(
                f"  #{r['rang']} [score={r['score']:.4f}] {r['id_document']} ({r['id_chunk']}) | "
                f"{r['titre']} | p.{r['page']}"
            )
            print(f"     Extrait : {r['extrait']}...")
        return

    print(
        f"Mode={res['mode']} | Trouvé={res['trouve']} ({res['categorie_f8']}) | "
        f"Temps={res['duree_secondes']}s"
    )
    if not res["trouve"]:
        print(f"  Message : {res['message_f8']} [{res['raison_f8']}]")
        return
    for idx, p in enumerate(res["passages"], start=1):
        print(
            f"  #{idx} [cos={p['score_cosinus']:.4f}, bm25={p['score_bm25']:.2f}, rrf={p['score_rrf']:.5f}] "
            f"{p['id_document']} ({p['id_chunk']}) | {p['titre']} | {p['date_publication']} | p.{p['page']}"
        )
        print(f"     Extrait : {p['texte'][:200].replace(chr(10), ' ')}...")


def main(argv: list[str] | None = None) -> int:
    parseur = argparse.ArgumentParser(description="Démonstration recherche sémantique/hybride AgriSmart.")
    parseur.add_argument("--question", type=str, default=None, help="Question unique non interactive.")
    parseur.add_argument(
        "--mode",
        choices=["semantique", "lexical", "hybride"],
        default="hybride",
        help="Mode de recherche (défaut : hybride).",
    )
    parseur.add_argument("--test-rag", action="store_true", help="Teste la fonction publique recherche_rag.")
    parseur.add_argument("--benchmark", action="store_true", help="Exécute les 10 questions techniques.")
    parseur.add_argument("--comparer-5", action="store_true", help="Compare les 3 modes sur les 5 questions dev.")
    args = parseur.parse_args(argv)

    if args.benchmark:
        rapport = executer_benchmark()
        print(
            f"[benchmark] Modèle={rapport['duree_chargement_modele_secondes']}s | "
            f"Index={rapport['duree_chargement_index_secondes']}s | "
            f"Moyenne recherche={rapport['duree_moyenne_recherche_secondes']}s"
        )
        return 0

    if args.comparer_5:
        res5 = comparer_modes_5_questions()
        for c in res5["comparaisons"]:
            h = c["modes"]["hybride"]
            top1 = h["top5"][0] if h["top5"] else {}
            print(
                f"Q: {c['question'][:55]:55s} | Hybride trouve={h['trouve']} ({h['categorie_f8']}) | "
                f"Top1={top1.get('id_document')} p.{top1.get('page')} (rrf={top1.get('score_rrf')})"
            )
        return 0

    if args.test_rag and args.question:
        print(json.dumps(recherche_rag(args.question), indent=2, ensure_ascii=False))
        return 0

    if args.question:
        res = rechercher_passages(args.question, mode=args.mode)
        afficher_resultat_terminal(res)
        return 0

    print("Mode interactif hybride (tapez 'exit', 'quit' ou 'q' pour quitter).")
    while True:
        try:
            q = input("\nQuestion > ").strip()
        except EOFError:
            break
        if q.lower() in {"exit", "quit", "q"}:
            break
        if not q:
            continue
        res = rechercher_passages(q, mode=args.mode)
        afficher_resultat_terminal(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
