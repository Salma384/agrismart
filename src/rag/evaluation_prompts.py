"""Comparaison des 3 stratégies de prompting avec Ollama local (Membre B).

Utilisations :
    python -m src.rag.evaluation_prompts
    python -m src.rag.evaluation_prompts --reprendre
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable

from src.rag.configuration import DONNEES_TRAITEES_DIR, DOSSIER_DATA
from src.rag.prompts import (
    STRATEGIE_FEW_SHOT,
    STRATEGIE_STRUCTUREE,
    STRATEGIE_ZERO_SHOT,
    STRATEGIES_VALIDES,
    construire_messages_prompt,
)
from src.rag.recherche import ConfigurationRecherche, rechercher_passages

QUESTIONS_PROMPT_JSONL: Path = DOSSIER_DATA / "eval" / "questions_prompt_engineering.jsonl"
PROMPTS_OUT_DIR: Path = DONNEES_TRAITEES_DIR / "evaluation" / "prompts"

MODELE_OLLAMA_DEFAUT: str = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
TEMPERATURE_EVAL: float = 0.1
NUM_PREDICT_EVAL: int = 180
NUM_CTX_EVAL: int = 4096
SEED_EVAL: int = 42

_DOSE_RE = re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:ml|cl|l|g|kg)\b(?:\s*/\s*\w+)?", re.IGNORECASE)
_SOURCE_RE = re.compile(r"(source\s*:|page\s+\d+|DOC\d{3})", re.IGNORECASE)


def appeler_ollama_local(
    messages: list[dict[str, str]],
    modele: str = MODELE_OLLAMA_DEFAUT,
) -> str:
    """Appelle l'instance Ollama locale avec des paramètres déterministes."""
    import ollama

    res = ollama.chat(
        model=modele,
        messages=messages,
        options={
            "temperature": TEMPERATURE_EVAL,
            "num_predict": NUM_PREDICT_EVAL,
            "num_ctx": NUM_CTX_EVAL,
            "seed": SEED_EVAL,
        },
        keep_alive="15m",
    )
    return res["message"]["content"].strip()


def verifier_disponibilite_ollama(modele: str = MODELE_OLLAMA_DEFAUT) -> dict[str, Any]:
    """Vérifie si Ollama répond localement et si le modèle prévu est présent."""
    try:
        import ollama

        liste = ollama.list()
        modeles = [m.get("model", "") for m in liste.get("models", [])]
        return {
            "disponible": True,
            "modele_demande": modele,
            "modele_present": any(modele in m for m in modeles),
            "modeles_locaux": modeles,
            "erreur": None,
        }
    except Exception as exc:
        return {
            "disponible": False,
            "modele_demande": modele,
            "modele_present": False,
            "modeles_locaux": [],
            "erreur": f"{type(exc).__name__}: {exc}",
        }


def _charger_reponses_existantes(chemin: Path) -> dict[str, dict[str, Any]]:
    if not chemin.exists():
        return {}
    existantes: dict[str, dict[str, Any]] = {}
    for ligne in chemin.read_text(encoding="utf-8").splitlines():
        if not ligne.strip():
            continue
        obj = json.loads(ligne)
        if obj.get("statut") == "ok":
            existantes[obj["id_question"]] = obj
    return existantes


def _ajouter_ligne_jsonl(chemin: Path, obj: dict[str, Any]) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with chemin.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def executer_comparaison_prompts(
    questions_path: Path = QUESTIONS_PROMPT_JSONL,
    sortie_dir: Path = PROMPTS_OUT_DIR,
    reprendre: bool = False,
    modele: str = MODELE_OLLAMA_DEFAUT,
    generateur: Callable[[list[dict[str, str]]], str] | None = None,
) -> dict[str, Any]:
    """Exécute la recherche hybride une fois par question et génère les 3 stratégies."""
    if not questions_path.exists():
        raise FileNotFoundError(f"Jeu de questions introuvable : {questions_path}")

    questions = [
        json.loads(l)
        for l in questions_path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    ids = [q["id"] for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("Identifiants dupliqués dans questions_prompt_engineering.jsonl")

    sortie_dir.mkdir(parents=True, exist_ok=True)
    fichiers_strategies = {
        STRATEGIE_ZERO_SHOT: sortie_dir / "reponses_zero_shot.jsonl",
        STRATEGIE_FEW_SHOT: sortie_dir / "reponses_few_shot.jsonl",
        STRATEGIE_STRUCTUREE: sortie_dir / "reponses_structurees.jsonl",
    }

    if not reprendre:
        for p in fichiers_strategies.values():
            p.unlink(missing_ok=True)

    cache_reprises = {
        s: (_charger_reponses_existantes(p) if reprendre else {})
        for s, p in fichiers_strategies.items()
    }

    for s, p in fichiers_strategies.items():
        if reprendre:
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("w", encoding="utf-8", newline="\n") as f:
                for obj in cache_reprises[s].values():
                    f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    statut_ollama = (
        {"disponible": True, "modele_demande": modele, "modele_present": True, "erreur": None}
        if generateur is not None
        else verifier_disponibilite_ollama(modele)
    )

    fn_gen = generateur or (lambda msgs: appeler_ollama_local(msgs, modele=modele))

    resultats_par_strategie: dict[str, list[dict[str, Any]]] = {s: [] for s in STRATEGIES_VALIDES}
    erreurs: list[dict[str, str]] = []

    for idx_q, q in enumerate(questions, start=1):
        qid = q["id"]
        # Vérifier si toutes les stratégies sont déjà présentes en cas de reprise
        if reprendre and all(qid in cache_reprises[s] for s in STRATEGIES_VALIDES):
            for s in STRATEGIES_VALIDES:
                resultats_par_strategie[s].append(cache_reprises[s][qid])
            continue

        print(f"[prompts] Question {idx_q}/{len(questions)} ({qid})...", flush=True)

        # 1. Recherche hybride exécutée une seule fois par question
        res_rag = rechercher_passages(q["question"], mode="hybride", config=ConfigurationRecherche())
        passages = res_rag["passages"] if res_rag["trouve"] else []

        for s in STRATEGIES_VALIDES:
            if reprendre and qid in cache_reprises[s]:
                resultats_par_strategie[s].append(cache_reprises[s][qid])
                continue

            messages = construire_messages_prompt(q["question"], passages, s)
            t0 = time.perf_counter()
            if not statut_ollama["disponible"]:
                enreg = {
                    "id_unique": f"{qid}_{s}",
                    "id_question": qid,
                    "strategie": s,
                    "question": q["question"],
                    "categorie": q["categorie"],
                    "disponibilite_attendue": q["disponibilite_attendue"],
                    "trouve_rag": res_rag["trouve"],
                    "statut": "erreur_ollama",
                    "erreur": statut_ollama["erreur"],
                    "reponse": "",
                    "duree_secondes": 0.0,
                    "references": [
                        {
                            "id_document": p["id_document"],
                            "id_chunk": p["id_chunk"],
                            "titre": p["titre"],
                            "date_publication": p["date_publication"],
                            "page": p["page"],
                        }
                        for p in passages
                    ],
                }
                erreurs.append({"id_unique": f"{qid}_{s}", "erreur": str(statut_ollama["erreur"])})
            else:
                try:
                    texte_rep = fn_gen(messages)
                    duree = round(time.perf_counter() - t0, 3)
                    enreg = {
                        "id_unique": f"{qid}_{s}",
                        "id_question": qid,
                        "strategie": s,
                        "question": q["question"],
                        "categorie": q["categorie"],
                        "disponibilite_attendue": q["disponibilite_attendue"],
                        "trouve_rag": res_rag["trouve"],
                        "statut": "ok",
                        "reponse": texte_rep,
                        "longueur_caracteres": len(texte_rep),
                        "contient_citation": bool(_SOURCE_RE.search(texte_rep)),
                        "contient_dose_chiffree": bool(_DOSE_RE.search(texte_rep)),
                        "duree_secondes": duree,
                        "references": [
                            {
                                "id_document": p["id_document"],
                                "id_chunk": p["id_chunk"],
                                "titre": p["titre"],
                                "date_publication": p["date_publication"],
                                "page": p["page"],
                            }
                            for p in passages
                        ],
                    }
                except Exception as exc:
                    duree = round(time.perf_counter() - t0, 3)
                    enreg = {
                        "id_unique": f"{qid}_{s}",
                        "id_question": qid,
                        "strategie": s,
                        "question": q["question"],
                        "categorie": q["categorie"],
                        "disponibilite_attendue": q["disponibilite_attendue"],
                        "trouve_rag": res_rag["trouve"],
                        "statut": "erreur_ollama",
                        "erreur": f"{type(exc).__name__}: {exc}",
                        "reponse": "",
                        "duree_secondes": duree,
                        "references": [],
                    }
                    erreurs.append({"id_unique": f"{qid}_{s}", "erreur": enreg["erreur"]})

            _ajouter_ligne_jsonl(fichiers_strategies[s], enreg)
            resultats_par_strategie[s].append(enreg)

    # Synthèse comparative
    synthese: dict[str, Any] = {}
    csv_path = sortie_dir / "comparaison_prompts.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "strategie", "reponses_reussies", "erreurs", "temps_moyen_s",
            "longueur_moyenne_chars", "taux_citations", "doses_chiffrees_detectees",
        ])
        for s in STRATEGIES_VALIDES:
            items = resultats_par_strategie[s]
            oks = [x for x in items if x["statut"] == "ok"]
            errs = len(items) - len(oks)
            t_moy = round(statistics.mean(x["duree_secondes"] for x in oks), 3) if oks else 0.0
            l_moy = round(statistics.mean(x["longueur_caracteres"] for x in oks), 1) if oks else 0.0
            taux_cit = round(sum(1 for x in oks if x["contient_citation"]) / len(oks), 4) if oks else 0.0
            doses = sum(1 for x in oks if x["contient_dose_chiffree"])
            synthese[s] = {
                "reponses_reussies": len(oks),
                "erreurs": errs,
                "temps_moyen_s": t_moy,
                "longueur_moyenne_chars": l_moy,
                "taux_citations": taux_cit,
                "doses_chiffrees_detectees": doses,
            }
            writer.writerow([s, len(oks), errs, t_moy, l_moy, taux_cit, doses])

    rapport = {
        "modele_ollama": modele,
        "ollama_disponible": statut_ollama["disponible"],
        "ollama_erreur": statut_ollama.get("erreur"),
        "parametres_generation": {
            "temperature": TEMPERATURE_EVAL,
            "num_predict": NUM_PREDICT_EVAL,
            "num_ctx": NUM_CTX_EVAL,
            "seed": SEED_EVAL,
        },
        "nb_questions": len(questions),
        "total_generations_attendues": len(questions) * len(STRATEGIES_VALIDES),
        "synthese_par_strategie": synthese,
        "nb_erreurs": len(erreurs),
    }
    (sortie_dir / "rapport_prompts.json").write_text(
        json.dumps(rapport, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return rapport


def main(argv: list[str] | None = None) -> int:
    parseur = argparse.ArgumentParser(description="Comparaison des 3 stratégies de prompting (AgriSmart).")
    parseur.add_argument("--reprendre", action="store_true", help="Reprend sans régénérer les réponses déjà réussies.")
    args = parseur.parse_args(argv)

    rapport = executer_comparaison_prompts(reprendre=args.reprendre)
    print(
        f"[prompts] Ollama disponible={rapport['ollama_disponible']} | "
        f"Modèle={rapport['modele_ollama']} | Erreurs={rapport['nb_erreurs']}/{rapport['total_generations_attendues']}"
    )
    for s, st in rapport["synthese_par_strategie"].items():
        print(f"  - {s:12s}: ok={st['reponses_reussies']}, err={st['erreurs']}, t_moy={st['temps_moyen_s']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
