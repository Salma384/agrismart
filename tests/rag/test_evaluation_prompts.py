"""Tests unitaires de src/rag/evaluation_prompts.py (sans Ollama réel)."""

import json
from pathlib import Path

from src.rag import evaluation_prompts


def test_evaluation_prompts_reprise_et_gestion_erreur_ollama(tmp_path, monkeypatch):
    q_path = tmp_path / "questions.jsonl"
    q_path.write_text(
        json.dumps({"id": "PE01", "question": "Symptômes mildiou ?", "categorie": "symptomes", "disponibilite_attendue": True}) + "\n"
        + json.dumps({"id": "PE02", "question": "Capitale du Japon ?", "categorie": "absence_info", "disponibilite_attendue": False}) + "\n",
        encoding="utf-8",
    )
    sortie = tmp_path / "out"

    monkeypatch.setattr(
        evaluation_prompts,
        "rechercher_passages",
        lambda q, mode="hybride", config=None: {
            "trouve": "mildiou" in q.lower(),
            "passages": [
                {
                    "id_document": "DOC010",
                    "id_chunk": "DOC010_P0001_C0001",
                    "titre": "Guide",
                    "date_publication": "2020",
                    "page": 1,
                    "texte": "Feutrage blanc.",
                }
            ] if "mildiou" in q.lower() else [],
        },
    )

    appels = {"n": 0}

    def faux_gen(msgs):
        appels["n"] += 1
        if appels["n"] == 2:
            raise ConnectionError("Ollama coupé")
        return "Réponse test (Source : Guide, 2020, page 1)."

    r1 = evaluation_prompts.executer_comparaison_prompts(
        questions_path=q_path,
        sortie_dir=sortie,
        reprendre=False,
        generateur=faux_gen,
    )
    assert r1["nb_erreurs"] == 1
    assert r1["synthese_par_strategie"]["zero_shot"]["reponses_reussies"] == 2

    # Reprise : ne doit régénérer que la stratégie en erreur (appels["n"] passe de 6 à 7)
    r2 = evaluation_prompts.executer_comparaison_prompts(
        questions_path=q_path,
        sortie_dir=sortie,
        reprendre=True,
        generateur=lambda msgs: "Réponse reprise.",
    )
    assert r2["nb_erreurs"] == 0
    assert r2["synthese_par_strategie"]["few_shot"]["reponses_reussies"] == 2
