"""Tests unitaires de src/rag/evaluation.py et src/rag/fidelite.py (sans réseau)."""

from pathlib import Path

from src.rag import evaluation, fidelite


def test_calcul_metriques_question_multiples_attendus():
    attendus = [
        {"id_document": "D1", "id_chunk": "C1", "page": 1},
        {"id_document": "D2", "id_chunk": "C2", "page": 2},
    ]
    retrouves = [
        {"id_document": "D9", "id_chunk": "C9", "page": 9},
        {"id_document": "D1", "id_chunk": "C1", "page": 1},
        {"id_document": "D3", "id_chunk": "C3", "page": 3},
        {"id_document": "D2", "id_chunk": "C2", "page": 2},
        {"id_document": "D4", "id_chunk": "C4", "page": 4},
    ]
    m = evaluation.calculer_metriques_question(retrouves, attendus, k=5)
    assert m["precision_1"] == 0.0
    assert m["precision_5"] == 0.4
    assert m["recall_5"] == 1.0
    assert m["hit_5"] == 1.0
    assert m["rr"] == 0.5

    # Rejet F8 = liste vide -> tout à 0
    m_f8 = evaluation.calculer_metriques_question([], attendus, k=5)
    assert m_f8 == {"precision_1": 0.0, "precision_5": 0.0, "recall_5": 0.0, "hit_5": 0.0, "rr": 0.0}


def test_validation_jeux_test_et_separation_calibration():
    q_test = evaluation.charger_questions_evaluation(Path("data/eval/questions_test_rag.jsonl"))
    q_cal = evaluation.charger_questions_evaluation(Path("data/eval/questions_calibration_rag.jsonl"))
    assert len(q_test) == 40
    set_test = {q["question"].strip().lower() for q in q_test}
    set_cal = {q["question"].strip().lower() for q in q_cal}
    assert set_test.isdisjoint(set_cal)


def test_fidelite_sans_annotations_inventees(tmp_path):
    grille = tmp_path / "grille.csv"
    grille.write_text(
        "id_question,question,reponse,references,evaluation_membre_1,evaluation_membre_2,"
        "citation_correcte_membre_1,citation_correcte_membre_2,commentaire_membre_1,"
        "commentaire_membre_2,decision_finale\n"
        "PE01,Q1,R1,Ref1,non_evalue,non_evalue,non_evalue,non_evalue,,,non_evalue\n",
        encoding="utf-8",
    )
    res = fidelite.calculer_resultats_fidelite(grille)
    assert res["statut"] == "évaluation en attente"
    assert res["nb_evaluees"] == 0
    assert res["taux_fidelite"] is None
