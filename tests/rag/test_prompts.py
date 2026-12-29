"""Tests unitaires de src/rag/prompts.py."""

import pytest

from src.rag.prompts import (
    STRATEGIE_FEW_SHOT,
    STRATEGIE_STRUCTUREE,
    STRATEGIE_ZERO_SHOT,
    construire_messages_prompt,
)


def test_trois_strategies_prompts_conservent_references():
    passages = [
        {
            "id_document": "DOC010",
            "id_chunk": "DOC010_P0001_C0001",
            "titre": "Mildiou de la tomate",
            "date_publication": "2003-06-13",
            "page": 1,
            "texte": "Feutrage blanc sous les feuilles.",
        }
    ]
    for strat in (STRATEGIE_ZERO_SHOT, STRATEGIE_FEW_SHOT, STRATEGIE_STRUCTUREE):
        msgs = construire_messages_prompt("Quels symptômes ?", passages, strat)
        assert len(msgs) == 2
        assert msgs[0]["role"] == "system"
        assert "DOC010" in msgs[1]["content"]
        assert "Mildiou de la tomate, 2003-06-13, page 1" in msgs[1]["content"]

    with pytest.raises(ValueError):
        construire_messages_prompt("Question ?", passages, "inconnue")
