"""Reranking léger et explicable des candidats hybrides (Membre B)."""

from __future__ import annotations

from typing import Any

from src.rag.recherche_lexicale import tokeniser_bm25
from src.rag.synonymes import normaliser_texte_recherche


def reranker_candidats(
    question_etendue: str,
    candidats: list[dict[str, Any]],
    classes_detectees: list[str] | None = None,
    poids_rrf: float = 0.45,
    poids_cosinus: float = 0.25,
    poids_bm25: float = 0.15,
    poids_concept: float = 0.15,
) -> list[dict[str, Any]]:
    """Recalcule un score de classement léger combinant RRF, cosinus, BM25 et correspondance."""
    if not candidats:
        return []

    max_rrf = max(float(c.get("score_rrf", 0.0)) for c in candidats) or 1.0
    max_bm25 = max(float(c.get("score_bm25", 0.0)) for c in candidats) or 1.0
    tokens_q = set(tokeniser_bm25(question_etendue))
    classes_norm = [normaliser_texte_recherche(cl).replace("_", " ") for cl in (classes_detectees or [])]

    rerankes: list[dict[str, Any]] = []
    for cand in candidats:
        rrf_norm = float(cand.get("score_rrf", 0.0)) / max_rrf
        cos_val = max(0.0, float(cand.get("score_cosinus", 0.0)))
        bm25_norm = float(cand.get("score_bm25", 0.0)) / max_bm25

        texte_norm = normaliser_texte_recherche(f"{cand.get('titre', '')} {cand.get('texte', '')}")
        tokens_doc = set(tokeniser_bm25(texte_norm))
        recouvrement = (len(tokens_q & tokens_doc) / len(tokens_q)) if tokens_q else 0.0

        bonus_classe = 0.0
        if classes_norm and any(cl in texte_norm for cl in classes_norm):
            bonus_classe = 0.15

        score_rerank = (
            poids_rrf * rrf_norm
            + poids_cosinus * cos_val
            + poids_bm25 * bm25_norm
            + poids_concept * recouvrement
            + bonus_classe
        )

        copie = dict(cand)
        copie["score_rerank"] = round(score_rerank, 6)
        rerankes.append(copie)

    rerankes.sort(
        key=lambda x: (-x["score_rerank"], -float(x.get("score_rrf", 0.0)), -float(x.get("score_cosinus", 0.0)))
    )
    return rerankes
