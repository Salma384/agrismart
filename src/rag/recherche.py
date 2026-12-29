"""Moteur de recherche hybride (E5 + FAISS + BM25 + RRF) et fonction publique F6/F7/F8."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.rag.citations import construire_citation_depuis_passage
from src.rag.configuration import (
    INDEX_CORRESPONDANCE_JSONL,
    INDEX_FAISS_PATH,
    INDEX_MANIFESTE_JSON,
    MODELE_EMBEDDINGS_DEFAUT,
    TOP_K,
)
from src.rag.embeddings import charger_modele_embeddings, encoder_requete
from src.rag.indexation import charger_index_et_correspondance, rechercher_vecteur
from src.rag.pertinence import ParametresPertinence, evaluer_pertinence
from src.rag.recherche_lexicale import IndexBM25, obtenir_index_bm25, tokeniser_bm25
from src.rag.reranking import reranker_candidats
from src.rag.synonymes import etendre_requete_synonymes


@dataclass(frozen=True)
class ConfigurationRecherche:
    """Paramètres configurables de la recherche hybride."""

    top_k: int = TOP_K
    n_candidats: int = 50
    rrf_k: int = 60
    seuil_jaccard_redondance: float = 0.65
    max_passages_par_document: int = 3
    activer_reranking: bool = True
    params_pertinence: ParametresPertinence = ParametresPertinence()


_RESSOURCES_INDEX: dict[str, tuple[Any, list[dict[str, Any]], dict[str, Any]]] = {}


def _obtenir_index_faiss_en_memoire(
    index_path: Path = INDEX_FAISS_PATH,
    correspondance_path: Path = INDEX_CORRESPONDANCE_JSONL,
    manifeste_path: Path = INDEX_MANIFESTE_JSON,
) -> tuple[Any, list[dict[str, Any]], dict[str, Any]]:
    cle = str(index_path.resolve())
    if cle in _RESSOURCES_INDEX:
        return _RESSOURCES_INDEX[cle]
    ressources = charger_index_et_correspondance(
        index_path=index_path,
        correspondance_path=correspondance_path,
        manifeste_path=manifeste_path,
    )
    _RESSOURCES_INDEX[cle] = ressources
    return ressources


def _similarite_jaccard(tokens_a: set[str], tokens_b: set[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def _reduire_redondance_et_diversifier(
    candidats: list[dict[str, Any]],
    top_k: int,
    seuil_jaccard: float,
    max_par_doc: int,
) -> list[dict[str, Any]]:
    """Sélectionne top_k passages en limitant la redondance de chevauchement et la concentration."""
    selection: list[dict[str, Any]] = []
    tokens_selection: list[set[str]] = []
    compteur_docs: dict[str, int] = {}
    pages_vues: set[tuple[str, Any]] = set()
    reserves: list[dict[str, Any]] = []

    for cand in candidats:
        toks = set(tokeniser_bm25(cand.get("texte", "")))
        est_redondant = any(
            _similarite_jaccard(toks, prev_toks) >= seuil_jaccard
            for prev_toks in tokens_selection
        )
        if est_redondant:
            continue

        id_doc = cand["id_document"]
        cle_page = (id_doc, cand.get("page"))
        if compteur_docs.get(id_doc, 0) >= max_par_doc or cle_page in pages_vues:
            reserves.append(cand)
            continue

        selection.append(cand)
        tokens_selection.append(toks)
        compteur_docs[id_doc] = compteur_docs.get(id_doc, 0) + 1
        pages_vues.add(cle_page)
        if len(selection) >= top_k:
            return selection

    # Compléter avec les réserves non redondantes si besoin pour atteindre top_k
    for cand in reserves:
        if len(selection) >= top_k:
            break
        toks = set(tokeniser_bm25(cand.get("texte", "")))
        if any(_similarite_jaccard(toks, prev) >= seuil_jaccard for prev in tokens_selection):
            continue
        selection.append(cand)
        tokens_selection.append(toks)

    return selection


def fusionner_rrf(
    res_semantique: list[dict[str, Any]],
    res_lexical: list[dict[str, Any]],
    rrf_k: int = 60,
) -> list[dict[str, Any]]:
    """Fusionne les classements sémantique et BM25 par Reciprocal Rank Fusion."""
    fusion: dict[str, dict[str, Any]] = {}

    for rang, item in enumerate(res_semantique, start=1):
        cid = item["id_chunk"]
        entree = fusion.setdefault(
            cid,
            {
                **item,
                "score_cosinus": float(item.get("score", 0.0)),
                "score_bm25": 0.0,
                "rang_semantique": rang,
                "rang_bm25": None,
                "score_rrf": 0.0,
            },
        )
        entree["score_cosinus"] = max(entree["score_cosinus"], float(item.get("score", 0.0)))
        entree["rang_semantique"] = min(entree["rang_semantique"] or rang, rang)
        entree["score_rrf"] += 1.0 / (rrf_k + rang)

    for rang, item in enumerate(res_lexical, start=1):
        cid = item["id_chunk"]
        entree = fusion.setdefault(
            cid,
            {
                **item,
                "score_cosinus": 0.0,
                "score_bm25": float(item.get("score_bm25", 0.0)),
                "rang_semantique": None,
                "rang_bm25": rang,
                "score_rrf": 0.0,
            },
        )
        entree["score_bm25"] = max(entree["score_bm25"], float(item.get("score_bm25", 0.0)))
        entree["rang_bm25"] = rang if entree["rang_bm25"] is None else min(entree["rang_bm25"], rang)
        entree["score_rrf"] += 1.0 / (rrf_k + rang)

    classes = sorted(
        fusion.values(),
        key=lambda x: (-x["score_rrf"], -x["score_cosinus"], -x["score_bm25"]),
    )
    return classes


def rechercher_passages(
    question: str,
    mode: str = "hybride",
    config: ConfigurationRecherche = ConfigurationRecherche(),
    modele: Any | None = None,
    index_faiss: Any | None = None,
    correspondance: list[dict[str, Any]] | None = None,
    index_bm25: IndexBM25 | None = None,
    avec_synonymes: bool = True,
) -> dict[str, Any]:
    """Exécute la recherche selon le mode ('semantique', 'lexical', 'hybride')."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("La question ne peut pas être vide.")
    if mode not in {"semantique", "lexical", "hybride"}:
        raise ValueError(f"Mode de recherche inconnu : {mode!r}")

    t0 = time.perf_counter()
    expansion = (
        etendre_requete_synonymes(question)
        if avec_synonymes
        else {
            "question_originale": question.strip(),
            "classes_detectees": [],
            "termes_expansion": [],
            "question_etendue": question.strip(),
        }
    )

    if index_faiss is None or correspondance is None:
        index_faiss, correspondance, _ = _obtenir_index_faiss_en_memoire()

    res_sem: list[dict[str, Any]] = []
    res_lex: list[dict[str, Any]] = []

    if mode in {"semantique", "hybride"}:
        m = modele if modele is not None else charger_modele_embeddings(MODELE_EMBEDDINGS_DEFAUT, hors_ligne=True)
        requete_sem = expansion["question_etendue"] if avec_synonymes else question.strip()
        vec = encoder_requete(requete_sem, modele=m)
        res_sem = rechercher_vecteur(vec, index_faiss, correspondance, top_k=config.n_candidats)
        for idx_s, item in enumerate(res_sem, start=1):
            item.setdefault("score_cosinus", float(item.get("score", 0.0)))
            item.setdefault("score_bm25", 0.0)
            item.setdefault("score_rrf", 0.0)
            item.setdefault("rang_semantique", idx_s)
            item.setdefault("rang_bm25", None)

    if mode in {"lexical", "hybride"}:
        bm25 = index_bm25 if index_bm25 is not None else obtenir_index_bm25()
        requete_lex = expansion["question_etendue"] if avec_synonymes else question.strip()
        res_lex = bm25.rechercher(requete_lex, top_k=config.n_candidats)
        for item in res_lex:
            item.setdefault("score_cosinus", 0.0)
            item.setdefault("score_rrf", 0.0)
            item.setdefault("rang_semantique", None)

    if mode == "semantique":
        candidats = res_sem
    elif mode == "lexical":
        candidats = res_lex
    else:
        candidats = fusionner_rrf(res_sem, res_lex, rrf_k=config.rrf_k)

    # Enrichir avec l'URL depuis la correspondance si absente
    url_par_chunk = {c["id_chunk"]: c.get("url", "") for c in correspondance}
    for cand in candidats:
        cand.setdefault("url", url_par_chunk.get(cand["id_chunk"], ""))

    if mode == "hybride" and config.activer_reranking:
        candidats = reranker_candidats(
            question_etendue=expansion["question_etendue"],
            candidats=candidats,
            classes_detectees=expansion["classes_detectees"],
        )

    finaux = _reduire_redondance_et_diversifier(
        candidats,
        top_k=config.top_k,
        seuil_jaccard=config.seuil_jaccard_redondance,
        max_par_doc=config.max_passages_par_document,
    )

    decision = evaluer_pertinence(
        question=question,
        passages=finaux,
        classes_detectees=expansion["classes_detectees"],
        question_etendue=expansion["question_etendue"],
        params=config.params_pertinence,
    )

    duree = round(time.perf_counter() - t0, 4)
    return {
        "question": question.strip(),
        "mode": mode,
        "expansion": expansion,
        "trouve": decision["trouve"],
        "categorie_f8": decision["categorie"],
        "message_f8": decision["message"],
        "raison_f8": decision["raison"],
        "duree_secondes": duree,
        "passages": finaux if decision["trouve"] else [],
        "candidats_bruts_top5": finaux,
    }


def recherche_rag(
    question: str,
    config: ConfigurationRecherche = ConfigurationRecherche(),
) -> dict[str, Any]:
    """Fonction publique F6/F7/F8 conforme au contrat de src/agent/tools.py.

    Lève une exception en cas d'entrée invalide ou de panne technique (index absent/corrompu),
    et retourne {"trouve": False, "passages": []} en cas d'absence d'information (F8).
    """
    res = rechercher_passages(question=question, mode="hybride", config=config)
    if not res["trouve"]:
        return {
            "trouve": False,
            "passages": [],
            "categorie": res["categorie_f8"],
            "message": res["message_f8"],
        }

    passages_contrat: list[dict[str, Any]] = []
    for p in res["passages"]:
        cit = construire_citation_depuis_passage(p)
        passages_contrat.append(
            {
                "texte": p["texte"],
                "document": cit.titre,
                "date": cit.date,
                "page": cit.page if cit.page is not None else cit.section,
                "id_document": p["id_document"],
                "id_chunk": p["id_chunk"],
                "organisme": p["organisme"],
                "url": p.get("url", ""),
                "scores": {
                    "cosinus": round(float(p.get("score_cosinus", 0.0)), 4),
                    "bm25": round(float(p.get("score_bm25", 0.0)), 4),
                    "rrf": round(float(p.get("score_rrf", 0.0)), 6),
                },
            }
        )

    return {
        "trouve": True,
        "passages": passages_contrat,
    }
