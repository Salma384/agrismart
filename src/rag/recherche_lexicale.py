"""Recherche lexicale BM25 déterministe sur les chunks indexés (Membre B)."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from src.rag.configuration import INDEX_CORRESPONDANCE_JSONL, TOP_K
from src.rag.embeddings import calculer_sha256_fichier

_MOT_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")

_MOTS_VIDES = frozenset({
    "le", "la", "les", "un", "une", "des", "du", "de", "d", "l", "et", "ou", "a",
    "au", "aux", "en", "dans", "sur", "pour", "par", "avec", "sans", "ce", "cet",
    "cette", "ces", "est", "sont", "etre", "que", "qui", "quoi", "quel", "quelle",
    "quels", "quelles", "comment", "pourquoi", "the", "a", "an", "of", "in", "on",
    "for", "to", "and", "or", "is", "are", "what", "how", "why", "with", "from",
})


def tokeniser_bm25(texte: str) -> list[str]:
    """Tokenisation déterministe : minuscules, sans accents, mots vides filtrés, termes scientifiques conservés."""
    if not texte:
        return []
    nfd = unicodedata.normalize("NFD", texte.lower())
    sans_accents = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    tokens = _MOT_RE.findall(sans_accents)
    return [t for t in tokens if len(t) >= 2 and t not in _MOTS_VIDES]


class IndexBM25:
    """Index lexical BM25 en mémoire aligné avec les chunks de FAISS."""

    def __init__(
        self,
        correspondance: list[dict[str, Any]],
        k1: float = 1.5,
        b: float = 0.75,
        empreinte_source: str = "",
    ) -> None:
        self.k1 = k1
        self.b = b
        self.empreinte_source = empreinte_source
        self.correspondance = correspondance
        self.n_docs = len(correspondance)

        self.tf_docs: list[Counter[str]] = []
        self.longueurs: list[int] = []
        df: Counter[str] = Counter()

        for item in correspondance:
            texte_index = f"{item.get('titre', '')} {item.get('texte', '')}"
            tokens = tokeniser_bm25(texte_index)
            tf = Counter(tokens)
            self.tf_docs.append(tf)
            self.longueurs.append(len(tokens))
            for terme in tf:
                df[terme] += 1

        self.longueur_moyenne = (
            sum(self.longueurs) / self.n_docs if self.n_docs > 0 else 0.0
        )
        self.idf: dict[str, float] = {
            terme: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for terme, freq in df.items()
        }

    def rechercher(self, requete: str, top_k: int = TOP_K) -> list[dict[str, Any]]:
        if self.n_docs == 0 or top_k <= 0:
            return []

        tokens_req = tokeniser_bm25(requete)
        if not tokens_req:
            return []

        # Déduplication des termes de requête tout en conservant leur poids
        termes_uniques = list(dict.fromkeys(tokens_req))
        scores: list[tuple[int, float]] = []

        for idx in range(self.n_docs):
            tf_doc = self.tf_docs[idx]
            dl = self.longueurs[idx]
            if dl == 0:
                continue
            score = 0.0
            norm_len = 1.0 - self.b + self.b * (dl / self.longueur_moyenne)
            for terme in termes_uniques:
                if terme not in tf_doc:
                    continue
                tf = tf_doc[terme]
                idf = self.idf.get(terme, 0.0)
                num = tf * (self.k1 + 1.0)
                den = tf + self.k1 * norm_len
                score += idf * (num / den)
            if score > 0.0:
                scores.append((idx, score))

        scores.sort(key=lambda x: (-x[1], x[0]))
        resultats: list[dict[str, Any]] = []
        for rang, (idx, score) in enumerate(scores[:top_k], start=1):
            meta = self.correspondance[idx]
            resultats.append(
                {
                    "rang_bm25": rang,
                    "score_bm25": float(score),
                    "position_faiss": idx,
                    "id_chunk": meta["id_chunk"],
                    "id_document": meta["id_document"],
                    "titre": meta["titre"],
                    "organisme": meta["organisme"],
                    "date_publication": meta["date_publication"],
                    "page": meta["page"],
                    "langue": meta.get("langue", ""),
                    "url": meta.get("url", ""),
                    "texte": meta.get("texte", ""),
                }
            )
        return resultats


_CACHE_BM25: dict[str, IndexBM25] = {}


def obtenir_index_bm25(
    correspondance_path: Path = INDEX_CORRESPONDANCE_JSONL,
    k1: float = 1.5,
    b: float = 0.75,
) -> IndexBM25:
    """Charge ou réutilise l'index BM25 en mémoire en vérifiant l'empreinte du corpus."""
    if not correspondance_path.exists():
        raise FileNotFoundError(f"Correspondance introuvable pour BM25 : {correspondance_path}")

    empreinte = calculer_sha256_fichier(correspondance_path)
    cle = str(correspondance_path.resolve())
    existant = _CACHE_BM25.get(cle)
    if existant is not None and existant.empreinte_source == empreinte and existant.k1 == k1 and existant.b == b:
        return existant

    correspondance = [
        json.loads(l)
        for l in correspondance_path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    index = IndexBM25(correspondance, k1=k1, b=b, empreinte_source=empreinte)
    _CACHE_BM25[cle] = index
    return index
