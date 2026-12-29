"""Dictionnaire contrôlé de synonymes agricoles (FR/EN/noms scientifiques)."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from src.rag.configuration import DOSSIER_DATA

SYNONYMES_JSON: Path = DOSSIER_DATA / "rag" / "synonymes_maladies.json"


def normaliser_texte_recherche(texte: str) -> str:
    """Minuscules et suppression des accents pour la correspondance lexicale."""
    nfd = unicodedata.normalize("NFD", texte.lower())
    sans_accents = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", sans_accents).strip()


def charger_dictionnaire_synonymes(chemin: Path = SYNONYMES_JSON) -> dict[str, Any]:
    if not chemin.exists():
        raise FileNotFoundError(f"Dictionnaire de synonymes introuvable : {chemin}")
    return json.loads(chemin.read_text(encoding="utf-8"))


def etendre_requete_synonymes(
    question: str,
    dictionnaire: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Ajoute des synonymes vérifiés sans altérer la question originale ni ses négations."""
    if dictionnaire is None:
        dictionnaire = charger_dictionnaire_synonymes()

    q_norm = normaliser_texte_recherche(question)
    classes = dictionnaire.get("classes", {})

    classes_detectees: list[str] = []
    termes_expansion: list[str] = []
    deja_presents = set(re.findall(r"[a-z0-9]+", q_norm))

    for nom_classe, spec in classes.items():
        declencheurs = spec.get("declencheurs", [])
        # Correspondance sur frontières de mots pour éviter les faux positifs partiels
        match = any(
            re.search(rf"(?<![a-z0-9]){re.escape(normaliser_texte_recherche(d))}(?![a-z0-9])", q_norm)
            for d in declencheurs
        )
        if not match:
            continue

        classes_detectees.append(nom_classe)
        for terme in spec.get("expansion", []):
            t_norm = normaliser_texte_recherche(terme)
            mots_t = set(re.findall(r"[a-z0-9]+", t_norm))
            if not mots_t.issubset(deja_presents) and terme not in termes_expansion:
                termes_expansion.append(terme)

    for declencheur, ajouts in dictionnaire.get("concepts_generaux", {}).items():
        d_norm = normaliser_texte_recherche(declencheur)
        if re.search(rf"(?<![a-z0-9]){re.escape(d_norm)}(?![a-z0-9])", q_norm):
            for terme in ajouts:
                t_norm = normaliser_texte_recherche(terme)
                mots_t = set(re.findall(r"[a-z0-9]+", t_norm))
                if not mots_t.issubset(deja_presents) and terme not in termes_expansion:
                    termes_expansion.append(terme)

    if termes_expansion:
        question_etendue = f"{question.strip()} ({', '.join(termes_expansion)})"
    else:
        question_etendue = question.strip()

    return {
        "question_originale": question.strip(),
        "classes_detectees": classes_detectees,
        "termes_expansion": termes_expansion,
        "question_etendue": question_etendue,
    }
