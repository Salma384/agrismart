"""Configuration centralisée du module RAG et génération PDF d'AgriSmart.

Ce module ne télécharge aucun modèle, n'ouvre aucune connexion réseau et ne crée
aucun répertoire lors de son importation.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Racine du projet calculée indépendamment du répertoire courant.
RACINE_PROJET: Path = Path(__file__).resolve().parents[2]

DOSSIER_DATA: Path = RACINE_PROJET / "data"
CORPUS_BRUT_DIR: Path = DOSSIER_DATA / "raw" / "rag"
DONNEES_TRAITEES_DIR: Path = DOSSIER_DATA / "processed" / "rag"
INDEX_VECTORIEL_DIR: Path = DONNEES_TRAITEES_DIR / "index_vectoriel"
CHUNKS_DIR: Path = DONNEES_TRAITEES_DIR / "chunks"
CHUNKS_JSONL: Path = CHUNKS_DIR / "chunks.jsonl"
RAPPORT_DECOUPAGE_JSON: Path = CHUNKS_DIR / "rapport_decoupage.json"
EMBEDDINGS_DIR: Path = DONNEES_TRAITEES_DIR / "embeddings"
VECTEURS_NPY: Path = EMBEDDINGS_DIR / "vecteurs.npy"
EMBEDDINGS_CORRESPONDANCE_JSONL: Path = EMBEDDINGS_DIR / "correspondance.jsonl"
RAPPORT_EMBEDDINGS_JSON: Path = EMBEDDINGS_DIR / "rapport_embeddings.json"
INDEX_FAISS_PATH: Path = INDEX_VECTORIEL_DIR / "agrismart.faiss"
INDEX_CORRESPONDANCE_JSONL: Path = INDEX_VECTORIEL_DIR / "correspondance.jsonl"
INDEX_MANIFESTE_JSON: Path = INDEX_VECTORIEL_DIR / "manifeste.json"
RAPPORT_INDEXATION_JSON: Path = INDEX_VECTORIEL_DIR / "rapport_indexation.json"
TESTS_RECHERCHE_JSON: Path = INDEX_VECTORIEL_DIR / "tests_recherche_technique.json"
INVENTAIRE_CSV: Path = DOSSIER_DATA / "rag" / "inventaire.csv"
EVAL_DIR: Path = DOSSIER_DATA / "eval"
FICHES_PDF_DIR: Path = DONNEES_TRAITEES_DIR / "fiches_pdf"

TOP_K: int = 5
TAILLE_MORCEAU_CARACTERES: int = 800
TAILLE_MIN_MORCEAU_CARACTERES: int = 80
CHEVAUCHEMENT_CARACTERES: int = 150
BATCH_SIZE_EMBEDDINGS_DEFAUT: int = 32
MODELE_EMBEDDINGS_DEFAUT: str = "intfloat/multilingual-e5-small"


@dataclass(frozen=True)
class ConfigurationRAG:
    """Paramètres centralisés du pipeline RAG et de l'export PDF."""

    racine_projet: Path = RACINE_PROJET
    corpus_brut_dir: Path = CORPUS_BRUT_DIR
    donnees_traitees_dir: Path = DONNEES_TRAITEES_DIR
    index_vectoriel_dir: Path = INDEX_VECTORIEL_DIR
    inventaire_csv: Path = INVENTAIRE_CSV
    eval_dir: Path = EVAL_DIR
    fiches_pdf_dir: Path = FICHES_PDF_DIR
    top_k: int = TOP_K
    taille_morceau_caracteres: int = TAILLE_MORCEAU_CARACTERES
    chevauchement_caracteres: int = CHEVAUCHEMENT_CARACTERES
    modele_embeddings: str = MODELE_EMBEDDINGS_DEFAUT

    def __post_init__(self) -> None:
        if self.top_k < 1:
            raise ValueError("top_k doit être supérieur ou égal à 1.")
        if self.taille_morceau_caracteres < 1:
            raise ValueError("taille_morceau_caracteres doit être positif.")
        if self.chevauchement_caracteres < 0:
            raise ValueError("chevauchement_caracteres doit être positif ou nul.")
        if self.chevauchement_caracteres >= self.taille_morceau_caracteres:
            raise ValueError(
                "chevauchement_caracteres doit être strictement inférieur à taille_morceau_caracteres."
            )
        if not self.modele_embeddings.strip():
            raise ValueError("modele_embeddings ne peut pas être vide.")

    @classmethod
    def depuis_env(cls) -> ConfigurationRAG:
        """Construit une configuration en tenant compte des variables d'environnement."""
        modele = os.getenv("AGRISMART_EMBEDDING_MODEL", MODELE_EMBEDDINGS_DEFAUT)
        top_k_env = os.getenv("AGRISMART_RAG_TOP_K")
        top_k = int(top_k_env) if top_k_env is not None else TOP_K
        return cls(top_k=top_k, modele_embeddings=modele)


CONFIG_DEFAUT = ConfigurationRAG()
