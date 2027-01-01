"""Tests unitaires de src/rag/configuration.py (sans modèle IA ni accès réseau)."""

import subprocess
import sys
from pathlib import Path

import pytest

from src.rag import configuration
from src.rag.configuration import (
    CHEVAUCHEMENT_CARACTERES,
    CONFIG_DEFAUT,
    CORPUS_BRUT_DIR,
    DONNEES_TRAITEES_DIR,
    EVAL_DIR,
    INDEX_VECTORIEL_DIR,
    INVENTAIRE_CSV,
    RACINE_PROJET,
    TAILLE_MORCEAU_CARACTERES,
    TOP_K,
    ConfigurationRAG,
)


def test_top_k_par_defaut():
    assert TOP_K == 5
    assert CONFIG_DEFAUT.top_k == 5


def test_chemins_relatifs_a_la_racine():
    assert isinstance(RACINE_PROJET, Path)
    assert RACINE_PROJET.is_absolute()
    assert CORPUS_BRUT_DIR == RACINE_PROJET / "data" / "raw" / "rag"
    assert DONNEES_TRAITEES_DIR == RACINE_PROJET / "data" / "processed" / "rag"
    assert INDEX_VECTORIEL_DIR == DONNEES_TRAITEES_DIR / "index_vectoriel"
    assert INVENTAIRE_CSV == RACINE_PROJET / "data" / "rag" / "inventaire.csv"
    assert EVAL_DIR == RACINE_PROJET / "data" / "eval"


def test_independance_repertoire_courant(tmp_path):
    """La racine du projet reste identique quel que soit le répertoire courant."""
    code = (
        f"import sys; sys.path.insert(0, {repr(str(RACINE_PROJET))}); "
        "from src.rag.configuration import RACINE_PROJET; "
        "print(str(RACINE_PROJET))"
    )
    resultat = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert Path(resultat.stdout.strip()) == RACINE_PROJET


def test_import_ne_cree_pas_de_dossiers(tmp_path, monkeypatch):
    """Vérifie que l'import de configuration ne crée pas les dossiers raw/processed."""
    assert not (tmp_path / "raw").exists()
    cfg = ConfigurationRAG(
        racine_projet=tmp_path,
        corpus_brut_dir=tmp_path / "raw" / "rag",
        donnees_traitees_dir=tmp_path / "processed" / "rag",
        index_vectoriel_dir=tmp_path / "processed" / "rag" / "index_vectoriel",
        inventaire_csv=tmp_path / "rag" / "inventaire.csv",
        eval_dir=tmp_path / "eval",
        fiches_pdf_dir=tmp_path / "processed" / "rag" / "fiches_pdf",
    )
    assert not cfg.corpus_brut_dir.exists()
    assert not cfg.donnees_traitees_dir.exists()


def test_validation_parametres_configuration():
    assert TAILLE_MORCEAU_CARACTERES > CHEVAUCHEMENT_CARACTERES >= 0

    with pytest.raises(ValueError):
        ConfigurationRAG(top_k=0)

    with pytest.raises(ValueError):
        ConfigurationRAG(taille_morceau_caracteres=100, chevauchement_caracteres=100)

    with pytest.raises(ValueError):
        ConfigurationRAG(modele_embeddings="   ")


def test_configuration_depuis_env(monkeypatch):
    monkeypatch.setenv("AGRISMART_RAG_TOP_K", "8")
    monkeypatch.setenv("AGRISMART_EMBEDDING_MODEL", "modele-test")
    cfg = configuration.ConfigurationRAG.depuis_env()
    assert cfg.top_k == 8
    assert cfg.modele_embeddings == "modele-test"
