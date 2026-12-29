"""Indexation vectorielle locale avec FAISS IndexFlatIP (Étape 10).

Utilisation :
    python -m src.rag.indexation
    python -m src.rag.indexation --verifier
    python -m src.rag.indexation --reconstruire

N'utilise jamais pickle pour les métadonnées. Ne déclenche aucun calcul à l'import.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from src.rag.configuration import (
    CHUNKS_JSONL,
    EMBEDDINGS_CORRESPONDANCE_JSONL,
    INDEX_CORRESPONDANCE_JSONL,
    INDEX_FAISS_PATH,
    INDEX_MANIFESTE_JSON,
    RAPPORT_EMBEDDINGS_JSON,
    RAPPORT_INDEXATION_JSON,
    TOP_K,
    VECTEURS_NPY,
)
from src.rag.embeddings import calculer_sha256_fichier, valider_vecteurs


def _ecrire_json_atomique(chemin: Path, contenu: dict[str, Any]) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_suffix(chemin.suffix + ".tmp")
    tmp.write_text(json.dumps(contenu, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(chemin)


def _copier_fichier_atomique(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".tmp")
    tmp.write_bytes(source.read_bytes())
    tmp.replace(destination)


def _sauver_index_atomique(index: faiss.Index, chemin: Path) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_suffix(chemin.suffix + ".tmp")
    faiss.write_index(index, str(tmp))
    tmp.replace(chemin)


def construire_index_faiss(
    vecteurs_path: Path = VECTEURS_NPY,
    correspondance_src: Path = EMBEDDINGS_CORRESPONDANCE_JSONL,
    rapport_emb_path: Path = RAPPORT_EMBEDDINGS_JSON,
    chunks_jsonl: Path = CHUNKS_JSONL,
    index_path: Path = INDEX_FAISS_PATH,
    correspondance_dst: Path = INDEX_CORRESPONDANCE_JSONL,
    manifeste_path: Path = INDEX_MANIFESTE_JSON,
    rapport_idx_path: Path = RAPPORT_INDEXATION_JSON,
    reconstruire: bool = False,
) -> dict[str, Any]:
    """Construit, sauvegarde, recharge et vérifie l'index FAISS IndexFlatIP."""
    for p in (vecteurs_path, correspondance_src, rapport_emb_path):
        if not p.exists():
            raise FileNotFoundError(f"Fichier requis manquant : {p}")

    rapport_emb = json.loads(rapport_emb_path.read_text(encoding="utf-8"))
    empreinte_vecteurs = calculer_sha256_fichier(vecteurs_path)
    empreinte_chunks = (
        calculer_sha256_fichier(chunks_jsonl)
        if chunks_jsonl.exists()
        else rapport_emb.get("empreinte_chunks_sha256", "")
    )

    if (
        not reconstruire
        and index_path.exists()
        and correspondance_dst.exists()
        and manifeste_path.exists()
        and rapport_idx_path.exists()
    ):
        try:
            bilan = verifier_index_faiss(
                index_path=index_path,
                correspondance_path=correspondance_dst,
                manifeste_path=manifeste_path,
                vecteurs_path=vecteurs_path,
                chunks_jsonl=chunks_jsonl,
            )
            if bilan["valide"]:
                return json.loads(rapport_idx_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    t_debut = time.perf_counter()
    vecteurs = np.load(vecteurs_path)
    dimension_attendue = int(rapport_emb["dimension"])
    stats_val = valider_vecteurs(vecteurs, dimension_attendue)

    lignes_corr = [
        json.loads(l)
        for l in correspondance_src.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    if len(lignes_corr) != stats_val["nombre_vecteurs"]:
        raise ValueError(
            f"Désalignement vecteurs ({stats_val['nombre_vecteurs']}) vs correspondance ({len(lignes_corr)})."
        )

    index = faiss.IndexFlatIP(dimension_attendue)
    if stats_val["nombre_vecteurs"] > 0:
        index.add(vecteurs)

    if index.ntotal != stats_val["nombre_vecteurs"]:
        raise ValueError(
            f"Incohérence index.ntotal ({index.ntotal}) != vecteurs ({stats_val['nombre_vecteurs']})."
        )

    _sauver_index_atomique(index, index_path)
    _copier_fichier_atomique(correspondance_src, correspondance_dst)

    # Rechargement pour contrôle de cohérence post-écriture
    index_recharge = faiss.read_index(str(index_path))
    if index_recharge.ntotal != index.ntotal or index_recharge.d != dimension_attendue:
        raise ValueError("Échec du contrôle de cohérence après rechargement de l'index FAISS.")

    duree = round(time.perf_counter() - t_debut, 3)

    manifeste = {
        "modele": rapport_emb.get("modele"),
        "revision": rapport_emb.get("revision", "non_disponible"),
        "dimension": dimension_attendue,
        "metrique": "IndexFlatIP (produit scalaire / similarite cosinus)",
        "normalisation": "L2",
        "nombre_vecteurs": int(index_recharge.ntotal),
        "nombre_chunks_sources": rapport_emb.get("nombre_chunks_sources", len(lignes_corr)),
        "empreinte_chunks_sha256": empreinte_chunks,
        "empreinte_vecteurs_sha256": empreinte_vecteurs,
        "empreinte_index_sha256": calculer_sha256_fichier(index_path),
        "empreinte_correspondance_sha256": calculer_sha256_fichier(correspondance_dst),
        "parametres": {
            "type_index": "IndexFlatIP",
            "batch_size_embeddings": rapport_emb.get("batch_size"),
        },
    }
    _ecrire_json_atomique(manifeste_path, manifeste)

    rapport = {
        "type_index": "IndexFlatIP",
        "dimension": dimension_attendue,
        "nombre_vecteurs": int(index_recharge.ntotal),
        "duree_construction_secondes": duree,
        "taille_index_octets": index_path.stat().st_size,
        "taille_correspondance_octets": correspondance_dst.stat().st_size,
        "controles_integrite": {
            "ntotal_egal_vecteurs": index_recharge.ntotal == stats_val["nombre_vecteurs"],
            "vecteurs_egal_correspondance": stats_val["nombre_vecteurs"] == len(lignes_corr),
            "dimension_egale_modele": index_recharge.d == dimension_attendue,
            "rechargement_valide": True,
        },
    }
    _ecrire_json_atomique(rapport_idx_path, rapport)
    return rapport


def verifier_index_faiss(
    index_path: Path = INDEX_FAISS_PATH,
    correspondance_path: Path = INDEX_CORRESPONDANCE_JSONL,
    manifeste_path: Path = INDEX_MANIFESTE_JSON,
    vecteurs_path: Path | None = VECTEURS_NPY,
    chunks_jsonl: Path | None = CHUNKS_JSONL,
) -> dict[str, Any]:
    """Vérifie l'intégrité et l'actualité de l'index FAISS et de son manifeste."""
    for p in (index_path, correspondance_path, manifeste_path):
        if not p.exists():
            raise FileNotFoundError(f"Fichier d'index manquant : {p}")

    manifeste = json.loads(manifeste_path.read_text(encoding="utf-8"))
    if manifeste.get("empreinte_index_sha256") != calculer_sha256_fichier(index_path):
        raise ValueError("Empreinte SHA-256 de l'index FAISS incohérente.")
    if manifeste.get("empreinte_correspondance_sha256") != calculer_sha256_fichier(correspondance_path):
        raise ValueError("Empreinte SHA-256 de correspondance.jsonl incohérente.")

    if vecteurs_path is not None and vecteurs_path.exists():
        if manifeste.get("empreinte_vecteurs_sha256") != calculer_sha256_fichier(vecteurs_path):
            raise ValueError("Index obsolète : vecteurs.npy a été modifié.")
    if chunks_jsonl is not None and chunks_jsonl.exists():
        if manifeste.get("empreinte_chunks_sha256") != calculer_sha256_fichier(chunks_jsonl):
            raise ValueError("Index obsolète : chunks.jsonl a été modifié.")

    index = faiss.read_index(str(index_path))
    lignes_corr = [
        json.loads(l)
        for l in correspondance_path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    dim_attendue = int(manifeste["dimension"])
    nb_attendu = int(manifeste["nombre_vecteurs"])
    if index.d != dim_attendue:
        raise ValueError(f"Dimension index ({index.d}) != manifeste ({dim_attendue}).")
    if index.ntotal != nb_attendu or len(lignes_corr) != nb_attendu:
        raise ValueError(
            f"Désalignement : index={index.ntotal}, correspondance={len(lignes_corr)}, manifeste={nb_attendu}."
        )

    return {
        "valide": True,
        "dimension": index.d,
        "nombre_vecteurs": index.ntotal,
    }


def charger_index_et_correspondance(
    index_path: Path = INDEX_FAISS_PATH,
    correspondance_path: Path = INDEX_CORRESPONDANCE_JSONL,
    manifeste_path: Path = INDEX_MANIFESTE_JSON,
) -> tuple[faiss.Index, list[dict[str, Any]], dict[str, Any]]:
    """Charge l'index FAISS et la correspondance après vérification d'intégrité."""
    verifier_index_faiss(
        index_path=index_path,
        correspondance_path=correspondance_path,
        manifeste_path=manifeste_path,
        vecteurs_path=None,
        chunks_jsonl=None,
    )
    index = faiss.read_index(str(index_path))
    correspondance = [
        json.loads(l)
        for l in correspondance_path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    manifeste = json.loads(manifeste_path.read_text(encoding="utf-8"))
    return index, correspondance, manifeste


def rechercher_vecteur(
    vecteur_requete: np.ndarray,
    index: faiss.Index,
    correspondance: list[dict[str, Any]],
    top_k: int = TOP_K,
) -> list[dict[str, Any]]:
    """Recherche les top_k plus proches passages par similarité cosinus (IndexFlatIP)."""
    if index.ntotal == 0 or top_k <= 0:
        return []

    vec = np.asarray(vecteur_requete, dtype=np.float32)
    if vec.ndim == 1:
        vec = vec.reshape(1, -1)
    if vec.shape[1] != index.d:
        raise ValueError(f"Dimension requête ({vec.shape[1]}) != index ({index.d}).")

    k = min(top_k, index.ntotal)
    scores, indices = index.search(vec, k)

    resultats: list[dict[str, Any]] = []
    for rang, (idx, score) in enumerate(zip(indices[0], scores[0]), start=1):
        if idx < 0 or idx >= len(correspondance):
            continue
        meta = correspondance[idx]
        resultats.append(
            {
                "rang": rang,
                "score": float(score),
                "position_faiss": int(idx),
                "id_chunk": meta["id_chunk"],
                "id_document": meta["id_document"],
                "titre": meta["titre"],
                "organisme": meta["organisme"],
                "date_publication": meta["date_publication"],
                "page": meta["page"],
                "langue": meta.get("langue", ""),
                "texte": meta.get("texte", ""),
            }
        )
    return resultats


def main(argv: list[str] | None = None) -> int:
    parseur = argparse.ArgumentParser(description="Indexation FAISS IndexFlatIP (AgriSmart RAG).")
    parseur.add_argument("--verifier", action="store_true", help="Vérifie l'index FAISS existant.")
    parseur.add_argument("--reconstruire", action="store_true", help="Force la reconstruction.")
    args = parseur.parse_args(argv)

    if args.verifier:
        bilan = verifier_index_faiss()
        print(
            f"[verification_index] Valide={bilan['valide']} | "
            f"Vecteurs={bilan['nombre_vecteurs']} | Dim={bilan['dimension']}"
        )
        return 0

    rapport = construire_index_faiss(reconstruire=args.reconstruire)
    print(
        f"[indexation] Type={rapport['type_index']} | Dim={rapport['dimension']} | "
        f"Vecteurs={rapport['nombre_vecteurs']} | "
        f"Taille index={rapport['taille_index_octets']} o | "
        f"Durée={rapport['duree_construction_secondes']}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
