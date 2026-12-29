"""Calcul local des embeddings multilingues E5 sur CPU (Étape 09).

Utilisation :
    python -m src.rag.embeddings
    python -m src.rag.embeddings --verifier

Ce module n'effectue aucun téléchargement ni calcul lors d'un simple import.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.rag.configuration import (
    BATCH_SIZE_EMBEDDINGS_DEFAUT,
    CHUNKS_JSONL,
    EMBEDDINGS_CORRESPONDANCE_JSONL,
    MODELE_EMBEDDINGS_DEFAUT,
    RAPPORT_EMBEDDINGS_JSON,
    VECTEURS_NPY,
)

# Cache en mémoire pour réutiliser le modèle chargé sans le recharger à chaque requête.
_MODELES_CACHE: dict[tuple[str, bool], Any] = {}


def prefixer_passage(texte: str) -> str:
    """Ajoute le préfixe E5 'passage: ' sans jamais le dupliquer."""
    propre = texte.strip()
    if propre.lower().startswith("passage:"):
        return propre
    return f"passage: {propre}"


def prefixer_requete(question: str) -> str:
    """Ajoute le préfixe E5 'query: ' sans jamais le dupliquer."""
    propre = question.strip()
    if not propre:
        raise ValueError("La question ne peut pas être vide.")
    if propre.lower().startswith("query:"):
        return propre
    return f"query: {propre}"


def calculer_sha256_fichier(chemin: Path) -> str:
    h = hashlib.sha256()
    with chemin.open("rb") as f:
        for bloc in iter(lambda: f.read(65536), b""):
            h.update(bloc)
    return h.hexdigest()


def charger_modele_embeddings(
    nom_modele: str = MODELE_EMBEDDINGS_DEFAUT,
    hors_ligne: bool = False,
) -> Any:
    """Charge paresseusement SentenceTransformer sur CPU en mode évaluation."""
    cle = (nom_modele, hors_ligne)
    if cle in _MODELES_CACHE:
        return _MODELES_CACHE[cle]

    from sentence_transformers import SentenceTransformer

    try:
        modele = SentenceTransformer(
            nom_modele,
            device="cpu",
            local_files_only=hors_ligne,
        )
    except Exception:
        if hors_ligne:
            raise
        modele = SentenceTransformer(nom_modele, device="cpu")

    modele.eval()
    _MODELES_CACHE[cle] = modele
    return modele


def verifier_et_decouper_selon_tokens(
    chunks: list[dict[str, Any]],
    tokenizer: Any,
    max_seq_length: int,
) -> list[dict[str, Any]]:
    """Garantit qu'aucun passage préfixé n'est tronqué silencieusement par le tokenizer."""
    resultats: list[dict[str, Any]] = []
    # Marge pour les tokens spéciaux ([CLS], [SEP]) et le préfixe "passage: "
    tokens_prefixe = len(tokenizer.encode("passage: ", add_special_tokens=True))
    budget_tokens = max(32, max_seq_length - tokens_prefixe - 4)

    for chunk in chunks:
        texte = chunk["texte"].strip()
        ids_tokens = tokenizer.encode(texte, add_special_tokens=False)
        if len(ids_tokens) <= budget_tokens:
            item = dict(chunk)
            item["id_segment"] = chunk["id_chunk"]
            item["segment_index"] = 1
            item["nb_tokens_estimes"] = len(ids_tokens) + tokens_prefixe
            resultats.append(item)
            continue

        # Redécoupage traçable en sous-segments si le chunk dépasse la limite de tokens
        mots = texte.split()
        sous_segment: list[str] = []
        seg_idx = 1
        for mot in mots:
            candidat = " ".join(sous_segment + [mot])
            nb_tok = len(tokenizer.encode(candidat, add_special_tokens=False))
            if nb_tok > budget_tokens and sous_segment:
                seg_txt = " ".join(sous_segment)
                item = dict(chunk)
                item["id_segment"] = f"{chunk['id_chunk']}_S{seg_idx}"
                item["segment_index"] = seg_idx
                item["texte"] = seg_txt
                item["nb_tokens_estimes"] = (
                    len(tokenizer.encode(seg_txt, add_special_tokens=False)) + tokens_prefixe
                )
                resultats.append(item)
                seg_idx += 1
                sous_segment = [mot]
            else:
                sous_segment.append(mot)

        if sous_segment:
            seg_txt = " ".join(sous_segment)
            item = dict(chunk)
            item["id_segment"] = f"{chunk['id_chunk']}_S{seg_idx}"
            item["segment_index"] = seg_idx
            item["texte"] = seg_txt
            item["nb_tokens_estimes"] = (
                len(tokenizer.encode(seg_txt, add_special_tokens=False)) + tokens_prefixe
            )
            resultats.append(item)

    return resultats


def valider_vecteurs(vecteurs: np.ndarray, dimension_attendue: int | None = None) -> dict[str, Any]:
    """Vérifie type float32, dimension, absence de NaN/Inf et normalisation L2."""
    if vecteurs.ndim != 2:
        raise ValueError(f"Les vecteurs doivent être en 2D, reçu {vecteurs.ndim}D.")
    if vecteurs.dtype != np.float32:
        raise ValueError(f"Type attendu float32, reçu {vecteurs.dtype}.")
    if dimension_attendue is not None and vecteurs.shape[1] != dimension_attendue:
        raise ValueError(
            f"Dimension incohérente : attendu {dimension_attendue}, reçu {vecteurs.shape[1]}."
        )
    if np.isnan(vecteurs).any():
        raise ValueError("Des valeurs NaN ont été détectées dans les vecteurs.")
    if np.isinf(vecteurs).any():
        raise ValueError("Des valeurs infinies ont été détectées dans les vecteurs.")

    normes = np.linalg.norm(vecteurs, axis=1)
    ecart_max = float(np.max(np.abs(normes - 1.0))) if len(normes) > 0 else 0.0
    if ecart_max > 1e-3:
        raise ValueError(f"Vecteurs non normalisés L2 (écart max = {ecart_max:.6f}).")

    return {
        "nombre_vecteurs": int(vecteurs.shape[0]),
        "dimension": int(vecteurs.shape[1]),
        "ecart_norme_l2_max": round(ecart_max, 6),
    }


def encoder_requete(
    question: str,
    modele: Any | None = None,
    nom_modele: str = MODELE_EMBEDDINGS_DEFAUT,
    hors_ligne: bool = True,
) -> np.ndarray:
    """Encode une requête utilisateur avec le préfixe 'query: ' et normalisation L2."""
    m = modele if modele is not None else charger_modele_embeddings(nom_modele, hors_ligne=hors_ligne)
    texte_prefixe = prefixer_requete(question)
    vec = m.encode(
        [texte_prefixe],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    vec = np.asarray(vec, dtype=np.float32)
    valider_vecteurs(vec)
    return vec


def _obtenir_revision_modele(modele: Any) -> str:
    """Tente de lire la révision / commit Hugging Face depuis le cache local."""
    try:
        cfg = getattr(modele[0].auto_model.config, "_commit_hash", None)
        if cfg:
            return str(cfg)
    except Exception:
        pass
    return "non_disponible"


def _ecrire_jsonl_atomique(chemin: Path, enregistrements: list[dict[str, Any]]) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_suffix(chemin.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for rec in enregistrements:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(chemin)


def _ecrire_json_atomique(chemin: Path, contenu: dict[str, Any]) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    tmp = chemin.with_suffix(chemin.suffix + ".tmp")
    tmp.write_text(json.dumps(contenu, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(chemin)


def executer_embeddings(
    chunks_jsonl: Path = CHUNKS_JSONL,
    vecteurs_path: Path = VECTEURS_NPY,
    correspondance_path: Path = EMBEDDINGS_CORRESPONDANCE_JSONL,
    rapport_path: Path = RAPPORT_EMBEDDINGS_JSON,
    nom_modele: str = MODELE_EMBEDDINGS_DEFAUT,
    batch_size: int = BATCH_SIZE_EMBEDDINGS_DEFAUT,
    hors_ligne: bool = False,
    modele_injecte: Any | None = None,
) -> dict[str, Any]:
    """Calcule les embeddings L2 float32 pour tous les chunks avec reprise par checkpoint."""
    if not chunks_jsonl.exists():
        raise FileNotFoundError(f"Fichier chunks introuvable : {chunks_jsonl}")

    empreinte_source = calculer_sha256_fichier(chunks_jsonl)
    chunks_bruts = [
        json.loads(ligne)
        for ligne in chunks_jsonl.read_text(encoding="utf-8").splitlines()
        if ligne.strip()
    ]

    t_dl_debut = time.perf_counter()
    modele = (
        modele_injecte
        if modele_injecte is not None
        else charger_modele_embeddings(nom_modele, hors_ligne=hors_ligne)
    )
    duree_chargement_modele = round(time.perf_counter() - t_dl_debut, 3)

    dimension = int(modele.get_sentence_embedding_dimension())
    max_seq_len = int(getattr(modele, "max_seq_length", 512))
    tokenizer = getattr(modele, "tokenizer", None)

    if tokenizer is not None:
        segments = verifier_et_decouper_selon_tokens(chunks_bruts, tokenizer, max_seq_len)
    else:
        segments = [
            {**c, "id_segment": c["id_chunk"], "segment_index": 1}
            for c in chunks_bruts
        ]

    # Vérifier si les résultats existants sont à jour
    if (
        vecteurs_path.exists()
        and correspondance_path.exists()
        and rapport_path.exists()
    ):
        try:
            ancien_rapport = json.loads(rapport_path.read_text(encoding="utf-8"))
            if (
                ancien_rapport.get("empreinte_chunks_sha256") == empreinte_source
                and ancien_rapport.get("modele") == nom_modele
                and ancien_rapport.get("nombre_vecteurs") == len(segments)
            ):
                vecteurs_existants = np.load(vecteurs_path)
                valider_vecteurs(vecteurs_existants, dimension)
                return ancien_rapport
        except Exception:
            pass

    # Réutilisation incrémentale des vecteurs existants pour les segments inchangés
    cache_vecteurs: dict[tuple[str, str], np.ndarray] = {}
    if vecteurs_path.exists() and correspondance_path.exists():
        try:
            vecs_exist = np.load(vecteurs_path)
            corr_exist = [
                json.loads(l)
                for l in correspondance_path.read_text(encoding="utf-8").splitlines()
                if l.strip()
            ]
            if vecs_exist.ndim == 2 and vecs_exist.shape[1] == dimension and len(corr_exist) == len(vecs_exist):
                for idx_e, item_e in enumerate(corr_exist):
                    cache_vecteurs[(item_e.get("id_segment", ""), item_e.get("texte", ""))] = vecs_exist[idx_e]
        except Exception:
            cache_vecteurs = {}

    if cache_vecteurs:
        indices_a_calculer = [
            i for i, seg in enumerate(segments)
            if (seg["id_segment"], seg["texte"]) not in cache_vecteurs
        ]
        if len(indices_a_calculer) < len(segments):
            t_calc_inc = time.perf_counter()
            matrice = np.empty((len(segments), dimension), dtype=np.float32)
            for i, seg in enumerate(segments):
                cle = (seg["id_segment"], seg["texte"])
                if cle in cache_vecteurs:
                    matrice[i] = cache_vecteurs[cle]
            if indices_a_calculer:
                lots_txt = [prefixer_passage(segments[i]["texte"]) for i in indices_a_calculer]
                vecs_nouv = modele.encode(
                    lots_txt,
                    batch_size=batch_size,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
                vecs_nouv_f32 = np.asarray(vecs_nouv, dtype=np.float32)
                for pos_l, idx_seg in enumerate(indices_a_calculer):
                    matrice[idx_seg] = vecs_nouv_f32[pos_l]
            duree_calcul = round(time.perf_counter() - t_calc_inc, 3)
            print(
                f"[embeddings] Réutilisation incrémentale : {len(segments) - len(indices_a_calculer)} "
                f"inchangés, {len(indices_a_calculer)} recalculés en {duree_calcul}s"
            )
            stats_val = valider_vecteurs(matrice, dimension)
            vecteurs_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_npy = vecteurs_path.with_suffix(".tmp.npy")
            with tmp_npy.open("wb") as f:
                np.save(f, matrice)
            tmp_npy.replace(vecteurs_path)
            correspondances = [
                {
                    "position": pos,
                    "id_segment": seg["id_segment"],
                    "id_chunk": seg["id_chunk"],
                    "id_page": seg["id_page"],
                    "id_document": seg["id_document"],
                    "titre": seg["titre"],
                    "organisme": seg["organisme"],
                    "date_publication": seg["date_publication"],
                    "url": seg["url"],
                    "licence": seg["licence"],
                    "page": seg["page"],
                    "langue": seg["langue"],
                    "theme": seg["theme"],
                    "texte": seg["texte"],
                }
                for pos, seg in enumerate(segments)
            ]
            _ecrire_jsonl_atomique(correspondance_path, correspondances)
            rapport = {
                "modele": nom_modele,
                "revision": _obtenir_revision_modele(modele),
                "max_seq_length": max_seq_len,
                "dimension": stats_val["dimension"],
                "type_numerique": "float32",
                "normalisation": "L2",
                "ecart_norme_l2_max": stats_val["ecart_norme_l2_max"],
                "batch_size": batch_size,
                "nombre_chunks_sources": len(chunks_bruts),
                "nombre_segments_encodes": len(segments),
                "nombre_vecteurs": stats_val["nombre_vecteurs"],
                "segments_reutilises": len(segments) - len(indices_a_calculer),
                "segments_recalcules": len(indices_a_calculer),
                "empreinte_chunks_sha256": empreinte_source,
                "empreinte_vecteurs_sha256": calculer_sha256_fichier(vecteurs_path),
                "duree_chargement_modele_secondes": duree_chargement_modele,
                "duree_calcul_secondes": duree_calcul,
                "taille_vecteurs_octets": vecteurs_path.stat().st_size,
                "taille_correspondance_octets": correspondance_path.stat().st_size,
            }
            _ecrire_json_atomique(rapport_path, rapport)
            return rapport

    checkpoint_dir = vecteurs_path.parent / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_npy = checkpoint_dir / "vecteurs_partiels.npy"
    ckpt_meta = checkpoint_dir / "progression.json"

    deja_encodes = 0
    blocs_vecteurs: list[np.ndarray] = []
    if ckpt_npy.exists() and ckpt_meta.exists():
        try:
            meta_ckpt = json.loads(ckpt_meta.read_text(encoding="utf-8"))
            if (
                meta_ckpt.get("empreinte_chunks_sha256") == empreinte_source
                and meta_ckpt.get("modele") == nom_modele
            ):
                vec_partiel = np.load(ckpt_npy)
                if vec_partiel.ndim == 2 and vec_partiel.shape[1] == dimension:
                    deja_encodes = int(vec_partiel.shape[0])
                    blocs_vecteurs.append(vec_partiel)
                    print(f"[embeddings] Reprise depuis le checkpoint ({deja_encodes}/{len(segments)})")
        except Exception:
            deja_encodes = 0
            blocs_vecteurs = []

    textes_prefixes = [prefixer_passage(seg["texte"]) for seg in segments]
    total = len(textes_prefixes)
    nb_batches_total = (total + batch_size - 1) // batch_size

    t_calcul_debut = time.perf_counter()
    for start in range(deja_encodes, total, batch_size):
        end = min(start + batch_size, total)
        lot = textes_prefixes[start:end]
        vecs = modele.encode(
            lot,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        vecs_f32 = np.asarray(vecs, dtype=np.float32)
        blocs_vecteurs.append(vecs_f32)

        batch_courant = (end + batch_size - 1) // batch_size
        ecoule = time.perf_counter() - t_calcul_debut
        traites_session = end - deja_encodes
        if traites_session > 0 and end < total:
            eta = ecoule * (total - end) / traites_session
            if batch_courant % 10 == 0 or end == total:
                print(
                    f"[embeddings] Batch {batch_courant}/{nb_batches_total} "
                    f"({end}/{total}) - ETA ~{eta:.1f}s"
                )

        # Sauvegarde intermédiaire tous les 20 batches
        if batch_courant % 20 == 0 and end < total:
            partiel = np.vstack(blocs_vecteurs).astype(np.float32)
            np.save(ckpt_npy, partiel)
            ckpt_meta.write_text(
                json.dumps({"empreinte_chunks_sha256": empreinte_source, "modele": nom_modele}),
                encoding="utf-8",
            )

    duree_calcul = round(time.perf_counter() - t_calcul_debut, 3)

    vecteurs_finaux = (
        np.vstack(blocs_vecteurs).astype(np.float32)
        if blocs_vecteurs
        else np.empty((0, dimension), dtype=np.float32)
    )
    stats_val = valider_vecteurs(vecteurs_finaux, dimension)

    vecteurs_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npy = vecteurs_path.with_suffix(".tmp.npy")
    with tmp_npy.open("wb") as f:
        np.save(f, vecteurs_finaux)
    tmp_npy.replace(vecteurs_path)

    correspondances = []
    for pos, seg in enumerate(segments):
        correspondances.append(
            {
                "position": pos,
                "id_segment": seg["id_segment"],
                "id_chunk": seg["id_chunk"],
                "id_page": seg["id_page"],
                "id_document": seg["id_document"],
                "titre": seg["titre"],
                "organisme": seg["organisme"],
                "date_publication": seg["date_publication"],
                "url": seg["url"],
                "licence": seg["licence"],
                "page": seg["page"],
                "langue": seg["langue"],
                "theme": seg["theme"],
                "texte": seg["texte"],
            }
        )
    _ecrire_jsonl_atomique(correspondance_path, correspondances)

    # Nettoyage des checkpoints après succès
    ckpt_npy.unlink(missing_ok=True)
    ckpt_meta.unlink(missing_ok=True)

    rapport = {
        "modele": nom_modele,
        "revision": _obtenir_revision_modele(modele),
        "max_seq_length": max_seq_len,
        "dimension": stats_val["dimension"],
        "type_numerique": "float32",
        "normalisation": "L2",
        "ecart_norme_l2_max": stats_val["ecart_norme_l2_max"],
        "batch_size": batch_size,
        "nombre_chunks_sources": len(chunks_bruts),
        "nombre_segments_encodes": len(segments),
        "nombre_vecteurs": stats_val["nombre_vecteurs"],
        "empreinte_chunks_sha256": empreinte_source,
        "empreinte_vecteurs_sha256": calculer_sha256_fichier(vecteurs_path),
        "duree_chargement_modele_secondes": duree_chargement_modele,
        "duree_calcul_secondes": duree_calcul,
        "taille_vecteurs_octets": vecteurs_path.stat().st_size,
        "taille_correspondance_octets": correspondance_path.stat().st_size,
    }
    _ecrire_json_atomique(rapport_path, rapport)
    return rapport


def verifier_embeddings(
    chunks_jsonl: Path = CHUNKS_JSONL,
    vecteurs_path: Path = VECTEURS_NPY,
    correspondance_path: Path = EMBEDDINGS_CORRESPONDANCE_JSONL,
    rapport_path: Path = RAPPORT_EMBEDDINGS_JSON,
) -> dict[str, Any]:
    """Vérifie l'intégrité, l'actualité et la correspondance exacte des embeddings."""
    for p in (chunks_jsonl, vecteurs_path, correspondance_path, rapport_path):
        if not p.exists():
            raise FileNotFoundError(f"Fichier manquant : {p}")

    rapport = json.loads(rapport_path.read_text(encoding="utf-8"))
    empreinte_actuelle = calculer_sha256_fichier(chunks_jsonl)
    if rapport.get("empreinte_chunks_sha256") != empreinte_actuelle:
        raise ValueError("Embeddings obsolètes : chunks.jsonl a changé depuis l'encodage.")

    vecteurs = np.load(vecteurs_path)
    stats_val = valider_vecteurs(vecteurs, rapport.get("dimension"))

    lignes_corr = [
        json.loads(l)
        for l in correspondance_path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    if len(lignes_corr) != stats_val["nombre_vecteurs"]:
        raise ValueError(
            f"Désalignement vecteurs ({stats_val['nombre_vecteurs']}) vs correspondance ({len(lignes_corr)})."
        )
    for idx, ligne in enumerate(lignes_corr):
        if ligne.get("position") != idx:
            raise ValueError(f"Ordre non déterministe à la position {idx}.")

    return {
        "valide": True,
        "nombre_vecteurs": stats_val["nombre_vecteurs"],
        "dimension": stats_val["dimension"],
        "ecart_norme_l2_max": stats_val["ecart_norme_l2_max"],
    }


def main(argv: list[str] | None = None) -> int:
    parseur = argparse.ArgumentParser(description="Calcul des embeddings E5 sur CPU (AgriSmart RAG).")
    parseur.add_argument("--verifier", action="store_true", help="Vérifie les embeddings existants.")
    parseur.add_argument("--batch-size", type=int, default=BATCH_SIZE_EMBEDDINGS_DEFAUT)
    parseur.add_argument("--hors-ligne", action="store_true", help="Force l'utilisation du cache local.")
    args = parseur.parse_args(argv)

    if args.verifier:
        bilan = verifier_embeddings()
        print(
            f"[verification_embeddings] Valide={bilan['valide']} | "
            f"Vecteurs={bilan['nombre_vecteurs']} | Dim={bilan['dimension']} | "
            f"Ecart L2 max={bilan['ecart_norme_l2_max']}"
        )
        return 0

    rapport = executer_embeddings(batch_size=args.batch_size, hors_ligne=args.hors_ligne)
    print(
        f"[embeddings] Modèle={rapport['modele']} | Dim={rapport['dimension']} | "
        f"Vecteurs={rapport['nombre_vecteurs']} (chunks={rapport['nombre_chunks_sources']}) | "
        f"Chargement={rapport['duree_chargement_modele_secondes']}s | "
        f"Calcul={rapport['duree_calcul_secondes']}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
