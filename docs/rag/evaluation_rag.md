# Évaluation Officielle RAG — 40 Questions (`src/rag/evaluation.py`)

## 1. Méthodologie et séparation des jeux

- **Jeu de calibration** : `data/eval/questions_calibration_rag.jsonl` (32 questions, utilisé uniquement pour régler `rrf_k`, `seuil_cosinus_min`, `seuil_bm25_min` et `ratio_chevauchement_lexical_min`).
- **Jeu de test officiel** : `data/eval/questions_test_rag.jsonl` (40 questions indépendantes en français, annotées préalablement avec `id_document`, `id_chunk` et `page` réels).
- **Empreinte de l'index évalué** : `intfloat/multilingual-e5-small`, `4 505` vecteurs (`dim=384`), `empreinte_chunks_sha256 = a6a5a0...` (voir `rapport_evaluation_rag.json`).
- **Commande reproductible** : `.\.venv312\Scripts\python.exe -m src.rag.evaluation`

---

## 2. Résultats comparatifs réels (40 questions)

| Méthode | Phase | Precision@1 | Precision@5 | Recall@5 | Hit@5 | MRR | Temps moyen | Temps médian | Temps p95 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sémantique seule** | Retrieval brut | `0.2750` | `0.0850` | `0.4000` | `0.4250` | `0.3250` | `0.0165s` | `0.0124s` | `0.0252s` |
| **Sémantique seule** | Pipeline F8 | — | — | `0.3500` | `0.3750` | — | — | — | — |
| **Lexicale BM25 seule** | Retrieval brut | `0.2000` | `0.0850` | `0.3875` | `0.4000` | `0.2708` | `0.0066s` | `0.0061s` | `0.0085s` |
| **Lexicale BM25 seule** | Pipeline F8 | — | — | `0.3875` | `0.4000` | — | — | — | — |
| **Hybride (E5 + BM25 + RRF)** | Retrieval brut | **`0.3250`** | **`0.1000`** | **`0.4750`** | **`0.4750`** | **`0.3717`** | `0.0218s` | `0.0195s` | `0.0320s` |
| **Hybride (E5 + BM25 + RRF)** | Pipeline F8 | — | — | **`0.4750`** | **`0.4750`** | — | — | — | — |

### Constat par rapport à l'objectif académique (`Recall@5 >= 0,80`)

- La recherche **hybride** surpasse nettement le sémantique seul (`+7,5` points de Recall@5) et le lexical seul (`+8,75` points), tout en conservant `0` faux rejet F8 sur les 40 questions documentées.
- L'objectif strict **`Recall@5 >= 0,80` n'est pas atteint (`0,4750` en baseline, `0,5125` en comparaison diagnostique après améliorations)** à granularité chunk/page exacte. Les causes sont détaillées dans `docs/rag/audit_annotations.csv` et `docs/rag/analyse_erreurs_rag.md` (annotations pointant vers 1 à 2 chunks précis alors que 34 documents contiennent souvent des passages équivalents dans d'autres documents français, et biais lexical FR→FR sur les maladies documentées principalement en anglais).

---

## 3. Comparaison diagnostique après améliorations (Prompt 07)

Améliorations apportées sans modifier les annotations originales (résultats sauvegardés séparément dans `data/processed/rag/evaluation/amelioree/`) :
- Expansion multilingue étendue aux concepts généraux (`aspersion` → `overhead irrigation`, `serre` → `greenhouse`, `depistage` → `scouting`, etc.) ;
- Passage de `20` à `50` candidats par méthode et `max_passages_par_document` de `2` à `3` ;
- Reranking léger explicable (`src/rag/reranking.py`) combinant RRF, cosinus, BM25, recouvrement et bonus de classe.

| Configuration (Hybride, 40 questions) | Precision@1 | Precision@5 | Recall@5 | Hit@5 | MRR | Temps moyen |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Prompt 06)** | `0.3250` | `0.1000` | `0.4750` | `0.4750` | `0.3717` | `0.0218s` |
| **Améliorée (comparaison diagnostique)** | `0.2500` | `0.1100` | **`0.5125`** | **`0.5250`** | `0.3529` | `0.0408s` |
