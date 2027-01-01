# Rapport Individuel Final — Membre B (Module RAG & Génération PDF)

## 1. Présentation d'AgriSmart & 2. Responsabilités du Membre B
AgriSmart est un assistant agricole d'aide au diagnostic des maladies de la tomate.
Le Membre B est exclusivement responsable de :
- **F6** : Recherche documentaire d'une conduite à tenir (passages consultables).
- **F7** : Réponses avec sources (titre, date, page ou section).
- **F8** : Reconnaissance de l'absence d'information et prudence sur les doses.
- **F15** : Génération d'une fiche de suivi PDF (photo, diagnostic, confiance, conseils, dates de contrôle, sources).

## 3. Exigences du cahier des charges
Corpus >= 20 documents institutionnels (FAO, INRA, ONSSA), inventaire et droits vérifiés,
recherche vectorielle, évaluation Recall@5 >= 0,80 sur 40 questions, comparaison de 3 stratégies
de prompting sur 30 questions, relecture de fidélité sur 20 réponses par deux membres,
et génération PDF F15.

## 4. Architecture du module RAG & 5. Technologies utilisées
- `src/rag/` : `configuration.py`, `schemas.py`, `collecte.py`, `extraction.py`, `nettoyage.py`,
  `decoupage.py`, `embeddings.py`, `indexation.py`, `synonymes.py`, `recherche_lexicale.py`,
  `reranking.py`, `recherche.py`, `citations.py`, `pertinence.py`, `evaluation.py`,
  `prompts.py`, `evaluation_prompts.py`, `fidelite.py`, `fiche_pdf.py`, `preparer.py`.
- Technologies : Python 3.12.10, PyMuPDF 2.3, `sentence-transformers` 6.3.0 (`intfloat/multilingual-e5-small`),
  `faiss-cpu` 1.16.1, `numpy` 2.6.0, ReportLab 5.2.0, Pillow 13.0.0, Ollama 0.40.26 (`qwen2.5:1.5b`).

## 6. Corpus documentaire & 7. Vérification des sources
- **40 documents** collectés dans `data/rag/inventaire.csv` (FAO, INRA Maroc, ONSSA Maroc, Agri-Réseau, GRAB, ICIPE, universités `.edu`).
- **34 documents éligibles** et indexés (`verification_sources.csv` distinguant technique, métadonnées, droits d'utilisation et redistribution).
- Exclusions documentées : `DOC001` (hors sujet), `DOC037` (INRA 2018 scanné 90 pages sans texte), `DOC009`/`DOC013`/`DOC014`/`DOC034` (dates non confirmées). `DOC038` limité aux pages 56 et 68 ; `DOC040` (ToBRFV) conservé comme source complémentaire sans nouvelle classe.

## 8. Extraction et nettoyage & 9. Chunking
- Extraction PyMuPDF page par page (`1 179` pages extraites, `2 319 700` caractères, `370 125` mots après nettoyage) dans `pages_nettoyees.jsonl`.
- Nettoyage prudent (NFC, suppression des artefacts de bannière `DOC036`, en-têtes répétitifs, mots coupés).
- Chunking déterministe (`800` caractères max, chevauchement `150`, fusion `< 80`) : **`4 505` chunks** (`1 118` pages retenues, taille moyenne `621,89` car.).

## 10. Embeddings E5 & 11. Indexation FAISS
- Modèle `intfloat/multilingual-e5-small` sur CPU avec préfixes `passage: ` / `query: `, `float32`, normalisation L2 (`ecart_norme_l2_max = 0.0`).
- **`4 505` vecteurs** de dimension **`384`** indexés dans `faiss.IndexFlatIP` (`6 919 725` octets).

## 12. Recherche BM25, 13. Recherche hybride & 14. Reranking
- BM25 (`k1=1.5`, `b=0.75`) + sémantique E5 (`50` candidats chacun) fusionnés par **RRF** (`k=60`), complétés par un reranking léger (`src/rag/reranking.py`) et déduplication Jaccard (`0.65`).

## 15. F6, 16. F7 & 17. F8
- `src/rag/recherche.py::recherche_rag(question)` conforme au contrat de `src/agent/tools.py`.
- `src/rag/citations.py` garantit titre, date, page, ID et URL.
- `src/rag/pertinence.py` rejette le hors-domaine, les autres cultures (`poirier`, `pommier`, `olivier`), les questions vagues et les demandes de doses sans association explicite produit ↔ dose (`VP=3, VN=10, FP=0, FN=0`, `5/5` doses absentes rejetées).

## 18. Prompt Engineering & 19. Évaluation scientifique
- **40 questions indépendantes (Baseline Prompt 06)** :
  - Sémantique seule : `Recall@5 = 0.4000`, `P@1 = 0.2750`, `MRR = 0.3250`
  - BM25 seul : `Recall@5 = 0.3875`, `P@1 = 0.2000`, `MRR = 0.2708`
  - Hybride : **`Recall@5 = 0.4750`**, `P@1 = 0.3250`, `MRR = 0.3717`
- **Comparaison diagnostique après améliorations** : `Recall@5 = 0.5125`, `Hit@5 = 0.5250`, `P@1 = 0.2500`, `MRR = 0.3529` (baisse de P@1/MRR documentée). L'objectif `0,80` n'est pas atteint à granularité chunk exacte.
- **90 générations réelles Ollama (`qwen2.5:1.5b`) sur 30 questions** : `30/30` réussies par stratégie (`0` erreur). Stratégie C (Prompt Structuré) provisoirement recommandée (`1/5` dose inventée sans F8 vs `2/5` Zero-Shot et `3/5` Few-Shot), avec limite observée sur les citations spontanées (`1/30`).
- **Notebooks exécutés** : `notebooks/rag/01_evaluation_recherche.ipynb` et `02_prompt_engineering.ipynb`.

## 20. Analyse des erreurs
Documentée dans `docs/rag/analyse_erreurs_rag.md` et `data/processed/rag/evaluation/audit_annotations.csv` (biais FR→FR, pages voisines, multi-sources équivalentes).

## 21. F15 — Fiche PDF
Implémentée dans `src/rag/fiche_pdf.py` (`generer_fiche_pdf` -> `bytes`, `sauvegarder_fiche_pdf` -> `Path`), validée visuellement (`data/processed/rag/fiches_pdf/previews/*.png`).

## 22. Tests automatisés, 23. Sécurité & 24. Reproductibilité
- Tests RAG (`pytest tests/rag -v`) et `preparer.py --verifier` pour la reproductibilité en 1 commande.
- Aucun `verify=False`, aucun `pickle`, échappement XML/HTML dans ReportLab, protection traversée de répertoires.

## 25. Contribution individuelle, 26. Limites, 27. Intégration & 28. Conclusion
Transmission documentée dans `docs/rag/HANDOFF_MEMBRE_D.md`. Relecture humaine de `grille_evaluation_fidelite.csv` et branchement par le Membre D restent à finaliser.

---

## Matrice de conformité

| Référence | Exigence | Module / Fichier | Preuve | État | Limitation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **F6** | Recherche conduite à tenir | `src/rag/recherche.py` | `recherche_rag()`, `demo_recherche.py` | **Conforme et vérifié** | Branchement `tools.py` (Membre D) en attente |
| **F7** | Réponses avec sources | `src/rag/citations.py` | `Citation`, `preparer_contexte_documentaire` | **Partiellement conforme** | Validation bout-en-bout après intégration D |
| **F8** | Absence d'information & doses | `src/rag/pertinence.py` | `VP=3, VN=10, FP=0, FN=0`, `5/5` doses | **Conforme et vérifié** | À revalider en intégration agent |
| **F15** | Fiche PDF complète | `src/rag/fiche_pdf.py` | `fiche_demo.pdf`, PNG, 19 tests | **Conforme et vérifié** | Branchement Streamlit (Membre D) en attente |
| **Corpus** | >= 20 docs (FAO, INRA, ONSSA) | `data/rag/inventaire.csv` | 40 collectés, 34 indexés | **Conforme et vérifié** | `DOC037` scanné exclu (sans OCR) |
| **Recall@5** | 40 questions, objectif >= 0,80 | `src/rag/evaluation.py` | `0.4750` (baseline), `0.5125` (diag.) | **Objectif non atteint** | Biais FR/EN et granularité chunk |
| **Prompts** | 3 stratégies sur 30 questions | `src/rag/evaluation_prompts.py` | 90/90 générations `qwen2.5:1.5b` | **Conforme et vérifié** | Citations spontanées faibles (`1/30`) |
| **Fidélité** | 20 réponses relues à deux | `docs/rag/grille_evaluation_fidelite.csv` | 20 réponses réelles prêtes | **Validation humaine en attente** | Relecture par 2 membres requise |
| **Notebooks** | Graphiques et exécution | `notebooks/rag/*.ipynb` | Exécutés via `nbconvert` | **Conforme et vérifié** | — |
| **Reproductibilité** | Préparation & tests | `src/rag/preparer.py`, `tests/rag/` | `preparer --verifier`, `pytest` | **Conforme et vérifié** | INRA via `Invoke-WebRequest` sous Windows |
