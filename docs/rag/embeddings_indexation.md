# Étapes 09 & 10 — Embeddings Multilingues E5 et Indexation FAISS

## 1. Embeddings (`src/rag/embeddings.py`)

- **Modèle** : `intfloat/multilingual-e5-small` (SentenceTransformers, exécution locale sur CPU en mode `eval()`).
- **Préfixes E5 obligatoires** :
  - `passage: <texte>` pour les chunks ;
  - `query: <question>` pour les requêtes utilisateur (sans jamais dupliquer le préfixe).
- **Contrôle de longueur** : vérification avec le tokenizer (`max_seq_length = 512`), sans troncature silencieuse (redécoupage traçable en sous-segments si dépassement).
- **Normalisation et type** : `float32`, normalisation L2 (`ecart_norme_l2_max = 0.0`), `batch_size = 32`, chargement paresseux, cache Hugging Face standard et reprise par checkpoint.
- **Sorties** : `data/processed/rag/embeddings/vecteurs.npy` (`6 962 816` octets), `correspondance.jsonl` (`5 540 678` octets), `rapport_embeddings.json`.
- **Mesures réelles** : `4 533` vecteurs de dimension `384`, chargement modèle `29,072 s`, calcul CPU `317,801 s`.

## 2. Indexation FAISS (`src/rag/indexation.py`)

- **Type d'index** : `faiss.IndexFlatIP(384)` (recherche exacte par produit scalaire = similarité cosinus sur vecteurs normalisés L2).
- **Sorties** : `data/processed/rag/index_vectoriel/agrismart.faiss` (`6 962 733` octets), `correspondance.jsonl`, `manifeste.json`, `rapport_indexation.json` (aucun `pickle`).
- **Mesures réelles** : `4 533` vecteurs indexés en `0,074 s`, intégrité vérifiée après sauvegarde et rechargement.

## 3. Commandes reproductibles

```powershell
.\.venv312\Scripts\python.exe -m src.rag.embeddings
.\.venv312\Scripts\python.exe -m src.rag.embeddings --verifier
.\.venv312\Scripts\python.exe -m src.rag.indexation
.\.venv312\Scripts\python.exe -m src.rag.indexation --verifier
.\.venv312\Scripts\python.exe -m src.rag.indexation --reconstruire
```
