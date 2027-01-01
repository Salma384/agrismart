# Recherche Hybride et Fonction Publique F6 (`src/rag/recherche.py`)

## 1. Architecture et algorithme

La recherche combine trois briques locales sans appel API externe :

1. **Expansion contrôlée par synonymes** (`src/rag/synonymes.py`, `data/rag/synonymes_maladies.json`) :
   ajout de correspondances FR/EN/noms scientifiques (ex. `corynesporiose` → `Target Spot`, `Corynespora cassiicola`) sans altérer la question originale ni ses négations, et en distinguant strictement `ToMV`, `TMV` et `ToBRFV`.
2. **Recherche sémantique** (`intfloat/multilingual-e5-small` + `faiss.IndexFlatIP`) :
   récupération des `20` meilleurs candidats par similarité cosinus (`query: ...`).
3. **Recherche lexicale BM25** (`src/rag/recherche_lexicale.py`, `k1=1.5`, `b=0.75`) :
   récupération des `20` meilleurs candidats sur les `4 505` chunks indexés.
4. **Fusion Reciprocal Rank Fusion (RRF)** :
   `RRF(d) = somme(1 / (k + rang(d)))` avec `k = 60` configurable.
5. **Réduction des redondances et diversification** :
   filtrage Jaccard (`seuil = 0.65`) des chunks quasi-identiques issus du chevauchement et limitation à `2` passages par document (avec repli sur la réserve si nécessaire pour atteindre `TOP_K = 5`).

---

## 2. Signatures publiques (F6)

```python
from src.rag.recherche import recherche_rag

resultat = recherche_rag("Quels sont les symptômes du mildiou de la tomate ?")
```

Format de retour conforme à `src/agent/tools.py` :

```python
{
    "trouve": True,
    "passages": [
        {
            "texte": "...",
            "document": "La tomate de serre une plante hote pour le mildiou (Phytophthora infestans)",
            "date": "2003-06-13",
            "page": 1,
            "id_document": "DOC010",
            "id_chunk": "DOC010_P0001_C0001",
            "organisme": "MAPAQ / Agri-Reseau",
            "url": "https://...",
            "scores": {"cosinus": 0.9061, "bm25": 11.42, "rrf": 0.032266},
        }
    ],
}
```

- En cas d'absence d'information (F8) : `{"trouve": False, "passages": [], "categorie": ..., "message": ...}`.
- En cas de panne technique (index absent/corrompu, question vide) : une exception explicite (`FileNotFoundError`, `ValueError`) est levée afin de ne pas confondre panne et absence d'information.
- Les scores cosinus, BM25 et RRF ne sont **pas** des probabilités.

---

## 3. Commandes de comparaison

```powershell
.\.venv312\Scripts\python.exe -m src.rag.demo_recherche --mode hybride --question "Comment reconnaître la corynesporiose de la tomate ?"
.\.venv312\Scripts\python.exe -m src.rag.demo_recherche --mode semantique --question "Comment reconnaître la corynesporiose de la tomate ?"
.\.venv312\Scripts\python.exe -m src.rag.demo_recherche --mode lexical --question "Comment reconnaître la corynesporiose de la tomate ?"
.\.venv312\Scripts\python.exe -m src.rag.demo_recherche --test-rag --question "Quels sont les symptômes du mildiou de la tomate ?"
.\.venv312\Scripts\python.exe -m src.rag.demo_recherche --comparer-5
```
