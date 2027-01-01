# Démonstration de Recherche Sémantique (`src/rag/demo_recherche.py`)

## 1. Commandes d'utilisation

```powershell
# Mode interactif dans le terminal (taper 'exit', 'quit' ou 'q' pour quitter)
.\.venv312\Scripts\python.exe -m src.rag.demo_recherche

# Question unique
.\.venv312\Scripts\python.exe -m src.rag.demo_recherche --question "Quels sont les symptômes du mildiou de la tomate ?"

# Benchmark technique (10 questions)
.\.venv312\Scripts\python.exe -m src.rag.demo_recherche --benchmark
```

## 2. Mesures du benchmark technique

Sortie enregistrée dans `data/processed/rag/index_vectoriel/tests_recherche_technique.json` :

- **Chargement du modèle (hors ligne)** : `11,139 s`
- **Chargement de l'index FAISS** : `0,153 s`
- **Durée moyenne des 10 recherches** : `0,0199 s`

## 3. Limites observées

- Ces 10 questions constituent une validation technique et **non** l'évaluation officielle Recall@5 (prévue sur 40 questions).
- Les scores de similarité cosinus E5 restent élevés même sur une question hors sujet (`0,7627` pour la capitale du Japon contre `0,8382`–`0,9061` pour les questions tomate), ce qui confirme la nécessité d'un étalonnage rigoureux pour F8.
- Certains termes français rares (ex. *corynesporiose*) remontent d'abord des fiches généralistes en français avant la fiche anglaise spécialisée (`DOC029` *Target Spot* en rang 3).
