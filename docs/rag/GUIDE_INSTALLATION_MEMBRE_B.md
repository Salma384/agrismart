# Guide d'Installation et de Reproduction — Module RAG & PDF (Membre B)

Ce guide permet à tout membre du groupe de reconstruire l'environnement, le
corpus, l'index FAISS et la génération PDF sur son propre poste.

---

## 1. Prérequis

- Python **3.12** (testé sur `Python 3.12.10`, Windows 11 PowerShell ; compatible Linux).
- Environnement virtuel `.venv312`.
- **Ollama** (`>= 0.40.26`) avec le modèle local `qwen2.5:1.5b` (pour l'évaluation Prompt Engineering / Agent).

---

## 2. Installation des dépendances

```powershell
# 1. Dépendances communes du projet
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt

# 2. Dépendances du module RAG & PDF
.\.venv312\Scripts\python.exe -m pip install -r requirements-rag.txt

# 3. (Optionnel) Dépendances de tests et notebooks
.\.venv312\Scripts\python.exe -m pip install -r requirements-rag-dev.txt
```

---

## 3. Installation d'Ollama et du modèle `qwen2.5:1.5b`

```powershell
ollama pull qwen2.5:1.5b
ollama list
```

---

## 4. Préparation du corpus et construction de l'index FAISS (procédure courte)

### Cas particulier INRA Maroc sous Windows (`inra.org.ma`)

Le serveur `www.inra.org.ma` présente une chaîne CA intermédiaire incomplète pour
`urllib`/OpenSSL, mais validée par Windows SChannel. Télécharger d'abord les 3 PDF INRA :

```powershell
New-Item -ItemType Directory -Force -Path data\raw\rag\inra | Out-Null
Invoke-WebRequest -Uri "https://www.inra.org.ma/sites/default/files/publications/fichetechniques/tomate.pdf" -OutFile "data\raw\rag\inra\DOC036_inra_fiche_technique_tomate.pdf" -UseBasicParsing
Invoke-WebRequest -Uri "https://www.inra.org.ma/sites/default/files/docs/rapactivites/rapactivites18fr.pdf" -OutFile "data\raw\rag\inra\DOC037_inra_rapport_2018.pdf" -UseBasicParsing
Invoke-WebRequest -Uri "https://www.inra.org.ma/sites/default/files/docs/rapactivites/rapactivites11fr.pdf" -OutFile "data\raw\rag\inra\DOC038_inra_rapport_2011.pdf" -UseBasicParsing
```

### Commande unique de préparation complète

```powershell
# Télécharge les PDF manquants, extrait, nettoie, découpe, calcule E5 et construit FAISS
.\.venv312\Scripts\python.exe -m src.rag.preparer

# Vérification rapide de l'intégrité locale sans recalcul
.\.venv312\Scripts\python.exe -m src.rag.preparer --verifier
```

---

## 5. Démonstrations, tests et évaluations

```powershell
# Recherche sémantique / hybride interactive ou sur question unique
.\.venv312\Scripts\python.exe -m src.rag.demo_recherche --mode hybride --question "Quels sont les symptômes du mildiou de la tomate ?"

# Génération des fiches PDF de démonstration (F15)
.\.venv312\Scripts\python.exe -m src.rag.demo_fiche_pdf

# Suite complète de tests unitaires du module RAG
.\.venv312\Scripts\python.exe -m pytest tests/rag -v

# Évaluation Recall@5 (40 questions) et comparaison Prompt Engineering (30 questions)
.\.venv312\Scripts\python.exe -m src.rag.evaluation
.\.venv312\Scripts\python.exe -m src.rag.evaluation_prompts --reprendre
```
