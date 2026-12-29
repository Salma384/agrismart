# Gestion de l'Absence d'Information (F8) et Prudence Pesticides

## 1. Principes (`src/rag/pertinence.py`)

Un simple seuil cosinus fixe est insuffisant : `intfloat/multilingual-e5-small`
attribue fréquemment des scores `>= 0,76` même sur des questions hors sujet.
Le module `src/rag/pertinence.py` combine plusieurs signaux :

- présence de termes du domaine agricole/phytosanitaire ou d'une classe détectée ;
- score cosinus Top 1 (`seuil_cosinus_min = 0.80`) ;
- score BM25 maximal (`seuil_bm25_min = 2.0`) ;
- taux de recouvrement lexical entre la requête et les 3 premiers passages (`ratio_chevauchement_lexical_min = 0.25`).

## 2. Catégories distinguées

1. `hors_domaine` → `{"trouve": False, "passages": []}` (*Information non trouvée dans les documents disponibles.*)
2. `domaine_sans_reponse` → `{"trouve": False, "passages": []}`
3. `question_vague` → `{"trouve": False, "passages": []}` (ex. *"Taches ?"*, *"Feuilles jaunes ?"*)
4. `information_disponible` → `{"trouve": True, "passages": [...]}`
5. Panne technique → exception levée par `recherche_rag` (distincte de F8).

## 3. Prudence sur les doses de pesticides

- Rejet explicite des cultures hors périmètre AgriSmart (`poirier`, `pommier`, `olivier`, `vigne`, `blé`, etc.) lorsqu'elles ne mentionnent pas la tomate.
- Association stricte produit ↔ dose : une dose chiffrée avec unité explicite (`/L`, `/ha`, `/hl`, `/m2`) n'est acceptée que si la substance active demandée apparaît dans une fenêtre de `120` caractères autour de la dose.
- Sur le jeu indépendant de 13 questions (`evaluation_f8_independante.json`) après correction : **`VP = 3`, `VN = 10`, `FP = 0`, `FN = 0`**, et **`5/5`** demandes de doses absentes rejetées.

## 4. Limites et calibration

La calibration sur 32 questions de développement (`data/eval/questions_calibration_rag.jsonl`)
sert uniquement au réglage initial ; l'évaluation officielle Recall@5 sur 40 questions
sera réalisée séparément.
