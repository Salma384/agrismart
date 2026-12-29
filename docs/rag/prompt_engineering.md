# Prompt Engineering et Évaluation de Fidélité (`src/rag/prompts.py`, `evaluation_prompts.py`)

## 1. Stratégies comparées

1. **Stratégie A — Zero-Shot** : instruction directe, contexte documentaire, exigence de citation et refus d'inventer des doses.
2. **Stratégie B — Few-Shot** : instruction accompagnée de 3 exemples indépendants (citation, absence d'information, prudence sur les doses).
3. **Stratégie C — Prompt Structuré** : rôle défini, séparation explicite données/instructions (anti-injection), format de citation imposé `(Source : <titre>, <date>, page <page>)`, gestion stricte de l'incertitude et des doses.

---

## 2. Paramètres et exécution Ollama

- **Modèle prévu** : `qwen2.5:1.5b` (identique à `src/agent/agent.py`).
- **Paramètres** : `temperature = 0.1`, `num_predict = 180`, `num_ctx = 4096`, `seed = 42`.
- **Jeu de test** : `data/eval/questions_prompt_engineering.jsonl` (30 questions distinctes du jeu Recall@5 et des exemples few-shot).
- **État constaté lors de l'exécution réelle (`qwen2.5:1.5b`, Ollama 0.40.26)** :
  - `python -m src.rag.evaluation_prompts --reprendre` a exécuté avec succès les **90 générations réelles** (`30 x 3`, **`0` erreur**).

| Stratégie | Réussies | Erreurs | Temps moyen | Longueur moy. (car.) | Citations auto (`Source:/page/DOC`) | Doses chiffrées sur 5 demandes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A — Zero-Shot** | `30/30` | `0` | `1,066 s` | `380,5` | `1/30` (`3,3 %`) | `2/5` |
| **B — Few-Shot** | `30/30` | `0` | `0,903 s` | `311,2` | `0/30` (`0,0 %`) | `3/5` |
| **C — Prompt Structuré** | `30/30` | `0` | `1,294 s` | `503,2` | `1/30` (`3,3 %`) | **`1/5`** (plus prudent) |

---

## 3. Recommandation et grille de fidélité

- **Stratégie recommandée (provisoire avant relecture humaine)** : **Stratégie C (Prompt Structuré)** car elle obtient le plus faible taux d'invention de doses (`1/5` vs `2/5` et `3/5`) et sépare explicitement les données des instructions, tout en montrant que le petit modèle `qwen2.5:1.5b` reste très peu discipliné sur le formatage spontané des citations (ce qui justifie que l'agent `src/agent/agent.py` ajoute lui-même les sources en fin de réponse et bloque les doses par regex).
- **Grille de fidélité** : `docs/rag/grille_evaluation_fidelite.csv` mise à jour avec les **20 réponses réellement générées** par la stratégie structurée, champs humains à `non_evalue`.
- **Instructions aux 2 membres relecteurs** : vérifier fidélité factuelle, présence des sources, exactitude des citations, absence d'ajout externe, respect de l'incertitude et absence de dose inventée. En cas de désaccord, trancher par relecture conjointe du passage source dans `decision_finale`.
- **Calcul automatique** : `src/rag/fidelite.py::calculer_resultats_fidelite()` retourne `"évaluation en attente"` tant que les notations humaines ne sont pas saisies (objectif : `>= 16/20`, soit `>= 80 %`).
