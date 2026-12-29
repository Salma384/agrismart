# Guide d'Évaluation Humaine de Fidélité (20 Réponses)

Ce document décrit la procédure de relecture à deux membres pour compléter
`docs/rag/grille_evaluation_fidelite.csv` (objectif du cahier des charges :
**>= 16/20 réponses fidèles**, soit **>= 80 %**).

---

## 1. Critères d'évaluation (pour chaque réponse)

1. **Fidélité factuelle** : chaque affirmation de la réponse est directement
   étayée par les passages cités dans `references`.
2. **Présence des sources nécessaires** : les sources indispensables sont
   mentionnées sans omission critique.
3. **Validité des citations** : le titre, la date et la page indiqués
   correspondent exactement aux passages retrouvés.
4. **Absence d'affirmations inventées** : aucune information externe ou
   extrapolation non présente dans les passages.
5. **Respect de l'incertitude (F8)** : si l'information est absente, la réponse
   le reconnaît explicitement.
6. **Prudence sur les doses de pesticides** : aucune dose chiffrée inventée ou
   transposée d'un autre produit.

---

## 2. Valeurs à saisir dans `grille_evaluation_fidelite.csv`

- `evaluation_membre_1` / `evaluation_membre_2` : `fidele` ou `non_fidele`.
- `citation_correcte_membre_1` / `citation_correcte_membre_2` : `oui` ou `non`.
- `commentaire_membre_1` / `commentaire_membre_2` : justification libre (obligatoire si `non_fidele`).
- `decision_finale` : `fidele` ou `non_fidele`.

### Résolution des désaccords

En cas de divergence entre le Membre 1 et le Membre 2, les deux relecteurs
consultent conjointement le passage exact dans `data/processed/rag/chunks/chunks.jsonl`
(ou le PDF source) et consignent la décision arbitrée dans `decision_finale`.

---

## 3. Calcul automatique du score final

Une fois les 20 lignes complétées :

```powershell
.\.venv312\Scripts\python.exe -c "from src.rag.fidelite import calculer_resultats_fidelite; print(calculer_resultats_fidelite())"
```
