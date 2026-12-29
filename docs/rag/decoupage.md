# Étape 08 — Découpage Intelligent (`src/rag/decoupage.py`)

## 1. Architecture et paramètres

- **Source** : `data/processed/rag/extraction/pages_nettoyees.jsonl` + `data/rag/verification_sources.csv`.
- **Sorties** :
  - `data/processed/rag/chunks/chunks.jsonl`
  - `data/processed/rag/chunks/rapport_decoupage.json`
- **Paramètres** (`src/rag/configuration.py`) :
  - `TAILLE_MORCEAU_CARACTERES = 800`
  - `CHEVAUCHEMENT_CARACTERES = 150`
  - `TAILLE_MIN_MORCEAU_CARACTERES = 80`

## 2. Algorithme déterministe

1. Exclusion des pages vides ou non exploitables (moins de 2 caractères alphanumériques) et vérification d'éligibilité dans `verification_sources.csv`.
2. Hiérarchie de coupure avant `800` caractères :
   - Paragraphe (`\n\n`)
   - Fin de phrase (`. `, `! `, `? `)
   - Retour à la ligne (`\n`) ou frontière de mot (` `)
   - Coupure caractère en dernier recours.
3. Fusion des petits fragments finaux (`< 80` caractères) au chunk précédent si la taille reste `<= 800`.
4. Chevauchement cible de `150` caractères aligné sur frontière de mot, avec progression stricte des offsets (`debut_caractere`, `fin_caractere`) et identifiant déterministe `DOCxxx_Pxxxx_Cxxxx`.

## 3. Commandes et résultats réels

```powershell
.\.venv312\Scripts\python.exe -m src.rag.decoupage
.\.venv312\Scripts\python.exe -m src.rag.decoupage --verifier
```

- **Documents retenus** : `34 / 34`
- **Pages retenues** : `1 146 / 1 179` (`33` pages vides exclues)
- **Nombre total de chunks** : **`4 533`** (`3 571` en anglais, `962` en français)
- **Taille (caractères)** : min `6` | moyenne `618,15` | médiane `674` | max `800`
- **Chevauchement moyen réel** : `142,41` caractères
- **Durée** : `0,996 s`
