# Extraction et Nettoyage du Texte — Module RAG (Membre B)

## 1. Architecture

- `src/rag/nettoyage.py` : normalisation Unicode (NFC), suppression des
  caractères de contrôle, normalisation des espaces, recollement prudent des
  mots coupés en fin de ligne, détection et suppression des en-têtes et pieds
  de page répétitifs, tout en préservant les accents, nombres, unités, noms
  scientifiques, négations, titres et listes.
- `src/rag/extraction.py` : lecture de `data/rag/inventaire.csv` et
  `data/rag/verification_sources.csv`, filtrage des documents éligibles,
  extraction page par page avec PyMuPDF (`pymupdf`), génération atomique de :
  - `data/processed/rag/extraction/pages_brutes.jsonl`
  - `data/processed/rag/extraction/pages_nettoyees.jsonl`
  - `data/processed/rag/extraction/rapport_extraction.json`

---

## 2. Commandes reproductibles

```powershell
# Extraction et nettoyage complets des documents éligibles
.\.venv312\Scripts\python.exe -m src.rag.extraction

# Vérification d'intégrité des fichiers JSONL et du rapport
.\.venv312\Scripts\python.exe -m src.rag.extraction --verifier

# Analyse d'un document unique sans écraser les résultats globaux
.\.venv312\Scripts\python.exe -m src.rag.extraction --document DOC003
```

---

## 3. Format JSONL produit

Chaque ligne de `pages_brutes.jsonl` et `pages_nettoyees.jsonl` correspond à une
page (numérotation à partir de `1`) :

```json
{
  "id_page": "DOC003_P0012",
  "id_document": "DOC003",
  "titre": "...",
  "organisme": "...",
  "date_publication": "...",
  "url": "...",
  "licence": "...",
  "langue": "...",
  "theme": "...",
  "page": 12,
  "texte": "...",
  "nombre_caracteres": 1540,
  "nombre_mots": 245,
  "statut": "ok"
}
```

Statuts possibles d'une page : `"ok"`, `"vide"` (0 caractère), `"peu_textuelle"`
(< 30 caractères, à vérifier pour OCR).

---

## 4. Résultats réels obtenus

Mesures issues de `data/processed/rag/extraction/rapport_extraction.json` :

- **Documents dans l'inventaire** : 40 (`DOC001`–`DOC040`)
- **Documents éligibles traités** : **34**
- **Documents exclus** : **6**
  - `DOC001` : hors sujet (newsletter générale FAO)
  - `DOC037` : rapport INRA 2018 entièrement scanné sans couche texte (0 caractère extractible)
  - `DOC009`, `DOC013`, `DOC014`, `DOC034` : métadonnées de date de publication
    incomplètes dans `verification_sources.csv` (`eligible_indexation=non`)
- **Filtrage multidisciplinaire** : `DOC038` (Rapport d'activité INRA 2011, 96 pages) est filtré sur les pages `56` et `68` relatives à la tomate (94 pages hors sujet exclues, pagination originale conservée).
- **Erreurs d'extraction** : 0
- **Pages extraites** : **1 179** (dont **27** pages vides et **51** pages à
  vérifier pour OCR)
- **Caractères** : `2 408 039` (brut) → `2 319 714` (nettoyé)
- **Mots (nettoyé)** : `370 132`
- **Durée réelle** : `2,605 s`

---

## 5. Préparation de l'étape de chunking

Les fichiers `pages_nettoyees.jsonl` conservent toutes les métadonnées
nécessaires aux citations **F7** (`titre`, `date_publication`, `page`, `url`,
`id_document`, `id_page`). L'étape suivante pourra découper chaque page nettoyée
en morceaux (chunks) selon `TAILLE_MORCEAU_CARACTERES = 800` et
`CHEVAUCHEMENT_CARACTERES = 150` définis dans `src/rag/configuration.py`.
