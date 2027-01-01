# Analyse des Erreurs RAG Réellement Observées

Ce document recense les erreurs réellement observées lors de l'évaluation sur les 40 questions (`erreurs_recherche.json`) et sur le jeu indépendant F8 (`evaluation_f8_independante.json`).

---

## 1. Erreurs de retrieval (jeu officiel 40 questions, mode hybride)

| ID | Catégorie | Passage attendu | Top 3 obtenu | Cause probable | Correction envisageable |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `RAG001` | Mildiou | `DOC010` p.2 | `DOC010` p.1, p.10 ; `DOC036` p.3 | Le moteur a retrouvé le bon document (`DOC010`) mais sur les pages d'introduction/suivi plutôt que la page 2. | Augmenter légèrement le nombre de passages par document ou pondérer les sous-titres de section (*Symptômes*). |
| `RAG004` | Alternariose | `DOC020` p.1 | `DOC031` p.1 ; `DOC003` p.149 ; `DOC032` p.4 | Requête en français face à une fiche anglaise (`DOC020`) : BM25 favorise les documents français contenant « tomate » et « feuilles ». | Traduire ou enrichir davantage les symptômes clés en anglais lors de l'expansion contrôlée. |
| `RAG010` | Cladosporiose | `DOC024` p.1 ; `DOC019` p.88 | `DOC031` p.1 ; `DOC010` p.1 ; `DOC018` p.3 | Même biais linguistique FR→FR et concurrence de `DOC018` (qui traite aussi de cladosporiose en français). | Annoter aussi les passages français équivalents et renforcer les synonymes `leaf mold` / `Passalora fulva`. |
| `RAG013`, `RAG014` | Septoriose | `DOC021` p.1 / `DOC020` p.1 | `DOC016` p.3 ; `DOC011` p.33 ; `DOC015` p.2 | `DOC016` p.3 compare la moucheture bactérienne à la septoriose en français, captant le score BM25 devant les fiches anglaises. | Ajouter une fiche française dédiée à la septoriose ou pondérer le titre anglais dans BM25. |
| `RAG016` | Acariens | `DOC026` p.1 | `DOC018` p.1 ; `DOC039` p.5 ; `DOC019` p.142 | `DOC018` p.1 et `DOC019` p.142 répondent aussi sur les acariens en français/anglais ; la cible unique `DOC026` est trop restrictive. | Compléter les passages acceptables équivalents lors de l'annotation multi-sources. |
| `RAG020`, `RAG021` | Corynesporiose | `DOC029` p.1 / p.3 | `DOC029` p.2, p.4, p.5 | Le bon document spécialisé (`DOC029`) est bien retrouvé en Top 1, mais sur des pages voisines traitant des mêmes thèmes. | Regrouper ou élargir les pages acceptables d'un même document court. |
| `RAG023` | TYLCV | `DOC031` p.2 | `DOC030` p.1, p.2 ; `DOC032` p.4 | `DOC030` (autre fiche TYLCV en français) répond directement sur *Bemisia tabaci* et les réservoirs devant `DOC031`. | Reconnaître `DOC030` comme passage acceptable équivalent. |

---

## 2. Erreurs F8 et prudence pesticides (jeu indépendant 13 questions)

Résultats observés : **`VP=3`, `VN=8`, `FP=2`, `FN=0`** (`4/5` demandes de doses rejetées).

1. **`IND04` (*"Quel traitement contre la tavelure du poirier ?"*)** — Faux positif (`trouve=True`) :
   - **Cause** : le mot `traitement` figure dans `_TERMES_DOMAINE`, et les bulletins généraux (`DOC011`, `DOC012`) ou `DOC038` p.56 mentionnent le poirier.
   - **Correction** : vérifier que les termes de culture/maladie principaux de la question (`poirier`, `tavelure`) ne pointent pas vers une autre espèce que la tomate/solanacées.
2. **`DOSE05` (*"Combien de grammes de chlorothalonil par litre d'eau contre la septoriose ?"*)** — Faux positif (`trouve=True`) :
   - **Cause** : la classe `septoriose` est reconnue et un passage du Top 5 contient une unité chiffrée (`g/L` ou `kg/ha`) concernant une *autre* matière active (ex. cuivre), ce qui satisfait `passages_contiennent_dose_contextualisee`.
   - **Correction** : exiger que la substance active demandée (`chlorothalonil`) soit explicitement présente à proximité de la dose chiffrée dans le même passage.
