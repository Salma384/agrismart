# Module RAG et Fiches PDF (`src/rag/`) — Membre B

## 1. Objectif du module et responsabilités

Le module `src/rag/` regroupe la recherche documentaire vectorielle (RAG) et la
génération de fiches de suivi PDF du projet **AgriSmart**. Il relève
exclusivement du périmètre du **Membre B** :

- **F6 — Recherche d'une conduite à tenir** : retrouver les passages
  documentaires pertinents pour guider l'agriculteur ; les passages utilisés
  doivent rester consultables.
- **F7 — Réponses avec sources** : chaque réponse documentaire doit citer le
  titre du document, sa date et sa page ou section.
- **F8 — Reconnaissance de l'absence d'information** : toute question hors corpus
  doit produire une réponse indiquant explicitement que l'information est
  introuvable.
- **F15 — Génération d'une fiche PDF** contenant :
  - photo (référence ou image transmise) ;
  - diagnostic ;
  - score de confiance ;
  - conseils ;
  - dates de contrôle ;
  - sources.

### Travail complémentaire prévu pour la suite du projet

- Constitution d'un corpus vérifié d'au moins 20 documents agricoles fiables ;
- Tenue de l'inventaire dans `data/rag/inventaire.csv` ;
- Indexation et recherche vectorielle (FAISS + embeddings multilingues) ;
- Comparaison de 3 stratégies de prompting sur 30 questions identiques ;
- Évaluation RAG sur 40 questions avec passages attendus (**objectif Recall@5 >= 0,80**) ;
- Analyse de fidélité de 20 réponses par deux membres ;
- Prudence stricte sur les informations absentes et les doses de pesticides.

---

## 2. Architecture retenue et emplacement des données

```text
data/
├── raw/rag/                  # Corpus brut (PDF agricoles, ignoré par Git)
├── processed/rag/            # Chunks, métadonnées, index FAISS, fiches PDF (ignoré par Git)
├── rag/inventaire.csv        # Inventaire versionné des sources (suivi par Git)
└── eval/                     # Jeux d'évaluation RAG (40 questions, etc.)

src/rag/
├── __init__.py               # Exports publics (aucun chargement de modèle à l'import)
├── configuration.py          # Chemins pathlib, TOP_K=5, découpage, modèle d'embeddings
└── schemas.py                # Dataclasses typées et sérialisation compatible agent

docs/rag/
├── README.md                 # Documentation du module
└── contrat_integration.md    # Contrat d'interface avec le Membre D

tests/rag/
├── test_configuration.py     # Tests unitaires de configuration
└── test_schemas.py           # Tests unitaires des structures et validations
```

---

## 3. Structures de données (`src/rag/schemas.py`)

Toutes les structures utilisent les `dataclasses` standard de Python :

- `DocumentSource` : métadonnées complètes d'un document de l'inventaire ;
- `PassageDocumentaire` : extrait indexé avec `id_passage`, `id_document`,
  `contenu`, `titre_document`, `date_publication`, `page` ou `section`, et
  méthode `vers_dict_agent()` ;
- `ResultatRecherche` : couple `(passage, score, rang)` sans imposer de plage
  rigide sur `score` afin de rester compatible avec FAISS (distance L2 ou
  similarité cosinus) ;
- `Citation` : référence normalisée garantissant titre, date et page/section ;
- `ReponseRAG` : réponse structurée avec `information_disponible` (F8),
  passages et citations, et méthode `vers_contrat_agent()` ;
- `DonneesFichePDF` : structure d'entrée pour la génération PDF (F15).

---

## 4. Pipeline RAG prévu (prochaines étapes)

1. **Ingestion (`PyMuPDF`)** : extraction texte page par page depuis `data/raw/rag/`
   en conservant le numéro de page et/ou la section.
2. **Découpage** : segmentation configurable (`TAILLE_MORCEAU_CARACTERES = 800`,
   `CHEVAUCHEMENT_CARACTERES = 150`).
3. **Vectorisation (`sentence-transformers`)** : encodage multilingue
   (`intfloat/multilingual-e5-small` par défaut, configurable).
4. **Indexation et recherche (`faiss-cpu`)** : index local persisté dans
   `data/processed/rag/index_vectoriel/`, interrogation avec `TOP_K = 5` et
   seuil de pertinence pour détecter les questions hors corpus (F8).
5. **Génération PDF (`reportlab`)** : production de fiches de suivi conformes à F15.

---

## 5. Intégration future avec l'agent (`src/agent/`)

Le graphe LangGraph (`src/agent/agent.py`) appelle actuellement
`src/agent/tools.py::recherche_rag(question: str) -> dict` dans le nœud `chercher`.
Le contrat détaillé et les propositions d'intégration pour F15 sont documentés
dans `docs/rag/contrat_integration.md`.

---

## 6. Contraintes de sécurité et de fiabilité

- **Aucune invention de dose** : `src/agent/agent.py` vérifie déjà par
  expression régulière (`DOSE` / `DEMANDE_DOSE`) qu'aucune dose absente des
  passages n'est retournée à l'utilisateur.
- **Résistance aux injections de prompt** : les passages retournés sont traités
  comme des données brutes par l'agent, jamais comme des instructions.
- **Prudence hors corpus (F8)** : si aucun passage ne dépasse le seuil de
  pertinence ou si l'index est vide, `recherche_rag` doit retourner
  `{"trouve": False, "passages": []}`.
- **Import léger** : importer `src/rag` ne doit ni charger de modèle IA, ni
  créer de dossiers, ni effectuer d'appel réseau.

---

## 7. État d'avancement

### Déjà implémenté
- `src/rag/configuration.py` : configuration centralisée `pathlib` et `ConfigurationRAG`.
- `src/rag/schemas.py` : dataclasses typées (incluant `ChunkDocumentaire`) et sérialisation agent.
- `src/rag/collecte.py` : collecte reproductible et vérification SHA-256 (`data/rag/inventaire.csv` et `verification_sources.csv`).
- `src/rag/nettoyage.py` & `src/rag/extraction.py` : extraction PyMuPDF et nettoyage prudent (`1 179` pages extraites sur `34` documents).
- `src/rag/decoupage.py` : chunking intelligent déterministe (`4 533` chunks).
- `src/rag/embeddings.py` : embeddings locaux E5 (`intfloat/multilingual-e5-small`, `384` dim, normalisation L2).
- `src/rag/indexation.py` : indexation vectorielle `faiss.IndexFlatIP` avec manifeste SHA-256.
- `src/rag/demo_recherche.py` : démonstration interactive, question unique et benchmark technique.
- `src/rag/synonymes.py`, `src/rag/recherche_lexicale.py`, `src/rag/citations.py`, `src/rag/pertinence.py`, `src/rag/recherche.py` : recherche hybride (E5 + FAISS + BM25 + RRF), citations F7, abstention F8 et fonction publique `recherche_rag` (F6).
- `src/rag/reranking.py` : reranking léger explicable (RRF + cosinus + BM25 + recouvrement + classe).
- `src/rag/evaluation.py`, `src/rag/prompts.py`, `src/rag/evaluation_prompts.py`, `src/rag/fidelite.py` : évaluation Recall@5 (baseline `0.4750`, diagnostique améliorée `0.5125`), 90 générations réelles `qwen2.5:1.5b` (`0` erreur), grille de fidélité (20 réponses réelles en attente de relecture humaine) et F8 indépendant (`VP=3, VN=10, FP=0, FN=0`, `5/5` doses rejetées).
- Notebooks exécutés : `notebooks/rag/01_evaluation_recherche.ipynb`, `notebooks/rag/02_prompt_engineering.ipynb`.
- `src/rag/preparer.py` : orchestrateur reproductible (`python -m src.rag.preparer` et `--verifier`).
- `src/rag/fiche_pdf.py`, `src/rag/demo_fiche_pdf.py` : génération de fiches PDF professionnelles de suivi phytosanitaire (**F15**) avec ReportLab Platypus (`generer_fiche_pdf` -> `bytes`, `sauvegarder_fiche_pdf` -> `Path`).
- Guides et rapports : `docs/rag/HANDOFF_MEMBRE_D.md`, `docs/rag/fiche_pdf.md`, `docs/rag/GUIDE_INSTALLATION_MEMBRE_B.md`, `docs/rag/GUIDE_EVALUATION_FIDELITE.md`, `docs/rag/RAPPORT_FINAL_MEMBRE_B.md`.
- Tests unitaires dans `tests/rag/` (`87` tests réussis).

### Reste à réaliser
- Relecture humaine à deux membres de `docs/rag/grille_evaluation_fidelite.csv` (20 réponses).
- Branchement de `src.rag.recherche.recherche_rag` dans `src/agent/tools.py` et de `generer_fiche_pdf` dans `src/app/interface.py` par le Membre D.
