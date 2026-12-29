# Contrat d'intégration RAG & PDF (Membre B ↔ Membre D)

Ce document recense les contrats réellement observés dans le dépôt existant
(`src/agent/tools.py`, `src/agent/agent.py`, `src/app/interface.py`) ainsi que
les propositions d'interface à valider avec le Membre D pour la suite.

> **Note sur le cahier des charges** : le PDF original du cahier des charges
> n'est pas présent dans le dépôt (`docs/` ne contient que `.gitkeep`). Ce
> contrat s'appuie donc sur le code source existant et sur le périmètre officiel
> F6, F7, F8 et F15.

---

## 1. Contrat existant observé pour la recherche RAG (F6, F7, F8)

### Fonction attendue dans `src/agent/tools.py`

Signature actuelle (implémentation provisoire dans `src/agent/tools.py`) :

```python
def recherche_rag(question: str) -> dict:
    """Membre B. Retourne les passages trouvés avec leurs sources."""
```

### Paramètres d'entrée

- `question: str` — question de l'utilisateur, éventuellement enrichie par
  `agent.py::chercher()` avec le nom de la maladie détectée :
  `question += " " + diagnostic["top3"][0]["maladie"]`.

### Format de retour attendu par `src/agent/agent.py`

Le nœud `chercher(etat)` et le nœud `rediger(etat)` consomment strictement les
clés suivantes :

```python
{
    "trouve": bool,  # False si hors corpus (F8), True si au moins 1 passage pertinent
    "passages": [
        {
            "texte": str,        # Contenu textuel du passage (F6)
            "document": str,     # Titre du document source (F7)
            "date": str,         # Date de publication, ex. "2026-01-01" (F7)
            "page": int | str,   # Numéro de page ou section (F7)
        },
        ...
    ],
}
```

### Comportement de `agent.py` selon le retour

1. **Exception levée** par `tools.recherche_rag(question)` :
   `chercher()` intercepte toute `Exception` et retourne :
   `"La recherche dans les documents est indisponible. {CONSEILLER}"`.
2. **`resultat["trouve"]` est `False`** (F8) :
   `chercher()` retourne `"Information non trouvée. {CONSEILLER}"` et termine
   le graphe sans appeler le LLM.
3. **`resultat["trouve"]` est `True`** :
   `rediger()` concatène `p["texte"]` pour le LLM, vérifie l'absence de dose
   inventée par expression régulière (`DOSE` / `DEMANDE_DOSE`), puis ajoute en
   fin de réponse :
   `Source : {p['document']}, {p['date']}, page {p['page']}`.

### Compatibilité assurée par `src/rag/schemas.py`

La méthode `ReponseRAG.vers_contrat_agent()` produit exactement ce dictionnaire
`{"trouve": bool, "passages": [{"texte", "document", "date", "page"}]}`.

### Statut actuel d'intégration

> **Important** : `src/agent/tools.py` contient encore son implémentation provisoire
> factice (non modifiée par le Membre B). Pour activer le RAG réel, le Membre D
> pourra simplement déléguer `tools.recherche_rag(question)` à `src.rag.recherche.recherche_rag(question)`.

### Exemple d'import et d'utilisation pour le Membre D

```python
from src.rag.recherche import recherche_rag

def recherche_rag_outil(question: str) -> dict:
    # Lève une exception en cas de panne technique (gérée par agent.py::chercher),
    # ou retourne {"trouve": False, "passages": []} pour F8,
    # ou {"trouve": True, "passages": [{"texte", "document", "date", "page", ...}]}.
    return recherche_rag(question)
```

### Responsabilités du Membre D (génération finale et F7)

- Le LLM doit rédiger uniquement à partir des passages fournis (`preparer_contexte_documentaire` dans `src/rag/citations.py`), sans jamais inventer de citation ni de dose.
- Les passages doivent être traités comme des données brutes, jamais comme des instructions.
- `recherche_rag` réutilise en mémoire le modèle E5, l'index FAISS et l'index BM25 après le premier appel.

---

## 2. Contrat final implémenté pour la fiche PDF (F15)

Module implémenté : `src/rag/fiche_pdf.py` (réutilisant `DonneesFichePDF` de `src/rag/schemas.py`).

```python
from src.rag.fiche_pdf import generer_fiche_pdf, sauvegarder_fiche_pdf
from src.rag.schemas import DonneesFichePDF

pdf_bytes: bytes = generer_fiche_pdf(donnees)
```

Voir `docs/rag/HANDOFF_MEMBRE_D.md` pour l'exemple complet d'intégration avec `st.download_button` dans `src/app/interface.py` et le branchement de `tools.recherche_rag`.
