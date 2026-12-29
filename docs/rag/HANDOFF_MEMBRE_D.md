# Document de Transmission — Membre B → Membre D

Ce document récapitule exactement comment brancher les modules **RAG (F6, F7, F8)** et **Fiche PDF (F15)** dans `src/agent/tools.py` et `src/app/interface.py` sans conflit.

---

## 1. Branchement de `recherche_rag` (`src/agent/tools.py`)

Actuellement, `src/agent/tools.py::recherche_rag(question)` retourne un passage factice.
Pour activer le moteur hybride réel (E5 + FAISS + BM25 + RRF + F8) :

```python
from src.rag.recherche import recherche_rag as _recherche_rag_reelle

def recherche_rag(question: str) -> dict:
    """Membre B. Délègue au moteur RAG hybride (F6, F7, F8)."""
    return _recherche_rag_reelle(question)
```

> **Attention** : utiliser un alias (`as _recherche_rag_reelle`) pour éviter tout conflit de nom avec la fonction `tools.recherche_rag`.

### Points d'attention observés lors des évaluations `qwen2.5:1.5b`

- Lors des 90 générations brutes avec `qwen2.5:1.5b`, seulement `1/30` réponses structurées incluait spontanément une citation détectable, `1/5` demandes de dose a produit une dose chiffrée malgré le prompt structuré, et le LLM ne s'est abstenu que sur `5/10` cas sans garde-fou amont.
- **Recommandations d'intégration dans `src/agent/agent.py`** :
  1. Exécuter F8 **en amont** via `recherche_rag(question)` (qui retourne `{"trouve": False, "passages": []}` de manière déterministe en cas d'information absente ou de dose non justifiée).
  2. Conserver le prompt structuré (`src/rag/prompts.py::SYSTEM_STRUCTUREE`) et les vérifications regex de doses dans `agent.py`.
  3. Conserver l'ajout systématique des sources réelles (`document`, `date`, `page`) en fin de réponse et vérifier que toute citation correspond aux passages retrouvés (`src/rag/citations.py`).

---

## 2. Branchement de la Fiche PDF F15 (`src/app/interface.py`)

Signature publique implémentée dans `src/rag/fiche_pdf.py` :

```python
from src.rag.fiche_pdf import generer_fiche_pdf
from src.rag.schemas import Citation, DonneesFichePDF
```

### Exemple d'utilisation avec Streamlit (`st.download_button`)

```python
donnees_pdf = DonneesFichePDF(
    culture="Tomate",
    diagnostic=diagnostic["top3"][0]["maladie"],
    score_confiance=diagnostic["top3"][0]["score"],
    autres_classes=diagnostic["top3"][1:],
    doute_diagnostic=diagnostic.get("doute", False),
    photo_octets=photo_envoyee,  # bytes issus de st.session_state.medias
    conseils=[reponse_texte],
    dates_controle=calendrier_res.get("dates_controle", []),
    sources=[
        Citation(
            titre=p["document"],
            date=p["date"],
            page=p["page"],
            id_document=p.get("id_document", ""),
        )
        for p in passages
    ],
    est_partiel=not bool(passages),
)

pdf_bytes = generer_fiche_pdf(donnees_pdf)

st.download_button(
    label="Télécharger la fiche PDF",
    data=pdf_bytes,
    file_name="fiche_agrismart.pdf",
    mime="application/pdf",
)
```

---

## 3. Statut de l'intégration

L'intégration finale reste à tester de bout en bout après le branchement par le Membre D dans `src/agent/tools.py` et `src/app/interface.py`.
