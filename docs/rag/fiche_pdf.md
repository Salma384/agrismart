# Génération de Fiches PDF de Suivi Phytosanitaire — F15 (`src/rag/fiche_pdf.py`)

## 1. Architecture et signatures publiques

Le module `src/rag/fiche_pdf.py` génère localement des fiches A4 professionnelles
avec **ReportLab Platypus**, sans dépendre de Streamlit, d'Ollama ni du module Vision :

```python
from src.rag.fiche_pdf import generer_fiche_pdf, sauvegarder_fiche_pdf
from src.rag.schemas import DonneesFichePDF

pdf_bytes: bytes = generer_fiche_pdf(donnees)
```

- `generer_fiche_pdf(donnees: DonneesFichePDF) -> bytes` : retourne directement
  les octets PDF (idéal pour `st.download_button`).
- `sauvegarder_fiche_pdf(donnees, nom_fichier=None, dossier_sortie=FICHES_PDF_DIR, ecraser=False) -> Path` :
  sauvegarde atomique locale sécurisée contre les traversées de répertoires.

---

## 2. Contenu et design de la fiche

- **Identité visuelle** : A4 portrait, en-tête/pied de page numéroté, palette agricole
  (`#195B39`, `#23864D`, `#EFF6F0`, `#25352B`, avertissement `#D97706`), police
  Unicode (`AgriSans` / Arial ou repli Helvetica).
- **7 sections** :
  1. Identification (ID, date, culture, statut complet/partiel).
  2. Photo analysée (JPG/PNG, correction EXIF, redimensionnement proportionnel,
     Grad-CAM optionnelle, jamais d'image de remplacement trompeuse).
  3. Diagnostic (maladie probable, confiance Vision en `%`, autres classes, doute).
  4. Conseils agricoles (issus du RAG, sans invention de dose).
  5. Dates de contrôle (issues du calendrier Membre C, ou mention d'absence).
  6. Sources documentaires dédupliquées avec liens HTTP/HTTPS cliquables.
  7. Avertissement réglementaire/agronomique.

---

## 3. Sécurité et démonstration

- Échappement XML/HTML systématique avant insertion dans `Paragraph`.
- Refus du chargement d'images depuis des URL externes ; taille max `10 Mo`.
- Aucun chemin absolu ni donnée personnelle sensible dans le PDF.

```powershell
# Générer les fiches de démonstration et leurs aperçus PNG
.\.venv312\Scripts\python.exe -m src.rag.demo_fiche_pdf
```

Sorties vérifiées visuellement via PyMuPDF :
- `data/processed/rag/fiches_pdf/fiche_demo.pdf` (1 page A4, 1 image, 96 319 octets)
- `data/processed/rag/fiches_pdf/fiche_demo_partielle.pdf` (1 page A4, 75 847 octets)
- Aperçus PNG dans `data/processed/rag/fiches_pdf/previews/`
