# Corpus documentaire RAG — AgriSmart (Membre B)

## 1. Objectif du corpus

Constituer un socle documentaire agricole fiable, traçable et exploitable pour
alimenter le module RAG d'AgriSmart (**F6**, **F7** et **F8**) sur la culture
de la tomate, ses principales maladies et ravageurs, la conduite préventive,
l'irrigation, les effets météorologiques et la surveillance des parcelles.

---

## 2. Méthode de sélection et organismes retenus

- **Priorité institutionnelle** : publications officielles de la **FAO**, des
  organismes publics de recherche et de vulgarisation agricole (**Agri-Réseau /
  MAPAQ**, **GRAB**, **ICIPE**), et des services universitaires d'extension
  agronomique (**.edu** : University of Nebraska-Lincoln, Kansas State
  University, University of Wisconsin-Madison, Kentucky State University,
  Virginia Tech, UConn, Purdue University).
- **Critères techniques** : fichiers PDF accessibles publiquement en HTTP/HTTPS,
  texte extractible vérifié par PyMuPDF, absence de doublon SHA-256.
- **Rigueur documentaire** : aucune date ni licence inventée ; distinction
  explicite entre accès public et droit de redistribution ; séparation entre
  contrôle technique (PyMuPDF) et validation des métadonnées.

---

## 3. Statistiques réelles du corpus

Mesures issues de `data/processed/rag/rapport_collecte.json` (`python -m src.rag.collecte --verifier`) :

| Indicateur | Valeur |
| :--- | :--- |
| Entrées dans `data/rag/inventaire.csv` | 40 (`DOC001`–`DOC040`) |
| Documents éligibles à l'indexation (`eligible_indexation=oui`) | **34** |
| Documents à métadonnées incomplètes (`eligible_indexation=non`) | 4 (`DOC009`, `DOC013`, `DOC014`, `DOC034`) |
| Documents exclus (`non_exploitable`) | 2 (`DOC001` hors sujet, `DOC037` scanné sans texte) |
| Doublons SHA-256 | 0 |
| Total des pages vérifiées localement (`collecte --verifier`, 38 PDF éligibles au téléchargement) | **1 602 pages** |

---

## 4. Tableau des documents répertoriés

| ID | Titre | Organisme | Date | Langue | Statut | Lien officiel |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| DOC001 | FAO Publications Newsletter (hors sujet tomate) | FAO | 2019-12-13 | en | `non_exploitable` | [Lien](https://openknowledge.fao.org/server/api/core/bitstreams/db846e9a-cb1c-48f7-be3a-79ff7ae95eb0/content) |
| DOC002 | Developing an IPM and Biorational Program for Tuta absoluta in Nigeria | FAO | 2019-07 | en | `verifie` | [Lien](https://openknowledge.fao.org/server/api/core/bitstreams/a4b336e8-c221-4ce7-ad51-00da3d9061df/content) |
| DOC003 | Tomato Integrated Pest Management - An Ecological Guide | FAO | 2000 | en | `verifie` | [Lien](https://openknowledge.fao.org/server/api/core/bitstreams/79f188d5-64cf-49a0-b924-47bc7a184eb5/content) |
| DOC004 | Field Guide Exercises for IPM in Tomatoes (Part II) | FAO | 2008-09-02 | en | `verifie` | [Lien](https://openknowledge.fao.org/server/api/core/bitstreams/4ab10899-d93f-4571-b36d-7a0dbf841f32/content) |
| DOC005 | Field Guide Exercises for IPM in Vegetables (Part I) | FAO | 2008-09-02 | en | `verifie` | [Lien](https://openknowledge.fao.org/server/api/core/bitstreams/8c1cfbbd-0f8a-4c0e-9592-10226efad5dc/content) |
| DOC006 | FAO Regional Vegetable Disease Diagnosis, Ecology and Management Training | FAO | 2007-09 | en | `verifie` | [Lien](https://openknowledge.fao.org/server/api/core/bitstreams/b08da4f8-641-4e32-886b-f7e49932d51a/content) |
| DOC007 | Irrigation Manual - Module 9: Planning, Development, Monitoring and Evaluation | FAO | 2008-05-13 | en | `verifie` | [Lien](https://openknowledge.fao.org/server/api/core/bitstreams/8de388c3-69f3-4c6e-b46d-240a5486e93f/content) |
| DOC008 | Irrigation Manual - Module 4: Crop Water Requirements and Irrigation Scheduling | FAO | 2008-05-13 | en | `verifie` | [Lien](https://openknowledge.fao.org/server/api/core/bitstreams/e7d053e8-9c16-4ceb-80d5-990865b794c6/content) |
| DOC009 | Mildiou de la tomate en champ (*Phytophthora infestans*) | Agri-Réseau / RAP MAPAQ | non vérifiée | fr | `a_verifier` | [Lien](https://www.agrireseau.net/documents/Document_111519.pdf) |
| DOC010 | La tomate de serre, une plante hôte pour le mildiou | MAPAQ / Agri-Réseau | 2003-06-13 | fr | `verifie` | [Lien](https://www.agrireseau.net/lab/documents/mildiou%20tomate.pdf) |
| DOC011 | Bulletin N° 3 Spécial phytoprotection bio | RAP / MAPAQ / Agri-Réseau | 2019-06-28 | fr | `verifie` | [Lien](https://www.agrireseau.net/documents/Document_100319.pdf) |
| DOC012 | Bulletin N° 1 Spécial phytoprotection bio | RAP / MAPAQ / Agri-Réseau | 2021-06-23 | fr | `verifie` | [Lien](https://www.agrireseau.net/documents/Document_106888.pdf) |
| DOC013 | Présentation — Maladies des cultures en serre | Agri-Réseau / MAPAQ | non vérifiée | fr | `a_verifier` | [Lien](https://www.agrireseau.net/legumesdeserre/documents/Pr%C3%A9sentation-maladies%20serres.pdf) |
| DOC014 | Maladies bactériennes de la tomate et du poivron | MAPAQ / Agri-Réseau | non vérifiée | fr | `a_verifier` | [Lien](https://www.agrireseau.net/legumeschamp/documents/maladiespower.pdf) |
| DOC015 | Le chancre bactérien de la tomate de champ : biologie et symptômes | RAP / MAPAQ / Agri-Réseau | non vérifiée | fr | `a_verifier` | [Lien](https://www.agrireseau.net/documents/Document_104024.pdf) |
| DOC016 | Moucheture bactérienne de la tomate de champ : biologie et symptômes | RAP / MAPAQ / Agri-Réseau | non vérifiée | fr | `a_verifier` | [Lien](https://www.agrireseau.net/documents/Document_104025.pdf) |
| DOC017 | Module 4 Chapitre 7 : Cultures en serre (Tomates de serre) | Agri-Réseau / MAPAQ | 2010-02-04 | fr | `verifie` | [Lien](https://www.agrireseau.net/agriculturebiologique/documents/marai_chapitre_7cultures_serre.pdf) |
| DOC018 | Protection de la tomate en AB — avril 2018 | GRAB PACA | 2018-04 | fr | `verifie` | [Lien](https://www.grab.fr/wp-content/uploads/2018/04/8-fiche-protection-AB-tomate-refbio-paca-mars-avril-2018.pdf) |
| DOC019 | A Guide to IPM in Tomato Production | ICIPE | 2003 | en | `verifie` | [Lien](https://www.icipe.org/sites/default/files/j11-2003%20A%20Guide%20to%20IPM%20in%20Tomato%20Production%20.pdf) |
| DOC020 | Tomato Diseases (EC1864) | UNL Extension | 2011-05-04 | en | `verifie` | [Lien](https://extensionpubs.unl.edu/archive/1259/2011/pdf/view/ec1864-2011.pdf) |
| DOC021 | Tomato Leaf and Fruit Diseases and Disorders (L721) | K-State Extension | 2017-09-12 | en | `verifie` | [Lien](https://bookstore.ksre.ksu.edu/pubs/tomato-leaf-and-fruit-diseases-and-disorders_L721.pdf) |
| DOC022 | Bacterial Spot of Tomato | UW-Madison PDDC | non vérifiée | en | `a_verifier` | [Lien](https://pddc.wisc.edu/wp-content/blogs.dir/39/files/Fact_Sheets/FC_PDF/Bacterial_Spot_of_Tomato.pdf) |
| DOC023 | Tomato Disease Identification and Management (KYSU-CEP-FACT-ANR-2026-006) | Kentucky State University | 2026 | en | `verifie` | [Lien](https://www.kysu.edu/documents/college-of-agriculture-communities-the-sciences/Fact%20Sheet_Plant-Disease%20102.pdf) |
| DOC024 | Identifying and Managing Three Major Disease Threats in Greenhouse Tomatoes (SPES-820NP) | Virginia Cooperative Extension | 2026 | en | `verifie` | [Lien](https://www.pubs.ext.vt.edu/content/dam/pubs_ext_vt_edu/spes/spes-820/SPES-820.pdf) |
| DOC025 | Tips on Scouting for Pests and Diseases on Greenhouse Tomatoes | UConn Extension | 2019-09-13 | en | `verifie` | [Lien](https://ipm-cahnr.media.uconn.edu/wp-content/uploads/sites/3216/2022/12/01tipsonscoutinggreenhousetomatoes.pdf) |
| DOC026 | Problem: Spider Mites on Tomato | K-State Horticulture | 2022-01-27 | en | `verifie` | [Lien](https://hnr.k-state.edu/extension/horticulture-resource-center/common-pest-problems/documents/Tomato%20Spider%20Mites.pdf) |
| DOC027 | Tomato Late Blight: Identification and Management (A4052-01) | UW-Extension | 2015-01-06 | en | `verifie` | [Lien](https://barron.extension.wisc.edu/files/2023/02/Tomato-Late-Blight.pdf) |
| DOC035 | Lutte intégrée : bonnes questions, bonnes réponses | RAP / MAPAQ / Agri-Réseau | 1998-05-08 | fr | `verifie` | [Lien](https://www.agrireseau.net/agriculturebiologique/documents/b06cs98%20Lut%20Int%20Bonnes%20questions%20r%C3%A9ponses%20JIM.pdf) |
| DOC036 | Fiche technique sur la tomate | INRA Maroc | 2023-06-20 | fr | `verifie` | [Lien](https://www.inra.org.ma/sites/default/files/publications/fichetechniques/tomate.pdf) |
| DOC037 | Rapport d'activité INRA 2018 (PDF scanné sans texte) | INRA Maroc | 2019-05-31 | fr | `non_exploitable` | [Lien](https://www.inra.org.ma/sites/default/files/docs/rapactivites/rapactivites18fr.pdf) |
| DOC038 | Rapport d'activité INRA 2011 (sections tomate p.56 et p.68) | INRA Maroc | 2011 | fr | `verifie` | [Lien](https://www.inra.org.ma/sites/default/files/docs/rapactivites/rapactivites11fr.pdf) |
| DOC039 | Gestion phytosanitaire de la mineuse de la tomate (*Tuta absoluta*) | ONSSA Maroc | 2010-04 | fr | `verifie` | [Lien](https://www.onssa.gov.ma/wp-content/uploads/2021/11/guide_pratique_gestion_de_la_tomate.pdf) |
| DOC040 | Virus des fruits bruns et rugueux de la tomate (ToBRFV) | ONSSA Maroc | 2020-05 | fr | `verifie` | [Lien](https://www.onssa.gov.ma/wp-content/uploads/2021/11/ToBRFV.pdf) |

---

## 5. Licences et restrictions

- Tous les documents retenus sont accessibles publiquement sans authentification.
- Pour `DOC015` et `DOC016`, la mention explicite *"La reproduction de ce document ou de l'une de ses parties est autorisée à condition d'en mentionner la source"* figure dans le PDF.
- Pour les autres documents, l'accès public est vérifié mais les droits exacts de redistribution commerciale restent à confirmer ; les fichiers PDF restent en local dans `data/raw/rag/` (ignorés par `.gitignore`) et ne sont pas redistribués sur GitHub.

---

## 6. Couverture des 9 maladies/ravageurs et thèmes complémentaires

| Maladie / Ravageur / Thème | Documents associés | Couverture |
| :--- | :--- | :--- |
| 1. Alternariose (Early Blight) | DOC003, DOC005, DOC006, DOC011, DOC012, DOC018, DOC019, DOC020, DOC021, DOC024 | Bonne |
| 2. Mildiou (Late Blight) | DOC003, DOC004, DOC005, DOC006, DOC010, DOC011, DOC012, DOC018, DOC019, DOC020, DOC025, DOC027, DOC028 (+ DOC009 à vérifier) | Très bonne |
| 3. Taches bactériennes (Bacterial Spot) | DOC003, DOC005, DOC006, DOC011, DOC012, DOC018, DOC019, DOC020, DOC021, DOC023, DOC024 (+ DOC014/015/016/022 à vérifier) | Très bonne |
| 4. Cladosporiose (Leaf Mold) | DOC011, DOC012, DOC018, DOC019, DOC024, DOC025 (+ DOC009/013 à vérifier) | Bonne |
| 5. Septoriose (Septoria Leaf Spot) | DOC003, DOC011, DOC012, DOC019, DOC020, DOC021, DOC024 (+ DOC009/016 à vérifier) | Bonne |
| 6. Acariens / Araignées rouges (Spider Mites) | DOC003, DOC006, DOC011, DOC012, DOC017, DOC018, DOC019, DOC025, DOC026 | Bonne |
| 7. **Corynesporiose (Target Spot)** | *Aucun document identifié dans les PDF extraits* | **Insuffisante / manquante** |
| 8. Tomato Yellow Leaf Curl Virus (TYLCV) | DOC003, DOC006, DOC019 | Partielle (à renforcer en français) |
| 9. Tomato Mosaic Virus (ToMV) | DOC003, DOC005, DOC006, DOC018, DOC019, DOC020, DOC023 | Bonne |
| 10. Tomate saine / caractéristiques | DOC003, DOC004, DOC005, DOC006, DOC017, DOC018, DOC019, DOC021, DOC023, DOC024, DOC028 | Bonne |
| 11–15. Prévention, irrigation, météo, IPM, surveillance | DOC002–DOC008, DOC017–DOC021, DOC023–DOC028 | Très bonne |

---

## 7. Documents exclus et limitations rencontrées

- **DOC001** (`db846e9a-...`) : exclu (`non_exploitable`) car l'URL FAO pointait vers une newsletter générale (4 pages) et non vers un guide tomate.
- **INRA Maroc (`inra.org.ma`)** et **CIRAD (`agritrop.cirad.fr`)** : certaines URL ont échoué lors de la résolution (`SSL: CERTIFICATE_VERIFY_FAILED` sur `inra.org.ma`, erreur HTTP 404 ou timeout sur certains liens). Aucun contournement SSL n'a été effectué.
- **ONSSA Maroc** : l'index phytosanitaire (`eservice.onssa.gov.ma/CPUA.aspx`) est un portail web dynamique et non un PDF statique téléchargeable.
- **Thème manquant** : la **corynesporiose (Target Spot, *Corynespora cassiicola*)** n'est pas couverte dans les 27 PDF actuels ; un document dédié (ex. UF/IFAS ou Agri-Réseau) devra être ajouté à l'étape suivante.

---

## 8. Instructions de téléchargement et de vérification

```powershell
# Reconstituer le corpus localement (télécharge les PDF manquants dans data/raw/rag/)
.\.venv312\Scripts\python.exe -m src.rag.collecte

# Vérifier uniquement les fichiers locaux sans accès réseau
.\.venv312\Scripts\python.exe -m src.rag.collecte --verifier
```

### Cas particulier : téléchargement des PDF `inra.org.ma` sous Windows

Le serveur `www.inra.org.ma` fournit une chaîne de certificats intermédiaires
incomplète pour `urllib` / OpenSSL (`CERTIFICATE_VERIFY_FAILED`), tout en étant
validé par le magasin de confiance standard de Windows (SChannel). Sans jamais
désactiver la vérification TLS, les autres membres peuvent récupérer les 3 PDF
INRA sous PowerShell avec :

```powershell
New-Item -ItemType Directory -Force -Path data\raw\rag\inra | Out-Null
Invoke-WebRequest -Uri "https://www.inra.org.ma/sites/default/files/publications/fichetechniques/tomate.pdf" -OutFile "data\raw\rag\inra\DOC036_inra_fiche_technique_tomate.pdf" -UseBasicParsing
Invoke-WebRequest -Uri "https://www.inra.org.ma/sites/default/files/docs/rapactivites/rapactivites18fr.pdf" -OutFile "data\raw\rag\inra\DOC037_inra_rapport_2018.pdf" -UseBasicParsing
Invoke-WebRequest -Uri "https://www.inra.org.ma/sites/default/files/docs/rapactivites/rapactivites11fr.pdf" -OutFile "data\raw\rag\inra\DOC038_inra_rapport_2011.pdf" -UseBasicParsing
```

Puis relancer `.\.venv312\Scripts\python.exe -m src.rag.collecte --verifier`.
