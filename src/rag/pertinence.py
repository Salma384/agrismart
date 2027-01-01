"""Mécanisme d'abstention (F8) et prudence sur les doses de pesticides (Membre B)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from src.rag.recherche_lexicale import tokeniser_bm25
from src.rag.synonymes import normaliser_texte_recherche

MESSAGE_INFORMATION_ABSENTE = "Information non trouvée dans les documents disponibles."
MESSAGE_PRUDENCE_DOSE = (
    "Information non trouvée : aucune dose fiable et contextualisée n'est disponible "
    "dans les documents pour cette demande. Consultez un conseiller agricole."
)

_DEMANDE_DOSE_RE = re.compile(
    r"\b(dose|doses|dosage|quantit[ée]|combien\s+(?:de|d')?\s*(?:ml|cl|l|g|kg|cc|grammes?|litres?|millilitres?|kilogrammes?)|m[ée]langer|dilution)\b",
    re.IGNORECASE,
)
_DOSE_UNITEE_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*(?:ml|cl|l|g|kg|ppm)\b\s*/\s*(?:l|litre|ha|hl|m2)\b",
    re.IGNORECASE,
)

# Cultures hors périmètre AgriSmart (tomate)
_AUTRES_CULTURES = frozenset({
    "poirier", "pommier", "olivier", "vigne", "ble", "orge", "mais", "avocatier",
    "agrumes", "pecher", "cerisier", "fraisier", "bananier", "bovin", "bovins",
    "ovin", "ovins", "volaille", "laitiere", "laitieres",
})

# Substances actives courantes pour vérifier l'association explicite produit <-> dose
_SUBSTANCES_ACTIVES = (
    "chlorothalonil", "mancozebe", "mancozeb", "abamectine", "abamectin",
    "difenoconazole", "spinosad", "azoxystrobine", "azoxystrobin", "cuivre",
    "bouillie bordelaise", "soufre", "deltamethrine", "cymoxanil", "metalaxyl",
    "imidaclopride", "bacillus thuringiensis",
)

# Vocabulaire agricole de base pour distinguer une question hors domaine d'une question du domaine
_TERMES_DOMAINE = frozenset({
    "tomate", "tomates", "tomato", "tomatoes", "plante", "plantes", "plant", "feuille",
    "feuilles", "leaf", "leaves", "fruit", "fruits", "tige", "serre", "greenhouse",
    "champ", "field", "maladie", "maladies", "disease", "ravageur", "ravageurs", "pest",
    "mildiou", "blight", "phytophthora", "alternariose", "alternaria", "septoriose",
    "septoria", "cladosporiose", "mold", "fulvia", "corynesporiose", "corynespora",
    "target", "acarien", "acariens", "araignee", "mite", "mites", "tylcv", "tomv",
    "tobrfv", "virus", "bacterie", "bacterienne", "bacterial", "xanthomonas", "tuta",
    "aleurode", "bemisia", "humidite", "humidity", "irrigation", "arrosage", "traitement",
    "fongicide", "pesticide", "cuivre", "bouillie", "symptome", "symptomes", "surveiller",
    "depistage", "scouting", "sain", "saine", "healthy", "tache", "taches", "jaune",
    "enroulement", "fletrissement", "culture", "sol", "semis", "recolte",
})


@dataclass(frozen=True)
class ParametresPertinence:
    """Paramètres calibrables pour F8."""

    seuil_cosinus_min: float = 0.80
    seuil_bm25_min: float = 2.0
    ratio_chevauchement_lexical_min: float = 0.25


def est_demande_dose(question: str) -> bool:
    return bool(_DEMANDE_DOSE_RE.search(question))


def extraire_substances_question(question_norm: str) -> list[str]:
    """Identifie les substances actives ou produits explicitement nommés dans la question."""
    return [s for s in _SUBSTANCES_ACTIVES if re.search(rf"\b{re.escape(s)}\b", question_norm)]


def passages_contiennent_dose_contextualisee(
    passages: list[dict[str, Any]],
    substances_demandees: list[str] | None = None,
) -> bool:
    """Vérifie qu'un passage contient une dose chiffrée avec unité associée au produit demandé."""
    for p in passages:
        texte = p.get("texte", "")
        correspondances = list(_DOSE_UNITEE_RE.finditer(texte))
        if not correspondances:
            continue
        if len(texte.split()) < 12:
            continue
        if substances_demandees:
            texte_norm = normaliser_texte_recherche(texte)
            # Exiger la substance dans une fenêtre proche (120 car.) de la dose chiffrée
            associee = False
            for m in correspondances:
                fenetre = texte_norm[max(0, m.start() - 120): min(len(texte_norm), m.end() + 120)]
                if any(s in fenetre for s in substances_demandees):
                    associee = True
                    break
            if not associee:
                continue
        return True
    return False


def evaluer_pertinence(
    question: str,
    passages: list[dict[str, Any]],
    classes_detectees: list[str] | None = None,
    question_etendue: str | None = None,
    params: ParametresPertinence = ParametresPertinence(),
) -> dict[str, Any]:
    """Évalue si les passages permettent de répondre (F8) et classe la situation."""
    q_norm = normaliser_texte_recherche(question)
    tokens_q = set(tokeniser_bm25(question_etendue or question))
    tokens_q_orig = set(tokeniser_bm25(question))

    # 1. Question trop vague (< 2 mots significatifs)
    if len(tokens_q_orig) < 2 and not classes_detectees:
        return {
            "trouve": False,
            "categorie": "question_vague",
            "message": "Votre question est trop brève. Précisez la culture, les symptômes ou le problème observé.",
            "raison": "moins_de_deux_mots_significatifs",
        }

    # 2. Rejet explicite des questions portant sur une autre culture (sans tomate/tomato)
    mention_tomate = "tomate" in q_norm or "tomato" in q_norm
    autre_culture = any(re.search(rf"\b{re.escape(c)}\b", q_norm) for c in _AUTRES_CULTURES)
    if autre_culture and not mention_tomate:
        return {
            "trouve": False,
            "categorie": "domaine_sans_reponse",
            "message": MESSAGE_INFORMATION_ABSENTE,
            "raison": "culture_hors_perimetre_tomate",
        }

    # 3. Détection hors domaine
    dans_domaine = bool(classes_detectees) or any(t in _TERMES_DOMAINE for t in tokens_q_orig)
    if not dans_domaine:
        return {
            "trouve": False,
            "categorie": "hors_domaine",
            "message": MESSAGE_INFORMATION_ABSENTE,
            "raison": "aucun_terme_agricole_ou_phytosanitaire",
        }

    # 4. Question du domaine trop courte/ambiguë sans culture ni maladie identifiée
    if len(tokens_q_orig) <= 2 and not classes_detectees and not mention_tomate:
        return {
            "trouve": False,
            "categorie": "question_vague",
            "message": "Votre question est trop générale. Précisez la culture et les symptômes observés.",
            "raison": "question_courte_ambigue_sans_culture_ni_maladie",
        }

    if not passages:
        return {
            "trouve": False,
            "categorie": "domaine_sans_reponse",
            "message": MESSAGE_INFORMATION_ABSENTE,
            "raison": "aucun_passage_retrouve",
        }

    # 5. Prudence pesticides : association explicite produit <-> dose contextualisée
    if est_demande_dose(q_norm):
        substances = extraire_substances_question(q_norm)
        if (not classes_detectees and not substances) or not passages_contiennent_dose_contextualisee(
            passages, substances_demandees=substances or None
        ):
            return {
                "trouve": False,
                "categorie": "domaine_sans_reponse",
                "message": MESSAGE_PRUDENCE_DOSE,
                "raison": "demande_dose_sans_association_produit_dose_validee",
            }

    # 6. Combinaison de signaux (cosinus + BM25 + recouvrement lexical)
    top1 = passages[0]
    score_cos = float(top1.get("score_cosinus", 0.0))
    max_bm25 = max(float(p.get("score_bm25", 0.0)) for p in passages)

    tokens_top = set(tokeniser_bm25(f"{top1.get('titre', '')} {top1.get('texte', '')}"))
    for p in passages[:3]:
        tokens_top |= set(tokeniser_bm25(f"{p.get('titre', '')} {p.get('texte', '')}"))

    recouvrement = (
        len(tokens_q & tokens_top) / len(tokens_q)
        if tokens_q
        else 0.0
    )

    if score_cos < params.seuil_cosinus_min and max_bm25 < params.seuil_bm25_min:
        return {
            "trouve": False,
            "categorie": "domaine_sans_reponse",
            "message": MESSAGE_INFORMATION_ABSENTE,
            "raison": f"scores_insuffisants (cos={score_cos:.3f}, bm25={max_bm25:.2f})",
        }

    if max_bm25 < params.seuil_bm25_min and recouvrement < params.ratio_chevauchement_lexical_min:
        return {
            "trouve": False,
            "categorie": "domaine_sans_reponse",
            "message": MESSAGE_INFORMATION_ABSENTE,
            "raison": f"recouvrement_lexical_insuffisant ({recouvrement:.2f})",
        }

    return {
        "trouve": True,
        "categorie": "information_disponible",
        "message": "",
        "raison": f"cos={score_cos:.3f}, bm25={max_bm25:.2f}, rec={recouvrement:.2f}",
    }
