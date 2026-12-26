"""20 scénarios de l'agent, dont 5 cas d'erreur (E1 à E5). Outils et LLM simulés."""

import pytest

from src.agent import tools
from src.agent.agent import repondre

A, D, C = "a.jpg", "diagnostic", "calendrier"


def normal(invite):
    return "Surveillez les feuilles."


def dose(invite):
    return "Mettez 5 ml/L."


def panne(*args):
    raise ConnectionError


def flou(image):
    return {"top3": [], "doute": True, "gradcam": None}


def vide(question):
    return {"trouve": False, "passages": []}


def urgent(message):
    return {"culture": "tomate", "symptomes": ["taches"], "duree": "3 jours", "urgence": "élevée"}


# nom, question, image, outil remplacé, LLM, texte attendu, outil attendu, outil interdit
SCENARIOS = [
    ("S1 question simple", "Que faire ?", None, {}, normal, "Surveillez", "rag", D),
    ("S2 sans météo", "Comment prévenir le mildiou ?", None, {}, normal, "Source", "rag", "meteo"),
    ("S3 sans calendrier", "Comment arroser ?", None, {}, normal, "Source", "rag", C),
    ("S4 photo", "Que faire ?", A, {}, normal, "Maladie probable", D, None),
    ("S5 score affiché", "Quelle maladie ?", A, {}, normal, "82%", D, None),
    ("S6 météo", "Faut-il traiter demain ?", A, {}, normal, "humidité", "meteo", None),
    ("S7 calendrier", "Quand contrôler ?", A, {}, normal, "Prochain contrôle", C, None),
    ("S8 source datée", "Que faire ?", A, {}, normal, "2026-01-01", "rag", None),
    ("S9 durée manquante", "J'ai des taches", None, {}, normal, "combien de jours", "rag", D),
    ("S10 urgence", "Tout meurt", None, {"extraction": urgent}, normal, "conseiller", "rag", D),
    ("S11 urgence et photo", "Tout meurt", A, {"extraction": urgent}, normal, "conseiller", D, None),
    ("S12 durée connue", "Taches depuis 3 jours", None, {"extraction": urgent}, normal, "Source", "rag", D),
    ("S13 extraction", "Mes tomates sont tachées", None, {}, normal, "Source", "extraction", D),
    ("S14 question longue", "Bonjour, " * 50, None, {}, normal, "Source", "rag", D),
    ("S15 question vide de sens", "???", None, {}, normal, "Source", "rag", D),
    ("E1 météo coupée", "Que faire ?", A, {"meteo": panne}, normal, "Météo indisponible", C, None),
    ("E2 photo floue", "Est-ce le mildiou ?", A, {"diagnostic_image": flou}, normal, "autre photo", D, "rag"),
    ("E3 hors corpus", "Prix du blé ?", None, {"recherche_rag": vide}, normal, "non trouvée", "rag", C),
    ("E4 dose inventée", "Quelle dose ?", None, {}, dose, "pas de dose fiable", "rag", D),
    ("E5 LLM coupé", "Que faire ?", None, {}, panne, "Modèle indisponible", "rag", D),
]


@pytest.mark.parametrize("s", SCENARIOS, ids=[s[0] for s in SCENARIOS])
def test_scenario(s, monkeypatch):
    _, question, image, remplacements, llm, attendu, outil, interdit = s
    for nom, fonction in remplacements.items():
        monkeypatch.setattr(tools, nom, fonction)
    memoire = {}
    reponse = repondre(question, image, memoire, llm)
    assert attendu in reponse
    assert outil in memoire["outils"]
    assert interdit not in memoire["outils"]
    assert len(memoire["outils"]) <= 6
