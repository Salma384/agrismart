from src.agent import tools
from src.agent.agent import repondre


def faux_llm(invite):
    return "Surveillez les feuilles."


def test_sans_photo_pas_de_diagnostic():
    memoire = {}
    repondre("Que faire ?", None, memoire, faux_llm)
    assert "diagnostic" not in memoire["outils"]


def test_avec_photo_enchaine_les_outils():
    memoire = {}
    repondre("Que faire ?", "a.jpg", memoire, faux_llm)
    assert {"diagnostic", "rag", "meteo"} <= set(memoire["outils"])
    assert len(memoire["outils"]) <= 6


def test_panne_meteo(monkeypatch):
    def panne(ville):
        raise ConnectionError

    monkeypatch.setattr(tools, "meteo", panne)
    assert "Météo indisponible" in repondre("Que faire ?", "a.jpg", {}, faux_llm)


def test_dose_inventee_bloquee():
    reponse = repondre("Quelle dose ?", None, {}, lambda invite: "Mettez 5 ml/L.")
    assert "5 ml" not in reponse
