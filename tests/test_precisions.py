from src.agent import tools
from src.agent.agent import CONSEILLER, repondre


def test_symptome_manquant(monkeypatch):
    monkeypatch.setattr(tools, "extraction", lambda m: {
        "culture": "tomate", "symptomes": [], "duree": None, "urgence": "faible"})
    assert "Quels symptômes" in repondre("Un problème", None, {}, lambda i: "Ok.")


def test_contact_si_doute_persistant(monkeypatch):
    monkeypatch.setattr(tools, "diagnostic_image", lambda i: {"top3": [], "doute": True})
    memoire = {}
    repondre("?", "a.jpg", memoire, lambda i: "Ok.")
    assert CONSEILLER in repondre("?", "b.jpg", memoire, lambda i: "Ok.")


def test_historique_transmis_au_modele():
    memoire, invites = {}, []

    def llm(invite):
        invites.append(invite)
        return "Ok."

    repondre("Mes feuilles jaunissent", None, memoire, llm)
    repondre("Et demain ?", None, memoire, llm)
    assert "Mes feuilles jaunissent" in invites[1]


def test_dose_absente_sans_appel_au_modele():
    reponse = repondre("Quelle dose de pesticide ?", None, {}, lambda i: "N'en utilisez pas.")
    assert "Information non trouvée" in reponse and "N'en utilisez pas" not in reponse
    assert CONSEILLER in reponse
