from src.agent import tools


def test_diagnostic_retourne_trois_classes():
    resultat = tools.diagnostic_image("feuille.jpg")
    assert len(resultat["top3"]) == 3


def test_extraction_contient_les_champs():
    resultat = tools.extraction("Mes tomates ont des taches brunes")
    assert set(resultat) == {"culture", "symptomes", "duree", "urgence"}
