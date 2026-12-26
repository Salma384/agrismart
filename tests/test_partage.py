from src.app import base, partage


def test_partage_une_seule_conversation(tmp_path, monkeypatch):
    monkeypatch.setattr(base, "CHEMIN", str(tmp_path / "t.db"))
    jeton = partage.creer("a@b.com", 1, "Taches", [{"role": "user", "texte": "<b>x</b>"}])
    titre, messages = partage.lire(jeton)
    assert titre == "Taches" and "<b>x</b>" not in partage.page(titre, messages)
    partage.arreter("a@b.com", 1)
    assert partage.lire(jeton) is None
