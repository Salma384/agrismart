from src.app import base


def test_compte_et_historique(tmp_path, monkeypatch):
    monkeypatch.setattr(base, "CHEMIN", str(tmp_path / "t.db"))
    assert base.creer_compte("amal", "secret1")
    assert base.verifier("amal", "secret1") and not base.verifier("amal", "faux00")
    ident = base.sauver("amal", None, [{"role": "user", "texte": "Bonjour"}], {})
    assert base.lister("autre") == [] and base.lister("amal")[0][0] == ident
    base.supprimer("amal", ident)
    assert base.lister("amal") == []
