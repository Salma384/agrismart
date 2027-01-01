"""Les tests de l'agent utilisent un faux diagnostic : ni modèle ni GPU requis."""
import pytest

from src.agent import tools


def faux_diagnostic(chemin_image):
    return {
        "top3": [
            {"maladie": "mildiou", "score": 0.82},
            {"maladie": "alternariose", "score": 0.11},
            {"maladie": "septoriose", "score": 0.04},
        ],
        "doute": False,
        "gradcam": None,
    }


@pytest.fixture(autouse=True)
def diagnostic_simule(monkeypatch):
    monkeypatch.setattr(tools, "diagnostic_image", faux_diagnostic)
