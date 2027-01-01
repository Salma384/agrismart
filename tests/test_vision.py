"""Tests de la vision : sans modèle entraîné ni GPU."""
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFilter

from src.vision import diagnostic
from src.vision.preparer_donnees import decouper


def damier():
    image = Image.new("RGB", (224, 224), "white")
    dessin = ImageDraw.Draw(image)
    for x in range(0, 224, 16):
        for y in range(0, 224, 16):
            if (x + y) % 32 == 0:
                dessin.rectangle([x, y, x + 15, y + 15], fill="black")
    return image


def test_une_photo_floue_est_moins_nette():
    floue = damier().filter(ImageFilter.GaussianBlur(3))
    assert diagnostic.nettete(floue) < diagnostic.nettete(damier())


def test_une_feuille_reste_dans_un_seul_jeu():
    images = [(Path(f"{g}_{i}.jpg"), "classe", f"feuille{g}")
              for g in range(40) for i in range(3)]
    jeux = {}
    for _, _, groupe, jeu in decouper(images):
        jeux.setdefault(groupe, set()).add(jeu)
    assert all(len(j) == 1 for j in jeux.values())


def test_confiance_faible_signale_le_doute(tmp_path, monkeypatch):
    classes = ["Tomato___Early_blight", "Tomato___Late_blight", "Tomato___healthy"]
    faux_modele = lambda entree: torch.zeros(1, 3)  # aucune classe ne ressort
    monkeypatch.setattr(diagnostic, "charger", lambda dossier: (faux_modele, classes))
    monkeypatch.setattr(diagnostic, "score_feuille", lambda image: 0.9)
    (tmp_path / "seuils.json").write_text(json.dumps({"confiance": 0.8, "nettete": 0}))
    damier().save(tmp_path / "photo.jpg")

    resultat = diagnostic.diagnostiquer(tmp_path / "photo.jpg", tmp_path)

    assert resultat["doute"] and resultat["gradcam"] is None
    assert len(resultat["top3"]) == 3
