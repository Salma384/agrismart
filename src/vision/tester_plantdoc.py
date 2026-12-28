"""Test externe des deux modèles sur PlantDoc (jamais utilisé à l'entraînement).

Usage : python src/vision/tester_plantdoc.py --source /content/plantdoc \
            --modeles /content/drive/MyDrive/agrismart
"""
import argparse
from collections import Counter
from pathlib import Path

import torch
from PIL import ImageFile
from sklearn.metrics import accuracy_score, classification_report
from torch.utils.data import DataLoader

from entrainer_cnn import CNN, Feuilles, predire
from entrainer_pretraine import creer_modele, transformation

ImageFile.LOAD_TRUNCATED_IMAGES = True

# Dossier PlantDoc -> classe PlantVillage (Target_Spot est absent de PlantDoc)
CORRESPONDANCE = {
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf":
        "Tomato___Spider_mites Two-spotted_spider_mite",
}


def lister(source):
    lignes = []
    for partie in ("train", "test"):
        for dossier, classe in CORRESPONDANCE.items():
            for chemin in sorted((Path(source) / partie / dossier).glob("*")):
                lignes.append({"chemin": chemin.relative_to(source).as_posix(),
                               "classe": classe})
    return lignes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--modeles", default="models")
    args = p.parse_args()

    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    lignes = lister(args.source)
    print("Images PlantDoc :", len(lignes))
    print(dict(Counter(l["classe"] for l in lignes)))

    dossier = Path(args.modeles)
    for nom in ("cnn_scratch", "resnet18"):
        sauvegarde = torch.load(dossier / f"{nom}.pt", map_location="cpu")
        classes = sauvegarde["classes"]
        donnees = Feuilles(lignes, args.source, classes)
        if nom == "resnet18":
            modele = creer_modele(len(classes), pretraine=False)
            donnees.transfo = transformation(False)
        else:
            modele = CNN(len(classes))
        modele.load_state_dict(sauvegarde["poids"])
        vrais, predits = predire(modele.to(appareil),
                                 DataLoader(donnees, batch_size=32), appareil)
        presentes = sorted(set(vrais))
        rapport = f"Exactitude : {accuracy_score(vrais, predits):.3f}\n"
        rapport += classification_report(
            vrais, predits, labels=presentes,
            target_names=[classes[i] for i in presentes],
            digits=3, zero_division=0)
        print(f"\n===== {nom} =====\n{rapport}")
        (dossier / f"{nom}_plantdoc.txt").write_text(rapport)


if __name__ == "__main__":
    main()
