"""ResNet18 pré-entraîné sur ImageNet, affiné sur PlantVillage (tomate).

Entraînement : python src/vision/entrainer_pretraine.py --source /content/pv
Test final   : ajouter --test
"""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models
from torchvision import transforms as T

try:  # importé par l’application
    from src.vision.entrainer_cnn import GRAINE, Feuilles, predire
except ImportError:  # lancé comme script
    from entrainer_cnn import GRAINE, Feuilles, predire

TAILLE = 224
MOYENNE, ECART = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def creer_modele(nb_classes, pretraine=True):
    poids = models.ResNet18_Weights.DEFAULT if pretraine else None
    modele = models.resnet18(weights=poids)
    modele.fc = nn.Linear(modele.fc.in_features, nb_classes)
    return modele


def transformation(train):
    ajouts = [T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
              T.RandomRotation(20), T.ColorJitter(0.3, 0.3, 0.2)] if train else []
    return T.Compose([T.Resize((TAILLE, TAILLE)), *ajouts, T.ToTensor(),
                      T.Normalize(MOYENNE, ECART)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--splits", default="data/splits.csv")
    p.add_argument("--sortie", default="models")
    p.add_argument("--epoques", type=int, default=8)
    p.add_argument("--test", action="store_true")
    args = p.parse_args()

    random.seed(GRAINE)
    np.random.seed(GRAINE)
    torch.manual_seed(GRAINE)
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    print("Appareil :", appareil)

    with open(args.splits, encoding="utf-8") as f:
        lignes = list(csv.DictReader(f))
    classes = sorted({l["classe"] for l in lignes})
    jeux = {j: [l for l in lignes if l["jeu"] == j] for j in ("train", "val", "test")}

    def charger(jeu, train=False):
        donnees = Feuilles(jeux[jeu], args.source, classes)
        donnees.transfo = transformation(train)
        return DataLoader(donnees, batch_size=64, shuffle=train, num_workers=2)

    sortie = Path(args.sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    fichier = sortie / "resnet18.pt"

    if args.test:
        modele = creer_modele(len(classes), pretraine=False)
        modele.load_state_dict(torch.load(fichier, map_location="cpu")["poids"])
        vrais, predits = predire(modele.to(appareil), charger("test"), appareil)
        rapport = classification_report(
            vrais, predits, labels=range(len(classes)),
            target_names=classes, digits=3, zero_division=0)
        print(rapport)
        (sortie / "resnet18_test.txt").write_text(rapport)
        return

    modele = creer_modele(len(classes)).to(appareil)
    train, val = charger("train", True), charger("val")
    effectifs = [sum(l["classe"] == c for l in jeux["train"]) for c in classes]
    poids = torch.tensor([len(jeux["train"]) / (len(classes) * max(n, 1))
                          for n in effectifs], dtype=torch.float, device=appareil)
    perte = nn.CrossEntropyLoss(weight=poids)
    optim = torch.optim.AdamW(modele.parameters(), lr=1e-4, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(optim, args.epoques)

    meilleur, historique = -1.0, []
    for epoque in range(1, args.epoques + 1):
        modele.train()
        total = 0.0
        for images, etiquettes in train:
            optim.zero_grad()
            valeur = perte(modele(images.to(appareil)), etiquettes.to(appareil))
            valeur.backward()
            optim.step()
            total += valeur.item() * len(etiquettes)
        plan.step()
        vrais, predits = predire(modele, val, appareil)
        f1 = f1_score(vrais, predits, average="macro", zero_division=0)
        perte_moyenne = total / len(jeux["train"])
        historique.append({"epoque": epoque, "perte": perte_moyenne, "f1_val": f1})
        print(f"Époque {epoque} | perte {perte_moyenne:.4f} | F1 val {f1:.4f}")
        if f1 > meilleur:
            meilleur = f1
            torch.save({"poids": modele.state_dict(), "classes": classes,
                        "taille": TAILLE}, fichier)
        (sortie / "resnet18_historique.json").write_text(
            json.dumps(historique, indent=2))
    print(f"Meilleur F1 val : {meilleur:.4f} -> {fichier}")


if __name__ == "__main__":
    main()
