"""CNN from scratch sur PlantVillage (tomate).

Entraînement : python src/vision/entrainer_cnn.py --source /content/pv
Test final   : ajouter --test (une seule fois, quand les réglages sont finis)
"""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import classification_report, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

GRAINE = 42
TAILLE = 128


def bloc(entree, sortie):
    return nn.Sequential(
        nn.Conv2d(entree, sortie, 3, padding=1, bias=False),
        nn.BatchNorm2d(sortie),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class CNN(nn.Module):
    def __init__(self, nb_classes):
        super().__init__()
        self.extraction = nn.Sequential(
            bloc(3, 32), bloc(32, 64), bloc(64, 128), bloc(128, 256))
        self.tete = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(0.3), nn.Linear(256, nb_classes))

    def forward(self, x):
        return self.tete(self.extraction(x))


class Feuilles(Dataset):
    def __init__(self, lignes, source, classes, augmenter=False):
        self.lignes, self.source, self.classes = lignes, Path(source), classes
        ajouts = [T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                  T.RandomRotation(20), T.ColorJitter(0.3, 0.3, 0.2)] if augmenter else []
        self.transfo = T.Compose(
            [T.Resize((TAILLE, TAILLE)), *ajouts, T.ToTensor(),
             T.Normalize([0.5] * 3, [0.5] * 3)])

    def __len__(self):
        return len(self.lignes)

    def __getitem__(self, i):
        ligne = self.lignes[i]
        image = Image.open(self.source / ligne["chemin"]).convert("RGB")
        return self.transfo(image), self.classes.index(ligne["classe"])


def predire(modele, chargeur, appareil):
    modele.eval()
    vrais, predits = [], []
    with torch.no_grad():
        for images, etiquettes in chargeur:
            predits += modele(images.to(appareil)).argmax(1).cpu().tolist()
            vrais += etiquettes.tolist()
    return vrais, predits


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--splits", default="data/splits.csv")
    p.add_argument("--sortie", default="models")
    p.add_argument("--epoques", type=int, default=20)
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
        return DataLoader(Feuilles(jeux[jeu], args.source, classes, train),
                          batch_size=64, shuffle=train, num_workers=2)

    sortie = Path(args.sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    fichier = sortie / "cnn_scratch.pt"
    modele = CNN(len(classes)).to(appareil)

    if args.test:
        modele.load_state_dict(
            torch.load(fichier, map_location=appareil)["poids"])
        vrais, predits = predire(modele, charger("test"), appareil)
        rapport = classification_report(
            vrais, predits, labels=range(len(classes)),
            target_names=classes, digits=3, zero_division=0)
        print(rapport)
        (sortie / "cnn_test.txt").write_text(rapport)
        return

    train, val = charger("train", True), charger("val")
    # Poids plus forts pour les classes rares
    effectifs = [sum(l["classe"] == c for l in jeux["train"]) for c in classes]
    poids = torch.tensor([len(jeux["train"]) / (len(classes) * max(n, 1))
                          for n in effectifs], dtype=torch.float, device=appareil)
    perte = nn.CrossEntropyLoss(weight=poids)
    optim = torch.optim.AdamW(modele.parameters(), lr=1e-3, weight_decay=1e-4)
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
        print(f"Époque {epoque:2d} | perte {perte_moyenne:.4f} | F1 val {f1:.4f}")
        if f1 > meilleur:
            meilleur = f1
            torch.save({"poids": modele.state_dict(), "classes": classes,
                        "taille": TAILLE}, fichier)
        (sortie / "cnn_historique.json").write_text(json.dumps(historique, indent=2))
    print(f"Meilleur F1 val : {meilleur:.4f} -> {fichier}")


if __name__ == "__main__":
    main()
