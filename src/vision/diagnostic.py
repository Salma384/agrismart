"""Diagnostic d'une photo : top 3, signalement de doute (F4) et Grad-CAM (F3).

Calibrer : python src/vision/diagnostic.py calibrer --source /content/pv
Une image : python src/vision/diagnostic.py image photo.jpg
20 images : python src/vision/diagnostic.py doute dossier/
Ajouter --modeles DOSSIER si les modèles ne sont pas dans models/.
"""
import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps

try:  # importé par l'application
    from src.vision.entrainer_pretraine import TAILLE, creer_modele, transformation
except ImportError:  # lancé comme script
    from entrainer_pretraine import TAILLE, creer_modele, transformation

NOMS = {
    "Bacterial_spot": "tache bactérienne",
    "Early_blight": "alternariose",
    "Late_blight": "mildiou",
    "Leaf_Mold": "cladosporiose",
    "Septoria_leaf_spot": "septoriose",
    "Spider_mites Two-spotted_spider_mite": "acariens",
    "Target_Spot": "tache cible",
    "Tomato_Yellow_Leaf_Curl_Virus": "virus des feuilles jaunes en cuillère",
    "Tomato_mosaic_virus": "virus de la mosaïque",
    "healthy": "feuille saine",
}


def ouvrir(chemin):
    return ImageOps.exif_transpose(Image.open(chemin)).convert("RGB")


def nettete(image):
    """Variance du laplacien : faible quand la photo est floue."""
    gris = image.convert("L").resize((TAILLE, TAILLE))
    noyau = ImageFilter.Kernel((3, 3), [0, 1, 0, 1, -4, 1, 0, 1, 0],
                               scale=1, offset=128)
    valeurs = np.asarray(gris.filter(noyau), dtype=float)[1:-1, 1:-1]
    return float(valeurs.var())


@lru_cache(maxsize=1)
def charger(dossier):
    sauvegarde = torch.load(Path(dossier) / "resnet18.pt", map_location="cpu")
    modele = creer_modele(len(sauvegarde["classes"]), pretraine=False)
    modele.load_state_dict(sauvegarde["poids"])
    return modele.eval(), sauvegarde["classes"]


FEUILLE = ["a photo of a plant leaf", "a close-up of a diseased leaf"]
AUTRE = ["a photo of an animal", "a photo of a person", "a photo of a vehicle",
         "a photo of an object", "a photo of a room", "a photo of food",
         "a photo of a landscape", "a screenshot of a computer screen"]
CLIP = "openai/clip-vit-base-patch32"


@lru_cache(maxsize=1)
def charger_clip():
    from transformers import CLIPModel, CLIPProcessor

    return CLIPModel.from_pretrained(CLIP).eval(), CLIPProcessor.from_pretrained(CLIP)


def score_feuille(image):
    """Probabilité (CLIP, sans entraînement) que la photo montre une feuille."""
    modele, preparer = charger_clip()
    entrees = preparer(text=FEUILLE + AUTRE, images=image,
                       return_tensors="pt", padding=True)
    with torch.no_grad():
        probas = modele(**entrees).logits_per_image.softmax(1)[0]
    return float(probas[:len(FEUILLE)].sum())


def carte_gradcam(modele, entree, classe, image):
    """Superpose à l'image les zones qui ont le plus compté pour la classe."""
    garde = {}

    def capturer(module, entrees, sortie):
        garde["activations"] = sortie

    crochet = modele.layer4.register_forward_hook(capturer)
    score = modele(entree)[0, classe]
    crochet.remove()
    gradient = torch.autograd.grad(score, garde["activations"])[0]
    poids = gradient.mean(dim=(2, 3), keepdim=True)
    carte = torch.relu((poids * garde["activations"]).sum(1))[0].detach()
    carte = (carte / (carte.max() + 1e-8)).numpy()
    carte = Image.fromarray((carte * 255).astype(np.uint8))
    force = np.asarray(carte.resize(image.size, Image.BILINEAR), dtype=float) / 255
    force = force[..., None] * 0.6
    rouge = np.array([255, 0, 0], dtype=float)
    melange = np.asarray(image, dtype=float) * (1 - force) + rouge * force
    return Image.fromarray(melange.astype(np.uint8))


def diagnostiquer(chemin, dossier="models", sortie_gradcam=None):
    modele, classes = charger(str(dossier))
    seuils = json.loads((Path(dossier) / "seuils.json").read_text())
    image = ouvrir(chemin)
    entree = transformation(False)(image).unsqueeze(0)
    with torch.no_grad():
        probas = modele(entree).softmax(1)[0]
    scores, indices = probas.topk(3)
    top3 = [{"maladie": NOMS[classes[i].split("___")[1]], "score": float(s)}
            for s, i in zip(scores.tolist(), indices.tolist())]
    raisons = []
    if score_feuille(image) < 0.5:
        raisons.append("pas une feuille")
    if nettete(image) < seuils["nettete"]:
        raisons.append("floue")
    if top3[0]["score"] < seuils["confiance"]:
        raisons.append("peu confiant")
    doute = bool(raisons)
    gradcam = None
    if not doute:
        image.thumbnail((800, 800))
        gradcam = str(sortie_gradcam or Path(chemin).with_suffix(".gradcam.png"))
        carte_gradcam(modele, entree, indices[0].item(), image).save(gradcam)
    return {"top3": top3, "doute": doute, "gradcam": gradcam,
            "raison": ", ".join(raisons)}


def calibrer(source, splits, dossier):
    """Seuils choisis sur la validation, jamais sur le test ni les 20 images.

    Confiance : 1 % des images en dessous. Netteté : valeur qui sépare au mieux
    les images de validation de leurs copies floutées artificiellement.
    """
    modele, _ = charger(str(dossier))
    with open(splits, encoding="utf-8") as f:
        chemins = [Path(source) / l["chemin"]
                   for l in csv.DictReader(f) if l["jeu"] == "val"]
    confiances, nettes, floues = [], [], []
    with torch.no_grad():
        for chemin in chemins:
            image = ouvrir(chemin)
            entree = transformation(False)(image).unsqueeze(0)
            confiances.append(modele(entree).softmax(1).max().item())
            nettes.append(nettete(image))
            floues.append(nettete(image.filter(ImageFilter.GaussianBlur(2))))
    nettes, floues = np.array(nettes), np.array(floues)
    candidats = np.quantile(np.concatenate([nettes, floues]), np.linspace(0, 1, 501))
    seuil_flou = max(candidats, key=lambda t: (nettes >= t).mean() + (floues < t).mean())
    seuils = {"confiance": float(np.quantile(confiances, 0.01)),
              "nettete": float(seuil_flou)}
    (Path(dossier) / "seuils.json").write_text(json.dumps(seuils, indent=2))
    print("Seuils :", seuils)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["calibrer", "image", "doute"])
    p.add_argument("chemin", nargs="?")
    p.add_argument("--source")
    p.add_argument("--splits", default="data/splits.csv")
    p.add_argument("--modeles", default="models")
    args = p.parse_args()

    if args.action == "calibrer":
        calibrer(args.source, args.splits, args.modeles)
    elif args.action == "image":
        print(diagnostiquer(args.chemin, args.modeles))
    else:
        images = sorted(c for c in Path(args.chemin).iterdir()
                        if c.suffix.lower() in (".jpg", ".jpeg", ".png")
                        and ".gradcam" not in c.name)
        signalees = 0
        for chemin in images:
            resultat = diagnostiquer(chemin, args.modeles)
            signalees += resultat["doute"]
            meilleur = resultat["top3"][0]
            print(f"{chemin.name:40} doute={resultat['doute']!s:6} "
                  f"{meilleur['maladie']} {meilleur['score']:.2f} {resultat['raison']}")
        print(f"\nImages signalées : {signalees}/{len(images)}")


if __name__ == "__main__":
    main()
