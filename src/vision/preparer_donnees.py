"""Exploration et découpage de PlantVillage (tomate) sans fuite de données.

Usage : python src/vision/preparer_donnees.py --source PlantVillage-Dataset
"""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

GRAINE = 42


def cle_feuille(chemin):
    """Nom utilisé dans leaf-map.json : fin du nom de fichier, en minuscules."""
    return chemin.name.split("___")[-1].rsplit(".", 1)[0].strip().lower()


def lister(source):
    """Retourne [(chemin, classe, groupe)] en retirant les copies exactes."""
    source = Path(source)
    carte = json.loads((source / "leaf-map.json").read_text())
    images, vues, copies, sans_info = [], set(), 0, 0
    for dossier in sorted((source / "raw" / "color").glob("Tomato*")):
        classe = dossier.name
        for chemin in sorted(dossier.iterdir()):
            empreinte = hashlib.md5(chemin.read_bytes()).hexdigest()
            if empreinte in vues:
                copies += 1
                continue
            vues.add(empreinte)
            feuilles = [f for f in carte.get(cle_feuille(chemin), [])
                        if f.startswith(classe + ":::")]
            if feuilles:
                groupe = feuilles[0]
            else:
                groupe = f"{classe}:::seule:::{chemin.name}"
                sans_info += 1
            images.append((chemin, classe, groupe))
    print(f"Copies exactes retirées : {copies}")
    print(f"Images sans information de feuille : {sans_info}")
    return images


def decouper(images, graine=GRAINE):
    """70 % train, 15 % val, 15 % test par classe, une feuille dans un seul jeu."""
    alea = random.Random(graine)
    par_classe = defaultdict(lambda: defaultdict(list))
    for chemin, classe, groupe in images:
        par_classe[classe][groupe].append(chemin)
    lignes = []
    for classe, groupes in sorted(par_classe.items()):
        cles = sorted(groupes)
        alea.shuffle(cles)
        total = sum(len(v) for v in groupes.values())
        deja = 0
        for cle in cles:
            jeu = "train" if deja < 0.70 * total else "val" if deja < 0.85 * total else "test"
            deja += len(groupes[cle])
            lignes += [(c, classe, cle, jeu) for c in groupes[cle]]
    return lignes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--sortie", default="data/splits.csv")
    args = parser.parse_args()

    lignes = decouper(lister(args.source))

    jeux = defaultdict(set)
    for _, _, groupe, jeu in lignes:
        jeux[groupe].add(jeu)
    assert all(len(j) == 1 for j in jeux.values()), "Fuite : feuille dans 2 jeux"

    sortie = Path(args.sortie)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    with sortie.open("w", newline="", encoding="utf-8") as f:
        ecrivain = csv.writer(f)
        ecrivain.writerow(["chemin", "classe", "groupe", "jeu"])
        for chemin, classe, groupe, jeu in lignes:
            relatif = chemin.relative_to(args.source).as_posix()
            ecrivain.writerow([relatif, classe, groupe, jeu])

    compte = Counter((classe, jeu) for _, classe, _, jeu in lignes)
    print(f"\n{'classe':55}{'train':>7}{'val':>6}{'test':>6}")
    for classe in sorted({l[1] for l in lignes}):
        print(f"{classe:55}" + "".join(
            f"{compte[classe, j]:>{n}}" for j, n in (("train", 7), ("val", 6), ("test", 6))))
    print(f"\nTotal : {len(lignes)} images -> {sortie}")


if __name__ == "__main__":
    main()
