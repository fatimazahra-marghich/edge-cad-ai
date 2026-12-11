"""
Étape 2 — Transformer chaque pièce STL en nuage de points.

Pourquoi ? Un réseau de neurones ne lit pas un fichier STL directement.
Le nombre de triangles change d'une pièce à l'autre (20 pour une équerre, 1300 pour une plaque).
On veut une entrée de taille FIXE : 1024 points (x, y, z) pris sur la surface de la pièce.

Pour chaque pièce :
    1. on charge le maillage STL avec trimesh
    2. on tire 1024 points au hasard sur sa surface
       (les grandes faces reçoivent plus de points que les petites)
    3. on CENTRE le nuage : on soustrait le point moyen -> le nuage est autour de (0, 0, 0)
    4. on MET À L'ÉCHELLE : on divise par la distance du point le plus éloigné
       -> tous les points sont dans une sphère de rayon 1

Résultat : un seul fichier data/pointclouds.npz qui contient
    X       : tableau (nb_pièces, 1024, 3) en float32  -> les nuages
    y       : tableau (nb_pièces,)                     -> le numéro de classe (0 à 3)
    classes : les noms des 4 classes
    fichiers: le chemin du STL d'origine de chaque nuage

Exemples :
    python make_pointclouds.py
    python make_pointclouds.py --points 512
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import trimesh

CLASSES = ["cube_perce", "cylindre", "equerre", "plaque_trous"]


def stl_to_points(path, n_points, seed):
    """Charge un STL et renvoie un nuage (n_points, 3) centré et mis à l'échelle."""
    mesh = trimesh.load(path, force="mesh")

    # Tirage des points sur la surface (proportionnel à l'aire des triangles)
    points, _ = trimesh.sample.sample_surface(mesh, n_points, seed=seed)

    # Centrage : le centre du nuage devient l'origine
    points = points - points.mean(axis=0)

    # Mise à l'échelle : le point le plus loin est à distance 1
    points = points / np.linalg.norm(points, axis=1).max()

    return points.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="Convertit les STL en nuages de points.")
    parser.add_argument("--parts", default="data/parts", help="dossier des STL (étape 1)")
    parser.add_argument("--out", default="data/pointclouds.npz", help="fichier de sortie")
    parser.add_argument("--points", type=int, default=1024, help="nombre de points par pièce")
    parser.add_argument("--seed", type=int, default=42, help="graine aléatoire (reproductible)")
    args = parser.parse_args()

    # La liste des pièces et leurs classes vient du CSV écrit à l'étape 1
    with open(Path(args.parts) / "metadata.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"{len(rows)} pièces à convertir en nuages de {args.points} points")

    X = np.zeros((len(rows), args.points, 3), dtype=np.float32)
    y = np.zeros(len(rows), dtype=np.int64)
    t0 = time.time()

    for i, row in enumerate(rows):
        # graine différente pour chaque pièce, mais le résultat reste reproductible
        X[i] = stl_to_points(row["fichier"], args.points, seed=args.seed + i)
        y[i] = int(row["label"])

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, X=X, y=y, classes=np.array(CLASSES),
                        fichiers=np.array([r["fichier"] for r in rows]))

    # Petites vérifications affichées à l'écran
    print(f"Terminé en {time.time() - t0:.1f} s -> {args.out}")
    print(f"  X : {X.shape} ({X.dtype}) | y : {y.shape}")
    for label, nom in enumerate(CLASSES):
        print(f"  classe {label} {nom:<13} : {(y == label).sum()} nuages")
    rayon = np.linalg.norm(X, axis=2).max(axis=1)        # distance max de chaque nuage
    centre = np.abs(X.mean(axis=1)).max()                 # écart max du centre à l'origine
    print(f"  rayon max par nuage : min={rayon.min():.3f} max={rayon.max():.3f} (attendu 1.000)")
    print(f"  centre le plus éloigné de l'origine : {centre:.2e} (attendu ~0)")


if __name__ == "__main__":
    main()
