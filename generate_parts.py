"""
Étape 1 — Génération automatique de pièces CAO simples.

On crée 4 classes de pièces avec des dimensions aléatoires :
    0. cube_perce    : un cube avec un trou qui le traverse
    1. cylindre      : un cylindre plein
    2. equerre       : une forme en L
    3. plaque_trous  : une plaque fine avec plusieurs trous alignés

Chaque pièce est exportée en STL (format maillage 3D, lu par trimesh à l'étape 2).
Un fichier CSV garde les paramètres de chaque pièce (utile pour vérifier et expliquer).

Deux "moteurs" possibles :
    - cadquery : vrai outil CAO paramétrique (modèle B-Rep, comme SolidWorks/CATIA)
    - trimesh  : bibliothèque de maillages, plus légère (secours si CadQuery ne s'installe pas)

Exemples :
    python generate_parts.py                 # 150 pièces par classe, moteur auto
    python generate_parts.py --n 20          # test rapide
    python generate_parts.py --backend trimesh
"""

import argparse
import csv
import random
import time
from pathlib import Path

CLASSES = ["cube_perce", "cylindre", "equerre", "plaque_trous"]


# ---------------------------------------------------------------------------
# 1) Tirage aléatoire des dimensions (en mm). Même logique pour les 2 moteurs.
# ---------------------------------------------------------------------------
def random_params(classe, rng):
    if classe == "cube_perce":
        s = rng.uniform(20, 40)                       # côté du cube
        return {"cote": s, "d_trou": rng.uniform(0.3, 0.6) * s}
    if classe == "cylindre":
        return {"rayon": rng.uniform(5, 20), "hauteur": rng.uniform(10, 60)}
    if classe == "equerre":
        return {
            "long_a": rng.uniform(30, 60),            # longueur de la branche horizontale
            "long_b": rng.uniform(30, 60),            # hauteur de la branche verticale
            "epaisseur": rng.uniform(4, 10),
            "largeur": rng.uniform(15, 40),           # profondeur (extrusion)
        }
    if classe == "plaque_trous":
        L = rng.uniform(50, 100)
        return {
            "longueur": L,
            "largeur": rng.uniform(20, 50),
            "epaisseur": rng.uniform(2, 6),
            "nb_trous": rng.randint(2, 5),
            "d_trou": rng.uniform(4, 8),
        }
    raise ValueError(classe)


def hole_positions(p):
    """Positions X des trous de la plaque, répartis régulièrement sur la longueur."""
    n, L = p["nb_trous"], p["longueur"]
    pas = L / (n + 1)
    return [-L / 2 + pas * (i + 1) for i in range(n)]


# ---------------------------------------------------------------------------
# 2) Moteur CadQuery : on décrit la pièce comme en CAO (esquisse, extrusion, perçage)
# ---------------------------------------------------------------------------
def build_cadquery(classe, p):
    import cadquery as cq

    if classe == "cube_perce":
        s = p["cote"]
        # box() crée le cube centré ; hole() perce à travers toute la pièce
        return cq.Workplane("XY").box(s, s, s).faces(">Z").workplane().hole(p["d_trou"])
    if classe == "cylindre":
        return cq.Workplane("XY").circle(p["rayon"]).extrude(p["hauteur"])
    if classe == "equerre":
        a, b, t = p["long_a"], p["long_b"], p["epaisseur"]
        # On dessine le profil en L dans le plan XZ, puis on l'extrude
        profil = [(0, 0), (a, 0), (a, t), (t, t), (t, b), (0, b)]
        return cq.Workplane("XZ").polyline(profil).close().extrude(p["largeur"])
    if classe == "plaque_trous":
        trous = [(x, 0) for x in hole_positions(p)]
        return (cq.Workplane("XY")
                .box(p["longueur"], p["largeur"], p["epaisseur"])
                .faces(">Z").workplane()
                .pushPoints(trous).hole(p["d_trou"]))
    raise ValueError(classe)


def export_cadquery(shape, path):
    import cadquery as cq
    # tolerance : finesse du maillage STL (plus petit = plus de triangles)
    cq.exporters.export(shape, str(path), tolerance=0.1, angularTolerance=0.2)


# ---------------------------------------------------------------------------
# 3) Moteur trimesh : on assemble des maillages et on fait des opérations booléennes
#    (différence = percer, union = coller). Le moteur booléen est manifold3d.
# ---------------------------------------------------------------------------
def build_trimesh(classe, p):
    import trimesh
    from trimesh.creation import box, cylinder

    if classe == "cube_perce":
        s = p["cote"]
        trou = cylinder(radius=p["d_trou"] / 2, height=s * 1.5, sections=48)
        return box(extents=[s, s, s]).difference(trou, engine="manifold")
    if classe == "cylindre":
        return cylinder(radius=p["rayon"], height=p["hauteur"], sections=64)
    if classe == "equerre":
        a, b, t, w = p["long_a"], p["long_b"], p["epaisseur"], p["largeur"]
        base = box(extents=[a, w, t])
        base.apply_translation([a / 2, 0, t / 2])
        mur = box(extents=[t, w, b])
        mur.apply_translation([t / 2, 0, b / 2])
        return base.union(mur, engine="manifold")
    if classe == "plaque_trous":
        plaque = box(extents=[p["longueur"], p["largeur"], p["epaisseur"]])
        trous = []
        for x in hole_positions(p):
            c = cylinder(radius=p["d_trou"] / 2, height=p["epaisseur"] * 3, sections=32)
            c.apply_translation([x, 0, 0])
            trous.append(c)
        return plaque.difference(trimesh.util.concatenate(trous), engine="manifold")
    raise ValueError(classe)


def export_trimesh(mesh, path):
    mesh.export(str(path))


# ---------------------------------------------------------------------------
# 4) Choix du moteur
# ---------------------------------------------------------------------------
def choose_backend(name):
    if name in ("auto", "cadquery"):
        try:
            import cadquery  # noqa: F401
            return "cadquery"
        except ImportError:
            if name == "cadquery":
                raise SystemExit("CadQuery n'est pas installé. Essayez --backend trimesh.")
            print("CadQuery introuvable -> utilisation de trimesh.")
    return "trimesh"


# ---------------------------------------------------------------------------
# 5) Programme principal
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Génère des pièces CAO simples en STL.")
    parser.add_argument("--n", type=int, default=150, help="nombre de pièces par classe")
    parser.add_argument("--out", default="data/parts", help="dossier de sortie")
    parser.add_argument("--backend", choices=["auto", "cadquery", "trimesh"], default="auto")
    parser.add_argument("--seed", type=int, default=42, help="graine aléatoire (reproductible)")
    args = parser.parse_args()

    backend = choose_backend(args.backend)
    build = build_cadquery if backend == "cadquery" else build_trimesh
    export = export_cadquery if backend == "cadquery" else export_trimesh
    print(f"Moteur : {backend} | {args.n} pièces x {len(CLASSES)} classes")

    rng = random.Random(args.seed)
    out = Path(args.out)
    rows = []
    t0 = time.time()

    for label, classe in enumerate(CLASSES):
        dossier = out / classe
        dossier.mkdir(parents=True, exist_ok=True)
        for i in range(args.n):
            p = random_params(classe, rng)
            fichier = dossier / f"{classe}_{i:04d}.stl"
            export(build(classe, p), fichier)
            # on garde les paramètres arrondis dans le CSV
            rows.append({"fichier": fichier.as_posix(), "classe": classe, "label": label,
                         "params": {k: round(v, 2) for k, v in p.items()}})
        print(f"  {classe:<13} : {args.n} fichiers -> {dossier}")

    with open(out / "metadata.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["fichier", "classe", "label", "params"])
        w.writeheader()
        w.writerows(rows)

    print(f"Terminé : {len(rows)} pièces en {time.time() - t0:.1f} s. "
          f"Métadonnées : {out / 'metadata.csv'}")


if __name__ == "__main__":
    main()
