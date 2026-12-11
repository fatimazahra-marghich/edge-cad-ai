# edge-cad-ai — Classer des pièces CAO avec une petite IA, puis l'alléger pour l'Edge

Petit projet complet, de la CAO jusqu'à l'Edge AI :
on **génère automatiquement des pièces CAO**, on les **transforme en nuages de points 3D**,
on **entraîne un petit PointNet** pour reconnaître leur type, puis on **exporte et quantifie le modèle
(ONNX, INT8)** pour qu'il tourne vite sur un petit processeur, et on **mesure le gain**.

Tout tourne sur un PC portable Windows **sans GPU**, en quelques minutes.

![Un nuage de points par classe](examples/nuages_points.png)

## Objectif

Classer automatiquement 4 types de pièces mécaniques simples :

| Label | Classe | Description |
|---|---|---|
| 0 | `cube_perce` | cube traversé par un trou |
| 1 | `cylindre` | cylindre plein |
| 2 | `equerre` | profilé en L |
| 3 | `plaque_trous` | plaque fine avec 2 à 5 trous alignés |

Puis rendre le modèle **léger pour l'Edge** et comparer avant / après :
taille du fichier, temps d'inférence sur CPU, accuracy.

## Les étapes

| Étape | Script | Ce qu'il fait |
|---|---|---|
| 1. Génération CAO | `generate_parts.py` | Crée 150 pièces par classe avec **CadQuery** (CAO paramétrique), dimensions aléatoires, export **STL**. Les paramètres de chaque pièce sont gardés dans `metadata.csv`. trimesh sert de moteur de secours si CadQuery ne s'installe pas. |
| 2. Données 3D | `make_pointclouds.py` | Chaque STL devient un nuage de **1024 points** tirés sur la surface (trimesh), **centré** sur l'origine et **mis à l'échelle** dans une sphère de rayon 1. Le modèle apprend ainsi la forme, pas la taille ni la position. |
| 3. Modèle IA | `train.py` | **PointNet simplifié** en PyTorch (76 164 paramètres), entraîné sur CPU. Séparation stratifiée 80 % train / 20 % test. Augmentation : rotation aléatoire autour de Z et petit bruit. |
| 4a. Edge AI | `export_quantize.py` | Export **ONNX**, puis **quantification INT8 statique** avec ONNX Runtime (calibration sur 100 pièces du train). |
| 4b. Mesures | `benchmark.py` | Compare PyTorch FP32, ONNX FP32 et ONNX INT8 sur les **mêmes 120 pièces de test** : taille, temps par pièce, accuracy. |

### L'idée de PointNet en bref

1. Le **même petit réseau** est appliqué à chaque point : (x, y, z) → 256 caractéristiques.
2. Un **max pooling** sur les 1024 points garde, pour chaque caractéristique, la valeur maximale :
   on obtient un seul vecteur qui résume la pièce. Le maximum **ne dépend pas de l'ordre des points**,
   ce qui convient à un nuage de points (qui n'a pas d'ordre, contrairement aux pixels d'une image).
3. Des couches denses classent ce vecteur dans l'une des 4 classes.

Version simplifiée : sans les sous-réseaux d'alignement (T-Net) du PointNet original.

## Lancer le projet

Prérequis : Windows, **Python 3.11 ou 3.12** (CadQuery n'est pas toujours disponible pour les versions plus récentes).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python generate_parts.py        # 1. 600 pièces STL           -> data/parts/
python make_pointclouds.py      # 2. 600 nuages de points     -> data/pointclouds.npz
python train.py                 # 3. entraînement PointNet    -> models/pointnet.pt
python export_quantize.py       # 4a. ONNX FP32 + INT8        -> models/*.onnx
python benchmark.py             # 4b. comparaison             -> results/benchmark.json
```

Test rapide : `python generate_parts.py --n 10`, `python train.py --epochs 5`.

Les données et les modèles ne sont pas dans le dépôt (voir `.gitignore`) : les scripts les recréent.
Le dossier `examples/` contient une pièce STL par classe (ouvrable avec la Visionneuse 3D de Windows).

## Résultats

Obtenus en lançant le code sur mon PC : **Intel Core i3-10110U (2,1 GHz), 8 Go de RAM, sans GPU, Windows 11**.

### Durée de chaque étape

| Étape | Durée |
|---|---|
| Génération des 600 pièces CAO | 16,9 s |
| Conversion en nuages de points | 15,3 s |
| Entraînement (30 époques, CPU) | 127,1 s |

### Classification (120 pièces de test, 30 par classe)

**Accuracy test : 1,000 (120 / 120).** Matrice de confusion (lignes = vraie classe, colonnes = prédiction) :

| | cube_perce | cylindre | equerre | plaque_trous |
|---|---|---|---|---|
| **cube_perce** | 30 | 0 | 0 | 0 |
| **cylindre** | 0 | 30 | 0 | 0 |
| **equerre** | 0 | 0 | 30 | 0 |
| **plaque_trous** | 0 | 0 | 0 | 30 |

### Edge AI : avant / après quantification

Inférence **une pièce à la fois** (batch = 1), **1 thread CPU**, 10 passages par pièce de test.

| Version | Taille (Mo) | Temps médian / pièce (ms) | Temps moyen / pièce (ms) | Accuracy test |
|---|---|---|---|---|
| PyTorch FP32 | 0,319 | 2,699 | 2,886 | 1,000 (120/120) |
| ONNX FP32 | 0,317 | 1,106 | 1,196 | 1,000 (120/120) |
| **ONNX INT8** | **0,102** | **0,905** | **1,081** | **1,000 (120/120)** |

- **Taille ÷ 3,1** avec INT8 (proche du ÷ 4 théorique : le fichier contient aussi le graphe et les échelles de quantification).
- **Aucune perte d'accuracy** après quantification.
- **Vitesse : le gain varie selon l'exécution.** Sur 4 exécutions du benchmark, le rapport des temps médians
  ONNX FP32 / ONNX INT8 a valu ×1,70, ×1,99, ×1,42 et ×1,22 : INT8 est toujours le plus rapide,
  avec un gain de **×1,2 à ×2**. Le tableau ci-dessus correspond à la dernière exécution (×1,22).
  De même, ONNX Runtime FP32 a été entre ×1,2 et ×2,4 plus rapide que PyTorch selon l'exécution.

## Limites

- **La tâche est facile.** Les 4 formes sont très différentes : 100 % d'accuracy montre que la chaîne
  fonctionne de bout en bout, pas que le modèle saurait distinguer des pièces proches.
- **Données synthétiques.** Pièces parfaites, générées par le même code, sans bruit de scan ni défaut réel.
- **Mesures de vitesse bruitées.** Le modèle est minuscule (~1 ms par pièce) : le coût fixe de chaque appel
  et l'activité de Windows pèsent beaucoup. D'où l'usage de la médiane et la fourchette donnée plus haut.
- **Mesuré sur un PC, pas sur une vraie carte Edge** (Raspberry Pi, Jetson, microcontrôleur…).
- **PointNet simplifié** (sans T-Net), et orientation des pièces peu variée (rotation seulement autour de Z).

## Pistes d'amélioration

- Ajouter des classes **proches** (cylindre percé, plaque sans trous, équerre renforcée) pour rendre la tâche réaliste.
- Rotations 3D complètes et bruit de type scanner pour tester la robustesse.
- Mesurer sur une vraie cible Edge (Raspberry Pi avec ONNX Runtime) et mesurer la mémoire utilisée.
- Comparer avec d'autres méthodes : quantification dynamique, élagage (pruning), TensorFlow Lite.
- Tester sur des pièces CAO réelles (par exemple le jeu de données ABC ou des fichiers STEP industriels).

## Structure du dépôt

```
generate_parts.py      # étape 1 : pièces CAO -> STL
make_pointclouds.py    # étape 2 : STL -> nuages de points
train.py               # étape 3 : PointNet (contient aussi la classe du modèle)
export_quantize.py     # étape 4a : ONNX + INT8
benchmark.py           # étape 4b : comparaison
requirements.txt
examples/              # une pièce STL par classe + image des nuages de points
models/                # split.npz et train_results.json (les .pt / .onnx sont recréés)
results/               # benchmark.json
```

## Outils

Python 3.12 · CadQuery · trimesh · NumPy · PyTorch (CPU) · scikit-learn · ONNX · ONNX Runtime
