"""
Étape 3 — Entraîner un petit PointNet pour classer les nuages de points.

PointNet (Qi et al., 2017) en version simplifiée :
    1. Le MÊME petit réseau (MLP) est appliqué à chaque point séparément :
       (x, y, z) -> 64 -> 128 -> 256 valeurs ("caractéristiques" du point).
       On le code avec Conv1d de noyau 1 : c'est exactement un MLP partagé par tous les points.
    2. MAX POOLING sur les 1024 points : pour chaque caractéristique on garde la plus grande valeur.
       -> un seul vecteur de 256 valeurs qui résume toute la pièce.
       Le max ne dépend pas de l'ORDRE des points : c'est l'idée clé de PointNet
       (un nuage de points n'a pas d'ordre, contrairement aux pixels d'une image).
    3. Un classifieur classique (couches denses) : 256 -> 128 -> 4 classes.
    (On n'utilise pas les "T-Net" du PointNet original, pour rester simple.)

Données : data/pointclouds.npz (étape 2). Séparation 80 % train / 20 % test, stratifiée.
Sorties :
    models/pointnet.pt        -> poids du modèle entraîné
    models/split.npz          -> indices train/test (réutilisés à l'étape 4 pour comparer)
    models/train_results.json -> accuracy et matrice de confusion obtenues

Exemples :
    python train.py
    python train.py --epochs 10      # test rapide
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------------------------
# 1) Le modèle
# ---------------------------------------------------------------------------
class PointNet(nn.Module):
    def __init__(self, n_classes=4):
        super().__init__()
        # MLP partagé : appliqué à chaque point (Conv1d noyau 1 = couche dense par point)
        self.features = nn.Sequential(
            nn.Conv1d(3, 64, 1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, 256, 1), nn.BatchNorm1d(256), nn.ReLU(),
        )
        # Classifieur sur le vecteur global
        self.classifier = nn.Sequential(
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Dropout(0.3),                       # éteint 30 % des neurones à l'entraînement
            nn.Linear(128, n_classes),             # une note ("logit") par classe
        )

    def forward(self, x):
        # x : (batch, 1024, 3) -> Conv1d veut (batch, canaux=3, points=1024)
        x = self.features(x.transpose(1, 2))       # (batch, 256, 1024)
        x = torch.max(x, dim=2).values             # max pooling -> (batch, 256)
        return self.classifier(x)                  # (batch, 4)


# ---------------------------------------------------------------------------
# 2) Augmentation des données (seulement pendant l'entraînement)
# ---------------------------------------------------------------------------
def augment(x):
    """Rotation aléatoire autour de l'axe Z + petit bruit sur chaque point.
    Le modèle voit ainsi des pièces un peu différentes à chaque époque : il apprend la forme,
    pas une orientation précise."""
    angle = torch.rand(x.shape[0]) * 2 * torch.pi
    c, s = torch.cos(angle), torch.sin(angle)
    zeros, ones = torch.zeros_like(c), torch.ones_like(c)
    R = torch.stack([torch.stack([c, -s, zeros], 1),
                     torch.stack([s, c, zeros], 1),
                     torch.stack([zeros, zeros, ones], 1)], 1)   # (batch, 3, 3)
    x = x @ R.transpose(1, 2)
    return x + 0.01 * torch.randn_like(x)


def evaluate(model, X, y, batch_size=64):
    """Renvoie les prédictions du modèle sur X (sans augmentation)."""
    model.eval()                                   # désactive dropout, BatchNorm en mode test
    preds = []
    with torch.no_grad():                          # pas de calcul de gradient -> plus rapide
        for i in range(0, len(X), batch_size):
            preds.append(model(X[i:i + batch_size]).argmax(dim=1))
    return torch.cat(preds)


# ---------------------------------------------------------------------------
# 3) Programme principal
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Entraîne un petit PointNet sur CPU.")
    parser.add_argument("--data", default="data/pointclouds.npz")
    parser.add_argument("--out", default="models")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3, help="taux d'apprentissage")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # --- Données ---
    d = np.load(args.data)
    X, y, classes = d["X"], d["y"], [str(c) for c in d["classes"]]
    # stratify=y : chaque classe garde la même proportion dans train et test
    idx_train, idx_test = train_test_split(np.arange(len(y)), test_size=0.2,
                                           stratify=y, random_state=args.seed)
    X_train, y_train = torch.from_numpy(X[idx_train]), torch.from_numpy(y[idx_train])
    X_test, y_test = torch.from_numpy(X[idx_test]), torch.from_numpy(y[idx_test])
    print(f"Train : {len(idx_train)} nuages | Test : {len(idx_test)} nuages")

    # --- Modèle, fonction de perte, optimiseur ---
    model = PointNet(n_classes=len(classes))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"PointNet : {n_params:,} paramètres")
    loss_fn = nn.CrossEntropyLoss()                # perte standard pour la classification
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)

    # --- Boucle d'entraînement ---
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(X_train))        # on mélange les données à chaque époque
        total_loss = 0.0
        for i in range(0, len(perm), args.batch):
            b = perm[i:i + args.batch]
            if len(b) < 2:                         # BatchNorm a besoin d'au moins 2 exemples
                continue
            logits = model(augment(X_train[b]))
            loss = loss_fn(logits, y_train[b])
            optim.zero_grad()                      # remet les gradients à zéro
            loss.backward()                        # calcule les gradients
            optim.step()                           # met à jour les poids
            total_loss += loss.item() * len(b)
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            acc_train = (evaluate(model, X_train, y_train) == y_train).float().mean().item()
            acc_test = (evaluate(model, X_test, y_test) == y_test).float().mean().item()
            print(f"  époque {epoch:3d} | perte {total_loss / len(perm):.4f} | "
                  f"acc train {acc_train:.3f} | acc test {acc_test:.3f}")
    duree = time.time() - t0

    # --- Évaluation finale sur le test ---
    y_pred = evaluate(model, X_test, y_test).numpy()
    acc = float((y_pred == y_test.numpy()).mean())
    cm = confusion_matrix(y_test.numpy(), y_pred, labels=list(range(len(classes))))

    print(f"\nEntraînement : {duree:.1f} s sur CPU")
    print(f"Accuracy test : {acc:.3f} ({(y_pred == y_test.numpy()).sum()}/{len(y_pred)})")
    print("Matrice de confusion (lignes = vraie classe, colonnes = prédiction) :")
    print(" " * 14 + " ".join(f"{c[:8]:>8}" for c in classes))
    for nom, ligne in zip(classes, cm):
        print(f"  {nom:<12}" + " ".join(f"{v:8d}" for v in ligne))

    # --- Sauvegardes ---
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "pointnet.pt")
    np.savez(out / "split.npz", idx_train=idx_train, idx_test=idx_test)
    with open(out / "train_results.json", "w", encoding="utf-8") as f:
        json.dump({"accuracy_test": acc, "n_test": len(y_pred), "epochs": args.epochs,
                   "duree_s": round(duree, 1), "n_params": n_params, "classes": classes,
                   "confusion_matrix": cm.tolist()}, f, indent=2, ensure_ascii=False)
    print(f"Modèle sauvegardé : {out / 'pointnet.pt'}")


if __name__ == "__main__":
    main()
