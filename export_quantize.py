"""
Étape 4a — Rendre le modèle léger pour l'Edge : export ONNX puis quantification INT8.

1. Export ONNX (FP32)
   ONNX est un format standard : le modèle devient un fichier indépendant de PyTorch.
   On peut ensuite l'exécuter avec ONNX Runtime, un moteur léger qui tourne sur PC, Raspberry Pi,
   téléphone, carte industrielle... sans installer PyTorch (plusieurs centaines de Mo).

2. Quantification INT8 (statique)
   Les poids du modèle sont des nombres à virgule sur 32 bits (FP32).
   On les remplace par des entiers sur 8 bits (INT8) : 4 fois moins de mémoire par poids,
   et des calculs entiers souvent plus rapides sur CPU.
   "Statique" : on fait passer quelques exemples (calibration) dans le modèle pour mesurer
   la plage de valeurs de chaque couche, puis on choisit l'échelle de conversion vers INT8.
   Les exemples de calibration viennent du TRAIN (jamais du test, pour rester honnête).

Sorties :
    models/pointnet_fp32.onnx
    models/pointnet_int8.onnx

Exemple :
    python export_quantize.py
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

from train import PointNet


class Calibration(CalibrationDataReader):
    """Donne les exemples de calibration, un par un, au quantificateur."""

    def __init__(self, X, input_name):
        self.items = iter([{input_name: X[i:i + 1]} for i in range(len(X))])

    def get_next(self):
        return next(self.items, None)               # None = plus d'exemples


def main():
    parser = argparse.ArgumentParser(description="Export ONNX + quantification INT8.")
    parser.add_argument("--data", default="data/pointclouds.npz")
    parser.add_argument("--models", default="models")
    parser.add_argument("--n-calib", type=int, default=100, help="nb d'exemples de calibration")
    args = parser.parse_args()

    models = Path(args.models)
    fp32_path = models / "pointnet_fp32.onnx"
    prep_path = models / "pointnet_fp32_prep.onnx"   # fichier intermédiaire, supprimé à la fin
    int8_path = models / "pointnet_int8.onnx"

    # --- 1) Charger le modèle PyTorch entraîné ---
    d = np.load(args.data)
    model = PointNet(n_classes=len(d["classes"]))
    model.load_state_dict(torch.load(models / "pointnet.pt"))
    model.eval()                                     # mode inférence (BatchNorm figée, pas de dropout)

    # --- 2) Export ONNX ---
    exemple = torch.zeros(1, d["X"].shape[1], 3)     # un nuage factice pour tracer le modèle
    torch.onnx.export(
        model, (exemple,), str(fp32_path),
        input_names=["points"], output_names=["logits"],
        dynamic_shapes={"x": {0: torch.export.Dim("batch")}},   # taille de batch libre
        dynamo=True, external_data=False,            # un seul fichier .onnx
    )
    print(f"Export ONNX FP32 : {fp32_path}")

    # --- 3) Préparation (simplifie le graphe et calcule les formes) puis quantification ---
    quant_pre_process(str(fp32_path), str(prep_path))
    idx_train = np.load(models / "split.npz")["idx_train"]
    rng = np.random.default_rng(0)
    calib = d["X"][rng.choice(idx_train, args.n_calib, replace=False)]

    quantize_static(
        str(prep_path), str(int8_path),
        Calibration(calib, "points"),
        quant_format=QuantFormat.QDQ,                # format standard (Quantize/DeQuantize)
        weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8,
        per_channel=True,                            # une échelle par filtre : plus précis
    )
    prep_path.unlink()
    print(f"Quantification INT8 : {int8_path} ({args.n_calib} exemples de calibration)")

    for p in (models / "pointnet.pt", fp32_path, int8_path):
        print(f"  {p.name:<22} {p.stat().st_size / 1e6:.3f} Mo")


if __name__ == "__main__":
    main()
