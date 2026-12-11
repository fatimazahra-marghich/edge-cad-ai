"""
Étape 4b — Comparer les 3 versions du modèle sur les MÊMES 120 pièces de test.

    1. PyTorch FP32   : le modèle d'origine (référence)
    2. ONNX FP32      : même modèle, exécuté par ONNX Runtime
    3. ONNX INT8      : modèle quantifié, exécuté par ONNX Runtime

Mesures :
    - taille du fichier (Mo)
    - temps d'inférence moyen pour UNE pièce (batch = 1, comme sur un appareil Edge
      qui reçoit les pièces une par une), en millisecondes
    - accuracy sur le test

Pour un chronométrage juste :
    - "échauffement" : quelques passages non mesurés (le 1er appel est toujours plus lent)
    - chaque pièce est passée plusieurs fois (--repeat) et on fait la moyenne
    - 1 seul thread CPU par défaut : proche d'un petit processeur embarqué, et des mesures
      plus stables. On peut tester avec --threads 4.

Sortie : results/benchmark.json + un tableau Markdown à copier dans le README.

Exemples :
    python benchmark.py
    python benchmark.py --threads 4
"""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from train import PointNet


def chrono(predict, X, repeat, warmup=10):
    """Temps moyen (ms) pour prédire une pièce, en passant chaque pièce `repeat` fois."""
    for i in range(warmup):
        predict(X[i % len(X)][None])                # [None] ajoute la dimension batch = 1
    temps = []
    for _ in range(repeat):
        for x in X:
            t = time.perf_counter()
            predict(x[None])
            temps.append(time.perf_counter() - t)
    temps = np.array(temps) * 1000
    return temps.mean(), np.median(temps)


def main():
    parser = argparse.ArgumentParser(description="Benchmark PyTorch / ONNX FP32 / ONNX INT8.")
    parser.add_argument("--data", default="data/pointclouds.npz")
    parser.add_argument("--models", default="models")
    parser.add_argument("--out", default="results/benchmark.json")
    parser.add_argument("--repeat", type=int, default=10, help="passages par pièce")
    parser.add_argument("--threads", type=int, default=1, help="threads CPU")
    args = parser.parse_args()

    models = Path(args.models)
    d = np.load(args.data)
    idx_test = np.load(models / "split.npz")["idx_test"]
    X, y = d["X"][idx_test], d["y"][idx_test]
    print(f"{len(y)} pièces de test | {args.threads} thread(s) | {args.repeat} passages par pièce")

    # --- Les 3 façons de prédire ---
    torch.set_num_threads(args.threads)
    model = PointNet(n_classes=len(d["classes"]))
    model.load_state_dict(torch.load(models / "pointnet.pt"))
    model.eval()

    def predict_torch(x):
        with torch.no_grad():
            return model(torch.from_numpy(x)).numpy()

    def onnx_predictor(path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = args.threads
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        return lambda x: sess.run(None, {"points": x})[0]

    versions = [
        ("PyTorch FP32", models / "pointnet.pt", predict_torch),
        ("ONNX FP32", models / "pointnet_fp32.onnx", onnx_predictor(models / "pointnet_fp32.onnx")),
        ("ONNX INT8", models / "pointnet_int8.onnx", onnx_predictor(models / "pointnet_int8.onnx")),
    ]

    # --- Mesures ---
    resultats = []
    for nom, fichier, predict in versions:
        y_pred = np.array([predict(x[None]).argmax() for x in X])
        moyenne, mediane = chrono(predict, X, args.repeat)
        r = {"version": nom, "taille_mo": round(fichier.stat().st_size / 1e6, 3),
             "temps_moyen_ms": round(float(moyenne), 3), "temps_median_ms": round(float(mediane), 3),
             "accuracy": round(float((y_pred == y).mean()), 4),
             "correct": int((y_pred == y).sum()), "n_test": len(y)}
        resultats.append(r)
        print(f"  {nom:<13} taille {r['taille_mo']:.3f} Mo | {r['temps_moyen_ms']:.3f} ms/pièce "
              f"(médiane {r['temps_median_ms']:.3f}) | accuracy {r['accuracy']:.3f}")

    # --- Gains INT8 par rapport à ONNX FP32 ---
    # On utilise la MÉDIANE : sous Windows, quelques mesures sont parfois très lentes
    # (autre programme actif), ce qui fausse la moyenne. La médiane ignore ces cas rares.
    fp32, int8 = resultats[1], resultats[2]
    gain_taille = fp32["taille_mo"] / int8["taille_mo"]
    gain_temps = fp32["temps_median_ms"] / int8["temps_median_ms"]
    print(f"\nINT8 vs ONNX FP32 : taille ÷ {gain_taille:.2f} | vitesse (médiane) x {gain_temps:.2f} | "
          f"accuracy {fp32['accuracy']:.3f} -> {int8['accuracy']:.3f}")

    # --- Sauvegarde + tableau Markdown pour le README ---
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"machine": platform.processor(), "threads": args.threads,
                   "repeat": args.repeat, "resultats": resultats}, f, indent=2, ensure_ascii=False)
    print(f"\nRésultats : {args.out}\n")
    print("| Version | Taille (Mo) | Temps médian / pièce (ms) | Temps moyen / pièce (ms) | Accuracy test |")
    print("|---|---|---|---|---|")
    for r in resultats:
        print(f"| {r['version']} | {r['taille_mo']:.3f} | {r['temps_median_ms']:.3f} | "
              f"{r['temps_moyen_ms']:.3f} | "
              f"{r['accuracy']:.3f} ({r['correct']}/{r['n_test']}) |")


if __name__ == "__main__":
    main()
