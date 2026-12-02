"""Validación cruzada 5-fold sobre train+val (el test no se toca).

Guarda:
- resultados/cv_metricas.npy   (folds, épocas, [pérdida, acc, AUC, sens, esp])
- resultados/cv_predicciones.npz (probabilidades out-of-fold por época)
- resultados/cv_resumen.json   (mejor época, umbral y métricas OOF)
- resultados/roc_cv.png
"""
from __future__ import annotations

import json
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

from src.config import EPOCAS, FOLDS, LOTE, LR, RESULTADOS, SEMILLA
from src.modelo.arquitectura import crear_modelo
from src.modelo.datos import Imagenes, cargar_muestras, transformaciones
from src.modelo.metricas import (auc, auc_ic95, evaluar, metricas_umbral,
                                 umbral_youden)


def main() -> None:
    RESULTADOS.mkdir(exist_ok=True)
    muestras = cargar_muestras(("train", "val"))
    etiquetas = np.array([y for _, y in muestras])
    print(f"Imágenes: {len(muestras)} | positivas: {int(etiquetas.sum())}")

    criterio = nn.BCEWithLogitsLoss()
    metricas = np.zeros((FOLDS, EPOCAS, 5))
    probs_oof = np.full((EPOCAS, len(etiquetas)), np.nan)

    skf = StratifiedKFold(FOLDS, shuffle=True, random_state=SEMILLA)
    for k, (i_train, i_val) in enumerate(skf.split(np.zeros(len(etiquetas)), etiquetas)):
        random.seed(SEMILLA + k)
        np.random.seed(SEMILLA + k)
        torch.manual_seed(SEMILLA + k)

        dl_train = DataLoader(Imagenes([muestras[i] for i in i_train], transformaciones(True)),
                              batch_size=LOTE, shuffle=True)
        dl_val = DataLoader(Imagenes([muestras[i] for i in i_val], transformaciones(False)),
                            batch_size=LOTE)

        modelo = crear_modelo(preentrenado=True)
        optimizador = torch.optim.Adam(modelo.parameters(), lr=LR, weight_decay=1e-4)

        for ep in range(EPOCAS):
            modelo.train()
            for x, y in dl_train:
                optimizador.zero_grad()
                criterio(modelo(x).squeeze(1), y.float()).backward()
                optimizador.step()

            perdida, probs, y_val = evaluar(modelo, dl_val, criterio)
            m = metricas_umbral(y_val, probs)
            probs_oof[ep, i_val] = probs
            metricas[k, ep] = [perdida, m["accuracy"], auc(y_val, probs),
                               m["sensibilidad"], m["especificidad"]]

        print(f"Fold {k + 1}/{FOLDS} | AUC última época {metricas[k, -1, 2]:.3f}",
              flush=True)

    medias = metricas.mean(axis=0)
    mejor_idx = int(np.argmax(medias[:, 2]))
    mejor_epoca = mejor_idx + 1

    probs = probs_oof[mejor_idx]
    if np.isnan(probs).any():
        raise RuntimeError("Faltan predicciones out-of-fold")

    umbral = umbral_youden(etiquetas, probs)
    m = metricas_umbral(etiquetas, probs, umbral)
    auc_oof = auc(etiquetas, probs)
    ic = auc_ic95(etiquetas, probs)

    resumen = {
        "mejor_epoca": mejor_epoca,
        "umbral": umbral,
        "auc_oof": auc_oof,
        "auc_ic95": list(ic),
        "auc_folds": [float(v) for v in metricas[:, mejor_idx, 2]],
        "auc_folds_media": float(metricas[:, mejor_idx, 2].mean()),
        "auc_folds_de": float(metricas[:, mejor_idx, 2].std(ddof=1)),
        "sensibilidad": m["sensibilidad"],
        "especificidad": m["especificidad"],
        "accuracy": m["accuracy"],
        "n": m["n"],
        "folds": FOLDS,
    }
    np.save(RESULTADOS / "cv_metricas.npy", metricas)
    np.savez(RESULTADOS / "cv_predicciones.npz", probs_oof=probs_oof,
             etiquetas=etiquetas, mejor_epoca=mejor_epoca)
    (RESULTADOS / "cv_resumen.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False))

    # Curva ROC out-of-fold en la mejor época
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(etiquetas, probs)
    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, color="#c0392b", lw=2,
             label=f"AUC {auc_oof:.3f} (IC95 {ic[0]:.2f}–{ic[1]:.2f})")
    plt.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    plt.xlabel("1 − especificidad")
    plt.ylabel("sensibilidad")
    plt.title(f"Validación cruzada (época {mejor_epoca})")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(RESULTADOS / "roc_cv.png", dpi=150)
    plt.close()

    print(f"\nMejor época: {mejor_epoca}")
    print(f"Umbral (Youden): {umbral:.3f}")
    print(f"AUC OOF: {auc_oof:.3f} (IC95 {ic[0]:.3f}–{ic[1]:.3f})")
    print(f"AUC por fold: {resumen['auc_folds_media']:.3f} ± "
          f"{resumen['auc_folds_de']:.3f} "
          f"({', '.join(f'{v:.3f}' for v in resumen['auc_folds'])})")
    print(f"Sensibilidad {m['sensibilidad']:.3f} | especificidad {m['especificidad']:.3f} "
          f"| accuracy {m['accuracy']:.3f}")
    print("\nMedia por época:")
    for ep in range(EPOCAS):
        media = medias[ep]
        print(f"Época {ep + 1:2d} | AUC {media[2]:.3f} | acc {media[1]:.3f} "
              f"| sens {media[3]:.3f} | esp {media[4]:.3f} | pérdida {media[0]:.3f}")


if __name__ == "__main__":
    main()
