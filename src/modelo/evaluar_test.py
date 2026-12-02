"""Evaluación final sobre el conjunto de test (se usa una sola vez).

Guarda métricas, curvas, predicciones y ejemplos de Grad-CAM en resultados/.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve

from src.config import MODELO, RESULTADOS
from src.modelo.arquitectura import cargar_modelo
from src.modelo.datos import cargar_muestras, transformaciones
from src.modelo.grad_cam import GradCAM
from src.modelo.metricas import (auc, auc_ic95, metricas_umbral,
                                 predecir)


def leer_umbral_cv() -> float | None:
    ruta = RESULTADOS / "cv_resumen.json"
    if not ruta.exists():
        return None
    try:
        return float(json.loads(ruta.read_text())["umbral"])
    except (KeyError, ValueError, json.JSONDecodeError):
        return None


def overlay(imagen: Image.Image, cam: np.ndarray) -> np.ndarray:
    base = np.asarray(imagen.convert("RGB"), dtype=np.float32) / 255.0
    color = plt.get_cmap("jet")(cam)[..., :3]
    return np.clip(0.55 * base + 0.45 * color, 0, 1)


def guardar_gradcams(modelo, muestras, probs: np.ndarray, etiquetas: np.ndarray,
                     umbral: float) -> None:
    pred = probs >= umbral
    categorias: list[tuple[str, list[int]]] = []
    for nombre, mascara in [
        ("verdadero_positivo", (etiquetas == 1) & pred),
        ("verdadero_negativo", (etiquetas == 0) & ~pred),
        ("falso_positivo", (etiquetas == 0) & pred),
        ("falso_negativo", (etiquetas == 1) & ~pred),
    ]:
        idx = np.where(mascara)[0]
        if nombre == "verdadero_negativo":
            idx = idx[np.argsort(probs[idx])]        # los más seguros primero
        else:
            idx = idx[np.argsort(-probs[idx])]
        categorias.append((nombre, list(idx[:2])))

    tf = transformaciones(False)
    cam_engine = GradCAM(modelo)
    carpeta = RESULTADOS / "gradcam"
    carpeta.mkdir(parents=True, exist_ok=True)

    # Hasta 2 ejemplos por categoría (8 en total)
    items = []
    for nombre, indices in categorias:
        for i in indices[:2]:
            items.append((nombre, int(i)))

    fig, ejes = plt.subplots(2, 4, figsize=(14, 8))
    for eje in ejes.ravel():
        eje.axis("off")
    for eje, (nombre, i) in zip(ejes.ravel(), items):
        ruta, etiqueta = muestras[i]
        imagen = Image.open(ruta).convert("RGB")
        tensor = tf(imagen).unsqueeze(0)
        cam = cam_engine(tensor)
        salida = overlay(imagen, cam)
        plt.imsave(carpeta / f"{nombre}_{Path(ruta).stem}.png", salida)
        eje.imshow(salida)
        eje.set_title(f"{nombre}\nreal={etiqueta} p={probs[i]:.2f}", fontsize=9)
        eje.axis("off")
    cam_engine.cerrar()
    plt.tight_layout()
    plt.savefig(RESULTADOS / "gradcam_test.png", dpi=130)
    plt.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--umbral", type=float, default=None,
                    help="umbral de decisión (por defecto, el de la CV)")
    args = ap.parse_args()

    RESULTADOS.mkdir(exist_ok=True)
    umbral = args.umbral if args.umbral is not None else leer_umbral_cv()
    if umbral is None:
        umbral = 0.5
        print("Aviso: no hay umbral de CV; se usa 0.5")

    modelo = cargar_modelo(MODELO)
    muestras = cargar_muestras(("test",))
    etiquetas = np.array([y for _, y in muestras])
    tf = transformaciones(False)

    # Predicción por lotes
    cargas = []
    for ruta, _ in muestras:
        imagen = Image.open(ruta).convert("RGB")
        cargas.append(tf(imagen))
    x = torch.stack(cargas)
    with torch.no_grad():
        probs = torch.sigmoid(modelo(x).squeeze(1)).numpy()

    m = metricas_umbral(etiquetas, probs, umbral)
    m_05 = metricas_umbral(etiquetas, probs, 0.5)
    auc_test = auc(etiquetas, probs)
    ic = auc_ic95(etiquetas, probs)

    cv = None
    ruta_cv = RESULTADOS / "cv_resumen.json"
    if ruta_cv.exists():
        cv = json.loads(ruta_cv.read_text())

    resultado = {
        "conjunto": "test",
        "n": int(len(etiquetas)),
        "n_positivos": int(etiquetas.sum()),
        "n_negativos": int((etiquetas == 0).sum()),
        "auc": auc_test,
        "auc_ic95": list(ic),
        "umbral": float(umbral),
        "en_umbral": m,
        "en_0_5": m_05,
        "validacion_cruzada": cv,
        "fecha": datetime.now().isoformat(timespec="seconds"),
    }
    (RESULTADOS / "metrics.json").write_text(
        json.dumps(resultado, indent=2, ensure_ascii=False))

    pd.DataFrame({
        "subject_id": [Path(ruta).stem for ruta, _ in muestras],
        "etiqueta": etiquetas,
        "probabilidad": probs,
        "prediccion": (probs >= umbral).astype(int),
    }).to_csv(RESULTADOS / "test_predicciones.csv", index=False)

    # ROC
    fpr, tpr, _ = roc_curve(etiquetas, probs)
    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, color="#c0392b", lw=2,
             label=f"AUC {auc_test:.3f} (IC95 {ic[0]:.2f}–{ic[1]:.2f})")
    plt.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    plt.xlabel("1 − especificidad")
    plt.ylabel("sensibilidad")
    plt.title("Conjunto de test")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(RESULTADOS / "roc_test.png", dpi=150)
    plt.close()

    # Matriz de confusión
    matriz = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    disp = ConfusionMatrixDisplay(matriz, display_labels=["No cáncer", "Cáncer"])
    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"Test · umbral {umbral:.2f}")
    plt.tight_layout()
    plt.savefig(RESULTADOS / "confusion_test.png", dpi=150)
    plt.close()

    # Distribución de probabilidades
    plt.figure(figsize=(6, 4))
    plt.hist(probs[etiquetas == 0], bins=15, alpha=0.6, label="No cáncer")
    plt.hist(probs[etiquetas == 1], bins=15, alpha=0.6, label="Cáncer")
    plt.axvline(umbral, color="black", ls="--", lw=1, label=f"umbral {umbral:.2f}")
    plt.xlabel("probabilidad de cáncer")
    plt.ylabel("número de casos")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTADOS / "distribucion_test.png", dpi=150)
    plt.close()

    guardar_gradcams(modelo, muestras, probs, etiquetas, umbral)

    print(f"Test: {len(etiquetas)} casos ({int(etiquetas.sum())} cáncer)")
    print(f"AUC: {auc_test:.3f} (IC95 {ic[0]:.3f}–{ic[1]:.3f})")
    print(f"Umbral {umbral:.3f} -> sens {m['sensibilidad']:.3f} | "
          f"esp {m['especificidad']:.3f} | acc {m['accuracy']:.3f}")
    print(f"Matriz: TN={m['tn']} FP={m['fp']} FN={m['fn']} TP={m['tp']}")
    print("Guardado en resultados/")


if __name__ == "__main__":
    main()
