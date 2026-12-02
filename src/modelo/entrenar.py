"""Reentrena la ResNet18 con train + val y guarda el modelo final.

La validación cruzada ya ha elegido la mejor época y el umbral. Aquí se
reaprovechan todos los pacientes de train + val (el test sigue sin tocarse)
entrenando exactamente ese número de épocas.

Uso:
    python -m src.modelo.entrenar
    python -m src.modelo.entrenar --epocas 6
"""
from __future__ import annotations

import argparse
import json
import random
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import EPOCAS, LOTE, LR, MODELO, MODELO_DIR, RESULTADOS, SEMILLA
from src.modelo.arquitectura import crear_modelo
from src.modelo.datos import Imagenes, cargar_muestras, transformaciones


def leer_resumen_cv() -> dict | None:
    ruta = RESULTADOS / "cv_resumen.json"
    if not ruta.exists():
        return None
    try:
        return json.loads(ruta.read_text())
    except json.JSONDecodeError:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epocas", type=int, default=None,
                    help="número de épocas (por defecto, el mejor de la CV o 15)")
    ap.add_argument("--salida", default=str(MODELO))
    args = ap.parse_args()

    cv = leer_resumen_cv()
    epocas = args.epocas or (int(cv["mejor_epoca"]) if cv else EPOCAS)

    random.seed(SEMILLA)
    np.random.seed(SEMILLA)
    torch.manual_seed(SEMILLA)

    muestras = cargar_muestras(("train", "val"))
    dl = DataLoader(Imagenes(muestras, transformaciones(True)),
                    batch_size=LOTE, shuffle=True)
    print(f"Imágenes: {len(muestras)} (train + val) | épocas: {epocas}")

    modelo = crear_modelo(preentrenado=True)
    criterio = nn.BCEWithLogitsLoss()
    optimizador = torch.optim.Adam(modelo.parameters(), lr=LR, weight_decay=1e-4)

    historial = []
    for ep in range(1, epocas + 1):
        modelo.train()
        perdida = 0.0
        for x, y in dl:
            optimizador.zero_grad()
            salida = criterio(modelo(x).squeeze(1), y.float())
            salida.backward()
            optimizador.step()
            perdida += salida.item() * len(y)
        perdida /= len(muestras)
        historial.append({"epoca": ep, "perdida_train": perdida})
        print(f"Época {ep:2d} | pérdida {perdida:.4f}", flush=True)

    MODELO_DIR.mkdir(exist_ok=True)
    torch.save(modelo.state_dict(), args.salida)

    RESULTADOS.mkdir(exist_ok=True)
    (RESULTADOS / "entrenamiento.json").write_text(json.dumps({
        "epocas": epocas,
        "n_imagenes": len(muestras),
        "semilla": SEMILLA,
        "lr": LR,
        "lote": LOTE,
        "historial": historial,
        "cv": cv,
        "fecha": datetime.now().isoformat(timespec="seconds"),
    }, indent=2, ensure_ascii=False))
    print(f"\nModelo guardado en {args.salida}")


if __name__ == "__main__":
    main()
