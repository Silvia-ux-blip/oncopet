"""Convierte cada serie PET en una imagen 2D (MIP coronal) normalizada.

Uso:
    python -m src.datos.procesar seleccion/seleccion_idc.csv
    python -m src.datos.procesar seleccion/seleccion_nueva_idc.csv
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
from PIL import Image

from src.config import ALTO, ANCHO, DATOS_DICOM, IMAGENES_2D, MM_PX, SUV_MAX
from src.datos.convertir import cargar_suv


def a_imagen(suv: np.ndarray, dz: float, dx: float) -> np.ndarray:
    """Proyecta el volumen SUV a un MIP coronal de tamaño fijo (ALTO x ANCHO)."""
    mip = suv.max(axis=1)[::-1].astype(np.float32)  # coronal, cabeza arriba
    h = int(round(mip.shape[0] * dz / MM_PX))
    w = int(round(mip.shape[1] * dx / MM_PX))
    mip = np.array(Image.fromarray(mip).resize((w, h), Image.BILINEAR))

    # recortar el fondo vacío alrededor del cuerpo
    mascara = mip > 0.5
    filas = np.where(mascara.any(axis=1))[0]
    cols = np.where(mascara.any(axis=0))[0]
    mip = mip[filas[0]:filas[-1] + 1, cols[0]:cols[-1] + 1]

    # pegar en un lienzo fijo: arriba y centrado horizontalmente
    lienzo = np.zeros((ALTO, ANCHO), np.float32)
    h, w = min(mip.shape[0], ALTO), min(mip.shape[1], ANCHO)
    x0 = (ANCHO - w) // 2
    lienzo[:h, x0:x0 + w] = mip[:h, :w]
    return (np.clip(lienzo / SUV_MAX, 0, 1) * 255).astype(np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", nargs="?", default="seleccion/seleccion_idc.csv",
                    help="CSV con columnas idc_series_uid, subject_id, etiqueta y particion")
    args = ap.parse_args()

    sel = pd.read_csv(args.csv)
    errores = []

    for i, fila in sel.iterrows():
        clase = "positivo" if fila["etiqueta"] == 1 else "negativo"
        carpeta_out = IMAGENES_2D / fila["particion"] / clase
        carpeta_out.mkdir(parents=True, exist_ok=True)
        destino = carpeta_out / f"{fila['subject_id']}.png"
        if destino.exists():
            continue
        try:
            carpeta = next(DATOS_DICOM.glob(
                f"fdg_pet_ct_lesions/*/*/PT_{fila['idc_series_uid']}"
            ))
            suv, info = cargar_suv(carpeta)
            Image.fromarray(a_imagen(suv, info["dz"], info["dx"])).save(destino)
        except Exception as e:  # noqa: BLE001
            errores.append((fila["subject_id"], str(e)))
            print("ERROR:", fila["subject_id"], e, file=sys.stderr)
        print(f"{i + 1}/{len(sel)}", flush=True)

    print(f"Terminado. Errores: {len(errores)}")
    return 0 if not errores else 1


if __name__ == "__main__":
    raise SystemExit(main())
