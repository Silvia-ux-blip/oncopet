"""Selecciona casos de test para la galería de la app.

Por cada clase elige 12 casos variados: los aciertos más claros, casos cercanos al
umbral y los errores más informativos. Copia las imágenes a ejemplos/ y deja un CSV
con el detalle para el README.

Uso:
    python -m src.modelo.crear_ejemplos
"""
from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd

from src.config import EJEMPLOS, IMAGENES_2D, RESULTADOS

POR_CLASE = 12


def umbral_actual() -> float:
    ruta = RESULTADOS / "metrics.json"
    if ruta.exists():
        return float(json.loads(ruta.read_text())["umbral"])
    ruta = RESULTADOS / "cv_resumen.json"
    if ruta.exists():
        return float(json.loads(ruta.read_text())["umbral"])
    return 0.5


def elegir(grupo: pd.DataFrame, etiqueta: int, umbral: float, n: int) -> pd.DataFrame:
    grupo = grupo.copy()
    grupo["confianza"] = (grupo["probabilidad"] - umbral).abs()
    correctos = grupo[grupo["prediccion"] == etiqueta]
    errores = grupo[grupo["prediccion"] != etiqueta]

    orden: list[int] = []
    # 1) los 4 aciertos más claros
    orden += list(correctos.sort_values("confianza", ascending=False).head(4).index)
    # 2) los 2 casos más cercanos al umbral, acierten o no
    orden += list(grupo.sort_values("confianza").head(2).index)
    # 3) hasta 3 errores, empezando por los más cercanos al umbral
    orden += list(errores.sort_values("confianza").head(3).index)
    orden = list(dict.fromkeys(orden))

    # 4) completar con aciertos repartidos por todo el rango de probabilidad
    if len(orden) < n:
        resto = correctos.drop(index=[i for i in orden if i in correctos.index])
        if len(resto):
            falta = n - len(orden)
            posiciones = np.linspace(0, len(resto) - 1, falta).round().astype(int)
            orden += [resto.index[p] for p in sorted(set(posiciones.tolist()))]

    # 5) si aún falta, añadir cualquier caso no elegido
    if len(orden) < n:
        orden += [i for i in grupo.index if i not in orden][:n - len(orden)]

    return grupo.loc[orden[:n]]


def main() -> None:
    ruta = RESULTADOS / "test_predicciones.csv"
    if not ruta.exists():
        raise SystemExit("Primero ejecuta src.modelo.evaluar_test")
    pred = pd.read_csv(ruta)
    umbral = umbral_actual()

    filas = []
    for clase, etiqueta in (("positivo", 1), ("negativo", 0)):
        carpeta = EJEMPLOS / clase
        carpeta.mkdir(parents=True, exist_ok=True)
        for viejo in carpeta.glob("*.png"):
            viejo.unlink()

        grupo = pred[pred["etiqueta"] == etiqueta]
        elegidos = elegir(grupo, etiqueta, umbral, POR_CLASE)

        for i, (_, fila) in enumerate(elegidos.iterrows(), start=1):
            origen = IMAGENES_2D / "test" / clase / f"{fila['subject_id']}.png"
            destino = carpeta / f"{clase}_{i:02d}.png"
            shutil.copy2(origen, destino)
            filas.append({
                "archivo": f"{clase}/{destino.name}",
                "clase": clase,
                "probabilidad": round(float(fila["probabilidad"]), 3),
                "prediccion": "cáncer" if fila["prediccion"] == 1 else "no cáncer",
                "acierto": bool(fila["prediccion"] == etiqueta),
            })

    tabla = pd.DataFrame(filas)
    tabla.to_csv(EJEMPLOS / "etiquetas.csv", index=False)
    print(tabla.to_string(index=False))
    print(f"\n{len(tabla)} ejemplos copiados en {EJEMPLOS} (umbral {umbral:.3f})")


if __name__ == "__main__":
    main()
