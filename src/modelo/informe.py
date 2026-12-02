"""Regenera el bloque de resultados del README a partir de resultados/metrics.json.

Uso:
    python -m src.modelo.informe
"""
from __future__ import annotations

import json

from src.config import RESULTADOS, ROOT

INICIO = "<!-- METRICAS:INICIO -->"
FIN = "<!-- METRICAS:FIN -->"


def pct(valor: float) -> str:
    return f"{valor * 100:.1f}\u00a0%"


def bloque(metrics: dict) -> str:
    cv = metrics.get("validacion_cruzada") or {}
    m = metrics["en_umbral"]

    lineas = [
        INICIO,
        "",
        "| Conjunto | Casos | AUC (IC 95\u00a0%) | Sensibilidad | Especificidad | Acierto |",
        "|---|---:|---|---:|---:|---:|",
    ]

    if cv:
        ic = cv["auc_ic95"]
        lineas.append(
            f"| Validación cruzada (out-of-fold) | {cv['n']} | "
            f"**{cv['auc_oof']:.3f}** ({ic[0]:.3f}–{ic[1]:.3f}) | "
            f"{pct(cv['sensibilidad'])} | {pct(cv['especificidad'])} | "
            f"{pct(cv['accuracy'])} |"
        )

    ic_test = metrics["auc_ic95"]
    lineas.append(
        f"| Test (evaluado una sola vez) | {metrics['n']} | "
        f"**{metrics['auc']:.3f}** ({ic_test[0]:.3f}–{ic_test[1]:.3f}) | "
        f"{pct(m['sensibilidad'])} | {pct(m['especificidad'])} | {pct(m['accuracy'])} |"
    )

    lineas += [
        "",
        f"Umbral de decisión: **{metrics['umbral']:.2f}** "
        f"(índice de Youden, elegido en la validación cruzada)"
        + (f" · mejor época: **{cv['mejor_epoca']}**" if cv else "")
        + ". Matriz de confusión del test: "
        f"TN\u00a0=\u00a0{m['tn']}, FP\u00a0=\u00a0{m['fp']}, "
        f"FN\u00a0=\u00a0{m['fn']}, TP\u00a0=\u00a0{m['tp']}.",
    ]

    if cv.get("auc_folds_media") is not None:
        folds = ", ".join(f"{v:.3f}" for v in cv.get("auc_folds", []))
        lineas.append(
            f"AUC por fold: **{cv['auc_folds_media']:.3f} ± {cv['auc_folds_de']:.3f}** "
            f"({folds})."
        )

    lineas += [
        "",
        '<p>',
        '<img src="resultados/roc_test.png" width="420" alt="Curva ROC del test">',
        '<img src="resultados/confusion_test.png" width="360" alt="Matriz de confusión del test">',
        "</p>",
        "",
        FIN,
    ]
    return "\n".join(lineas)


def main() -> None:
    ruta = RESULTADOS / "metrics.json"
    if not ruta.exists():
        raise SystemExit("No existe resultados/metrics.json; ejecuta antes evaluar_test.")
    metrics = json.loads(ruta.read_text())

    readme = ROOT / "README.md"
    texto = readme.read_text()
    if INICIO not in texto or FIN not in texto:
        raise SystemExit("El README no contiene los marcadores METRICAS.")

    antes = texto.split(INICIO)[0]
    despues = texto.split(FIN)[1]
    readme.write_text(antes + bloque(metrics) + despues)
    print(bloque(metrics))


if __name__ == "__main__":
    main()
