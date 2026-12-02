"""Predicción y métricas."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve


def evaluar(modelo, dataloader, criterio) -> tuple[float, np.ndarray, np.ndarray]:
    """Devuelve (pérdida media, probabilidades, etiquetas)."""
    modelo.eval()
    probs, etiquetas, perdida = [], [], 0.0
    with torch.no_grad():
        for x, y in dataloader:
            logits = modelo(x).squeeze(1)
            perdida += criterio(logits, y.float()).item() * len(y)
            probs.extend(torch.sigmoid(logits).tolist())
            etiquetas.extend(y.tolist())
    return perdida / len(etiquetas), np.asarray(probs), np.asarray(etiquetas)


def predecir(modelo, dataloader) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve (probabilidades, etiquetas) en orden del dataloader."""
    modelo.eval()
    probs, etiquetas = [], []
    with torch.no_grad():
        for x, y in dataloader:
            logits = modelo(x).squeeze(1)
            probs.extend(torch.sigmoid(logits).tolist())
            etiquetas.extend(y.tolist())
    return np.asarray(probs), np.asarray(etiquetas)


def metricas_umbral(y: np.ndarray, probs: np.ndarray, umbral: float = 0.5) -> dict:
    pred = probs >= umbral
    y = y.astype(bool)
    tp = int((pred & y).sum())
    tn = int((~pred & ~y).sum())
    fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum())
    return {
        "umbral": float(umbral),
        "n": int(len(y)),
        "accuracy": float((pred == y).mean()),
        "sensibilidad": float(tp / (tp + fn)) if (tp + fn) else 0.0,
        "especificidad": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def auc(y: np.ndarray, probs: np.ndarray) -> float:
    return float(roc_auc_score(y, probs))


def umbral_youden(y: np.ndarray, probs: np.ndarray) -> float:
    """Umbral que maximiza sensibilidad + especificidad - 1."""
    fpr, tpr, umbrales = roc_curve(y, probs)
    j = tpr - fpr
    idx = int(np.argmax(j))
    return float(umbrales[idx])


def auc_ic95(y: np.ndarray, probs: np.ndarray, n_boot: int = 2000,
             semilla: int = 42) -> tuple[float, float]:
    """Intervalo de confianza al 95 % del AUC por bootstrap."""
    rng = np.random.default_rng(semilla)
    valores = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        valores.append(roc_auc_score(y[idx], probs[idx]))
    return float(np.percentile(valores, 2.5)), float(np.percentile(valores, 97.5))
