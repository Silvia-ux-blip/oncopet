"""Arquitectura y carga del modelo."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

from src.config import MODELO


def crear_modelo(preentrenado: bool = True) -> nn.Module:
    """ResNet18 con una única salida (logit de cáncer)."""
    pesos = models.ResNet18_Weights.DEFAULT if preentrenado else None
    try:
        modelo = models.resnet18(weights=pesos)
    except Exception:  # sin internet o pesos no cacheados
        modelo = models.resnet18(weights=None)
    modelo.fc = nn.Linear(modelo.fc.in_features, 1)
    return modelo


def cargar_modelo(ruta: str | Path = MODELO) -> nn.Module:
    """Carga los pesos entrenados y deja el modelo en modo evaluación."""
    modelo = crear_modelo(preentrenado=False)
    estado = torch.load(ruta, map_location="cpu", weights_only=True)
    modelo.load_state_dict(estado)
    modelo.eval()
    return modelo
