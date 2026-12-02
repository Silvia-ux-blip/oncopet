"""Dataset y transformaciones compartidas por entrenamiento y evaluación."""
from __future__ import annotations

from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import datasets, transforms

from src.config import DESV, IMAGENES_2D, MEDIA


class Imagenes(Dataset):
    """Carga imágenes ya procesadas (MIP 256x512) y su etiqueta."""

    def __init__(self, muestras: list[tuple[str, int]], tf):
        self.muestras = muestras
        self.tf = tf

    def __len__(self) -> int:
        return len(self.muestras)

    def __getitem__(self, i: int):
        ruta, etiqueta = self.muestras[i]
        imagen = Image.open(ruta).convert("RGB")
        return self.tf(imagen), etiqueta


def transformaciones(entrenamiento: bool):
    if entrenamiento:
        return transforms.Compose([
            transforms.RandomAffine(degrees=5, translate=(0.05, 0.03), scale=(0.95, 1.05)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(MEDIA, DESV),
        ])
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEDIA, DESV),
    ])


def cargar_muestras(particiones: tuple[str, ...] = ("train", "val")) -> list[tuple[str, int]]:
    """Devuelve [(ruta, etiqueta), ...] de las particiones indicadas."""
    muestras: list[tuple[str, int]] = []
    for particion in particiones:
        carpeta = Path(IMAGENES_2D) / particion
        if not carpeta.exists():
            raise FileNotFoundError(f"No existe {carpeta}")
        ds = datasets.ImageFolder(carpeta)
        if ds.classes != ["negativo", "positivo"]:
            raise ValueError(f"{carpeta}: se esperaban las clases negativo/positivo, "
                             f"pero ImageFolder encontró {ds.classes}")
        muestras.extend(ds.samples)
    return muestras
