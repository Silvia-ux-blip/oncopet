"""Localiza la tabla clínica descargada por idc-index."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def ruta_clinica() -> Path:
    base = Path.home() / ".local/share/IDC"
    rutas = sorted(base.glob("*/clinical_data/fdg_pet_ct_lesions_clinical/*.parquet"))
    if not rutas:
        raise FileNotFoundError(
            "No se encontró la tabla clínica de IDC. Ejecuta antes: idc download ... "
            "o revisa ~/.local/share/IDC"
        )
    return rutas[-1]


def leer_clinica() -> pd.DataFrame:
    return pd.read_parquet(ruta_clinica())
