"""Descarga las series PET indicadas en un CSV usando idc-index.

Uso:
    python -m src.datos.descargar seleccion/seleccion_idc.csv
    python -m src.datos.descargar seleccion/seleccion_idc.csv 3   # solo 3, para probar
"""
from __future__ import annotations

import argparse

import pandas as pd
from idc_index import index as idc

from src.config import DATOS_DICOM


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", help="CSV con la columna idc_series_uid")
    ap.add_argument("n", nargs="?", type=int, default=None, help="descargar solo las n primeras")
    args = ap.parse_args()

    sel = pd.read_csv(args.csv)
    uids = sel["idc_series_uid"].dropna().tolist()
    if args.n:
        uids = uids[: args.n]

    print("Series a descargar:", len(uids))
    cliente = idc.IDCClient()
    cliente.download_from_selection(seriesInstanceUID=uids, downloadDir=str(DATOS_DICOM))


if __name__ == "__main__":
    main()
