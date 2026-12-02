"""Primera tanda de selección: 100 negativos + 100 positivos equilibrados.

Genera seleccion/seleccion_idc.csv con la partición 70/15/15 por clase,
estratificada por paciente (un estudio por paciente).
"""
from __future__ import annotations

import pandas as pd

from src.config import ROOT
from src.datos.idc import leer_clinica

SALIDA = ROOT / "seleccion" / "seleccion_idc.csv"


def main() -> None:
    df = leer_clinica()
    pet = df[df["modality"] == "PT"].copy()

    # Solo cuerpo entero con contraste: evita el atajo "cuerpo cortado = negativo".
    pet = pet[pet["study_description"].str.contains(r"Ganzkoerper\s+primaer", regex=True)]
    print("Estudios cuerpo entero con contraste:", len(pet))

    # Un estudio por paciente, elegido al azar con semilla fija.
    pet = pet.sample(frac=1, random_state=42).drop_duplicates("subject_id")
    print("Tras quedarnos con 1 por paciente:", len(pet))
    print(pet["diagnosis"].value_counts(), "\n")

    neg = pet[pet["diagnosis"] == "NEGATIVE"].sample(100, random_state=42)
    pos = pd.concat([
        pet[pet["diagnosis"] == "MELANOMA"].sample(34, random_state=42),
        pet[pet["diagnosis"] == "LUNG_CANCER"].sample(33, random_state=42),
        pet[pet["diagnosis"] == "LYMPHOMA"].sample(33, random_state=42),
    ])
    sel = pd.concat([neg, pos])
    sel["etiqueta"] = (sel["diagnosis"] != "NEGATIVE").astype(int)
    sel = sel.sample(frac=1, random_state=42).reset_index(drop=True)

    # Partición 70 / 15 / 15 dentro de cada clase.
    sel["particion"] = ""
    for e in [0, 1]:
        idx = sel[sel["etiqueta"] == e].index
        sel.loc[idx[:70], "particion"] = "train"
        sel.loc[idx[70:85], "particion"] = "val"
        sel.loc[idx[85:], "particion"] = "test"

    # Cruzar con el índice del IDC por study_uid para obtener la serie PET.
    from idc_index import index as idc

    idx_idc = idc.IDCClient().index
    pet_idc = idx_idc[(idx_idc["collection_id"] == "fdg_pet_ct_lesions")
                      & (idx_idc["Modality"] == "PT")]
    cruce = pet_idc[["StudyInstanceUID", "SeriesInstanceUID", "series_size_MB"]].rename(
        columns={"StudyInstanceUID": "study_uid", "SeriesInstanceUID": "idc_series_uid"}
    )
    sel = sel.merge(cruce, on="study_uid", how="left")

    SALIDA.parent.mkdir(exist_ok=True)
    columnas = ["subject_id", "diagnosis", "etiqueta", "particion", "study_uid",
                "idc_series_uid", "series_size_MB"]
    sel[columnas].to_csv(SALIDA, index=False)
    print(pd.crosstab(sel["particion"], sel["etiqueta"]))
    print("Con serie PET en el IDC:", sel["idc_series_uid"].notna().sum())
    print("Guardado:", SALIDA)


if __name__ == "__main__":
    main()
