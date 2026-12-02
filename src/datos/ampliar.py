"""Segunda tanda: 200 pacientes nuevos, excluyendo los ya usados.

Necesita seleccion/seleccion_idc.csv (primera tanda) para no repetir pacientes.
"""
from __future__ import annotations

import pandas as pd

from src.config import ROOT
from src.datos.idc import leer_clinica

ENTRADA = ROOT / "seleccion" / "seleccion_idc.csv"
SALIDA = ROOT / "seleccion" / "seleccion_nueva_idc.csv"


def main() -> None:
    df = leer_clinica()
    pet = df[df["modality"] == "PT"].copy()
    pet = pet[pet["study_description"].str.contains(r"Ganzkoerper\s+primaer", regex=True)]

    usados = set(pd.read_csv(ENTRADA)["subject_id"])
    pet = pet[~pet["subject_id"].isin(usados)]
    print("Pacientes disponibles (no usados):", pet["subject_id"].nunique())

    pet = pet.sample(frac=1, random_state=7).drop_duplicates("subject_id")
    print(pet["diagnosis"].value_counts(), "\n")

    neg = pet[pet["diagnosis"] == "NEGATIVE"].sample(100, random_state=7)
    pos = pd.concat([
        pet[pet["diagnosis"] == "MELANOMA"].sample(34, random_state=7),
        pet[pet["diagnosis"] == "LUNG_CANCER"].sample(33, random_state=7),
        pet[pet["diagnosis"] == "LYMPHOMA"].sample(33, random_state=7),
    ])
    sel = pd.concat([neg, pos])
    sel["etiqueta"] = (sel["diagnosis"] != "NEGATIVE").astype(int)
    sel = sel.sample(frac=1, random_state=7).reset_index(drop=True)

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

    columnas = ["subject_id", "diagnosis", "etiqueta", "particion", "study_uid",
                "idc_series_uid", "series_size_MB"]
    sel[columnas].to_csv(SALIDA, index=False)
    print("Con serie PET en el IDC:", sel["idc_series_uid"].notna().sum())
    print("Tamaño a descargar (GB):", round(sel["series_size_MB"].sum() / 1024, 1))
    print("Guardado:", SALIDA)


if __name__ == "__main__":
    main()
