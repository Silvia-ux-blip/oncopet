"""Lectura de series PET y cálculo del SUV y del MIP coronal."""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pydicom


def hms_a_seg(t) -> float:
    """Convierte un tiempo DICOM HHMMSS.frac a segundos."""
    t = str(t)
    return int(t[0:2]) * 3600 + int(t[2:4]) * 60 + float(t[4:])


def cargar_suv(carpeta: str | Path) -> tuple[np.ndarray, dict]:
    """Devuelve el volumen SUV y metadatos de una carpeta con cortes PET."""
    cortes = [pydicom.dcmread(a) for a in glob.glob(str(Path(carpeta) / "*"))]
    if not cortes:
        raise FileNotFoundError(f"No hay cortes DICOM en {carpeta}")
    cortes.sort(key=lambda d: float(d.ImagePositionPatient[2]))  # de pies a cabeza
    ds0 = cortes[0]

    assert ds0.Units == "BQML", f"Unidades inesperadas: {ds0.Units}"
    assert ds0.DecayCorrection == "START", f"Corrección inesperada: {ds0.DecayCorrection}"

    peso_g = float(ds0.PatientWeight) * 1000
    rp = ds0.RadiopharmaceuticalInformationSequence[0]
    dosis = float(rp.RadionuclideTotalDose)
    semivida = float(rp.RadionuclideHalfLife)
    t_iny = hms_a_seg(rp.RadiopharmaceuticalStartTime)
    t_ini = min([hms_a_seg(ds0.SeriesTime)] + [hms_a_seg(d.AcquisitionTime) for d in cortes])

    dosis_corr = dosis * 2 ** (-(t_ini - t_iny) / semivida)

    vol = np.stack([
        d.pixel_array.astype(np.float32) * float(d.RescaleSlope) + float(d.RescaleIntercept)
        for d in cortes
    ])
    suv = vol * peso_g / dosis_corr

    dz = abs(float(cortes[1].ImagePositionPatient[2]) - float(cortes[0].ImagePositionPatient[2]))
    dx = float(ds0.PixelSpacing[0])
    info = {
        "cortes": len(cortes),
        "dosis_corr_MBq": dosis_corr / 1e6,
        "min_desde_inyeccion": (t_ini - t_iny) / 60,
        "dz": dz,
        "dx": dx,
    }
    return suv, info


if __name__ == "__main__":
    from src.config import DATOS_DICOM

    carpeta = sorted(DATOS_DICOM.glob("fdg_pet_ct_lesions/*/*/PT_*"))[0]
    suv, info = cargar_suv(carpeta)
    print(info)
    print("SUV mínimo", round(float(suv.min()), 2),
          "| máximo", round(float(suv.max()), 1),
          "| mediana", round(float(np.median(suv)), 2))
