"""Rutas y constantes compartidas por los scripts del proyecto."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATOS_DICOM = ROOT / "datos_dicom"
IMAGENES_2D = ROOT / "imagenes_2d"
SELECCION = ROOT / "seleccion"
MODELO_DIR = ROOT / "modelo"
RESULTADOS = ROOT / "resultados"
EJEMPLOS = ROOT / "ejemplos"

MODELO = MODELO_DIR / "resnet18.pt"

# Preprocesado de las imágenes (debe coincidir con procesar.py)
ALTO, ANCHO = 512, 256
MM_PX = 4.0       # milímetros por píxel de la imagen final
SUV_MAX = 10.0    # SUV que satura el blanco

# Entrenamiento
SEMILLA = 42
EPOCAS = 15
LOTE = 16
LR = 1e-4
FOLDS = 5

# Normalización ImageNet (la ResNet18 se preentrena con estos valores)
MEDIA = [0.485, 0.456, 0.406]
DESV = [0.229, 0.224, 0.225]
