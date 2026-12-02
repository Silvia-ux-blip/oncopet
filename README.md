# OncoPET: detección asistida de cáncer en PET

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Demo-oncopet-ff4b4b.svg)](https://oncopet-vmeierdeyvwenkrrofguu2.streamlit.app/)
[![Licencia: MIT](https://img.shields.io/badge/Licencia-MIT-yellow.svg)](LICENSE)
[![Datos: CC BY 4.0](https://img.shields.io/badge/Datos-CC%20BY%204.0-lightgrey.svg)](https://doi.org/10.7937/gkr0-xv29)

> **Demostración académica. No es un dispositivo médico.**
> Este proyecto no sirve para diagnosticar, descartar ni tomar decisiones clínicas.

**OncoPET** es una aplicación web que estima, a partir de una imagen PET de cuerpo entero,
la probabilidad de que un paciente tenga lesiones cancerosas. Está pensada como prueba de
concepto y como material de presentación de un proyecto de fin de carrera: se abre con un
enlace, no requiere instalar nada y permite probar casos reales con un par de clics.

**Demo:** <https://oncopet-vmeierdeyvwenkrrofguu2.streamlit.app/> — se abre en el navegador,
sin instalar nada.

---

## Índice

- [Demo](#demo)
- [Resultados](#resultados)
- [Cómo funciona](#cómo-funciona)
- [Datos](#datos)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Reproducir el proyecto](#reproducir-el-proyecto)
- [Desplegar en Streamlit Cloud](#desplegar-en-streamlit-cloud)
- [Limitaciones y uso responsable](#limitaciones-y-uso-responsable)
- [Cita y licencia](#cita-y-licencia)

---

## Demo

La aplicación tiene cuatro secciones:

1. **Demo** — se elige uno de los casos reales del conjunto de test (sin ver el
   diagnóstico). El modelo devuelve una probabilidad, una etiqueta y, opcionalmente, un
   mapa de atención **Grad-CAM**. La demo no permite subir imágenes sueltas: solo
   funcionan las que siguen exactamente el mismo preprocesado.
2. **Cómo funciona** — explicación del pipeline en lenguaje llano.
3. **Resultados** — métricas, curvas ROC, matriz de confusión y ejemplos de Grad-CAM.
4. **Limitaciones** — alcance real del estudio y uso responsable.

> La app gratuita de Streamlit se duerme tras un rato sin uso. Si el enlace tarda unos
> segundos en abrir, es normal: se está despertando.

---

## Resultados

<!-- METRICAS:INICIO -->

| Conjunto | Casos | AUC (IC 95 %) | Sensibilidad | Especificidad | Acierto |
|---|---:|---|---:|---:|---:|
| Validación cruzada (out-of-fold) | 340 | **0.812** (0.766–0.854) | 67.6 % | 80.6 % | 74.1 % |
| Test (evaluado una sola vez) | 60 | **0.922** (0.843–0.979) | 73.3 % | 96.7 % | 85.0 % |

Umbral de decisión: **0.65** (índice de Youden, elegido en la validación cruzada) · mejor época: **15**. Matriz de confusión del test: TN = 29, FP = 1, FN = 8, TP = 22.
AUC por fold: **0.857 ± 0.029** (0.875, 0.855, 0.880, 0.808, 0.869).

<p>
<img src="resultados/roc_test.png" width="420" alt="Curva ROC del test">
<img src="resultados/confusion_test.png" width="360" alt="Matriz de confusión del test">
</p>

<!-- METRICAS:FIN -->

Los resultados se generan con `src.modelo.validacion_cruzada` y `src.modelo.evaluar_test`
y quedan en `resultados/`:

- `resultados/roc_cv.png` — curva ROC de la validación cruzada.
- `resultados/roc_test.png` — curva ROC del test.
- `resultados/confusion_test.png` — matriz de confusión del test.
- `resultados/distribucion_test.png` — distribución de probabilidades.
- `resultados/gradcam_test.png` — ejemplos de mapas de atención.
- `resultados/metrics.json` — métricas completas.

---

## Cómo funciona

```mermaid
flowchart LR
    A[DICOM PET] --> B[Volumen SUV]
    B --> C[MIP coronal]
    C --> D[Normalización 256x512]
    D --> E[ResNet18]
    E --> F[Probabilidad de cáncer]
```

1. **DICOM → SUV.** Se leen los cortes PET, se corrige la dosis por decaimiento y se
   calcula el **SUV** (captación ajustada por peso y dosis).
2. **MIP coronal.** Se proyecta el volumen en 2D quedándose, para cada punto, con el valor
   máximo a lo largo de la profundidad. Así el cuerpo entero cabe en una imagen.
3. **Normalización.** Se reescala a una resolución física fija (4 mm/píxel), se recorta el
   fondo y se centra en un lienzo de **256×512** píxeles con escala de SUV 0–10.
4. **Clasificación.** Una **ResNet18** preentrenada en ImageNet se ajusta con estas
   imágenes. La última capa se sustituye por una salida única; tras una sigmoide se
   interpreta como probabilidad de cáncer.
5. **Decisión.** La probabilidad se compara con un **umbral** elegido en la validación
   cruzada (no es 0,5 por defecto): se maximiza el equilibrio entre sensibilidad y
   especificidad.

El **Grad-CAM** se calcula sobre la última capa convolucional y solo indica qué zonas
influyeron más en la predicción; no es una segmentación del tumor.

---

## Datos

- **Fuente:** colección pública [*FDG-PET-CT-Lesions*](https://portal.imaging.datacommons.cancer.gov/collections/fdg_pet_ct_lesions)
  del [Imaging Data Commons (IDC)](https://imaging.datacommons.cancer.gov/).
- **Versión de IDC usada:** v25 (tabla clínica local). Los CSV de `seleccion/` fijan los
  pacientes exactos para que la partición sea reproducible.
- **Centro:** Hospital Universitario de Tubinga (Alemania), 2014–2018.
- **Equipo:** un único escáner Siemens Biograph mCT.
- **DOI:** [10.7937/gkr0-xv29](https://doi.org/10.7937/gkr0-xv29).
- **Licencia de los datos:** CC BY 4.0 (versión anonimizada publicada por TCIA).
- **Tamaño usado:** 400 pacientes, un estudio por paciente.
  - 200 con cáncer: melanoma, linfoma y cáncer de pulmón no microcítico.
  - 200 sin lesiones malignas PET-positivas.
- **Partición por paciente:** 70 % train (280), 15 % val (60), 15 % test (60).
  Ningún paciente aparece en más de una partición.
- **Filtro:** solo estudios de cuerpo entero (`Ganzkoerper primaer`) para evitar el atajo
  “cuerpo cortado = negativo”.
- **Imágenes:** 400 PNG en escala de grises de 256×512, generados con `src.datos.procesar`.

Los DICOM originales (≈43 GB) **no** se incluyen en el repositorio. El modelo entrenado
(`modelo/resnet18.pt`, ≈43 MB) sí, para que la demo funcione sin reentrenar.

---

## Estructura del repositorio

```text
.
├── app/
│   └── streamlit_app.py          # aplicación web
├── src/
│   ├── config.py                 # rutas y constantes
│   ├── datos/                    # selección, descarga y preprocesado
│   │   ├── seleccion.py
│   │   ├── ampliar.py
│   │   ├── descargar.py
│   │   ├── convertir.py
│   │   └── procesar.py
│   └── modelo/
│       ├── datos.py              # dataset y transformaciones
│       ├── arquitectura.py       # ResNet18 y carga de pesos
│       ├── entrenar.py           # entrenamiento train/val
│       ├── validacion_cruzada.py # CV 5-fold + umbral
│       ├── evaluar_test.py       # evaluación final del test
│       ├── metricas.py           # métricas e IC 95 %
│       ├── grad_cam.py           # Grad-CAM
│       ├── crear_ejemplos.py     # galería de la app
│       └── informe.py            # tabla de resultados del README
├── modelo/
│   └── resnet18.pt               # pesos entrenados
├── ejemplos/                     # casos reales para la demo
├── resultados/                   # métricas, curvas y Grad-CAM
├── seleccion/                    # CSV de selección de pacientes
├── requirements.txt              # dependencias de la app
├── requirements-dev.txt          # dependencias de datos y entrenamiento
├── LICENSE                       # licencia MIT del código
└── .streamlit/config.toml        # tema de la app
```

---

## Reproducir el proyecto

### 1. Entorno

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

### 2. Datos (opcional, requiere ≈43 GB)

```bash
# Primera tanda de 200 pacientes
python -m src.datos.seleccion
python -m src.datos.descargar seleccion/seleccion_idc.csv

# Segunda tanda de 200 pacientes distintos
python -m src.datos.ampliar
python -m src.datos.descargar seleccion/seleccion_nueva_idc.csv

# DICOM -> PNG 256x512
python -m src.datos.procesar seleccion/seleccion_idc.csv
python -m src.datos.procesar seleccion/seleccion_nueva_idc.csv
```

Los CSV de selección ya están incluidos en `seleccion/`, así que se puede saltar la
generación y descargar directamente.

### 3. Entrenamiento y evaluación

```bash
python -m src.modelo.validacion_cruzada   # 5-fold sobre train+val, elige época y umbral
python -m src.modelo.entrenar             # reentrena con train+val esas épocas
python -m src.modelo.evaluar_test         # evalúa el test una sola vez
python -m src.modelo.crear_ejemplos       # prepara la galería de la app
python -m src.modelo.informe              # actualiza la tabla de resultados del README
```

### 4. App

```bash
streamlit run app/streamlit_app.py
```

Se abre en `http://localhost:8501`.

---

## Desplegar en Streamlit Cloud

La app ya está publicada en
<https://oncopet-vmeierdeyvwenkrrofguu2.streamlit.app/> desde el repositorio
`Silvia-ux-blip/oncopet`. Para replicarla desde cero:

1. Crea un repositorio **público** en GitHub (por ejemplo, `oncopet`) y sube este
   proyecto. Como el historial ya está creado en local, basta con:

   ```bash
   git remote add origin https://github.com/<usuario>/oncopet.git
   git branch -M main
   git push -u origin main
   ```

2. Entra en [share.streamlit.io](https://share.streamlit.io/) con la cuenta de GitHub.
3. **New app** → elige repositorio, rama `main` y fichero principal
   `app/streamlit_app.py`.
4. En *Advanced settings*, selecciona Python 3.12 (también funciona con 3.13).
5. **Deploy**. La primera compilación tarda unos minutos porque instala PyTorch (wheel
   de CPU, ~200 MB).

Cada vez que se suba un commit a `main`, Streamlit Cloud reinstala y actualiza la app
automáticamente. Ese enlace es el que se comparte con los examinadores: no necesitan
cuenta ni instalar nada.

> El modelo pesa ≈43 MB. GitHub permite archivos de hasta 100 MB por `git push`, pero la
> subida por la web tiene un límite de 25 MB: **usa `git push`**, no arrastres el modelo
> desde el navegador.

> `requirements.txt` fuerza el wheel de CPU de PyTorch para evitar dependencias CUDA y
> mantener el despliegue ligero. Usa `torch 2.7.1`, que tiene ruedas para Python 3.12 y
> 3.13, de modo que la app compila sea cual sea la versión que elija la plataforma.

---

## Limitaciones y uso responsable

- **Muestra pequeña:** 400 pacientes. Suficiente para una prueba de concepto, no para
  conclusiones clínicas.
- **Un solo centro y escáner:** Hospital Universitario de Tubinga, Siemens Biograph mCT.
  El modelo puede aprender particularidades del equipo o del protocolo.
- **Sin validación externa:** no se ha probado en una cohorte independiente.
- **Solo PET y solo 2D:** se usa una proyección MIP coronal; no se aprovecha el CT ni el
  volumen completo.
- **Una única clase “cáncer”:** melanoma, linfoma y pulmón se agrupan; el modelo no
  distingue el tipo de tumor.
- **Posibles atajos:** aunque se filtraron estudios de cuerpo entero, el modelo podría
  apoyarse en características del paciente o del escaneo poco relacionadas con el tumor.
- **Dependencia del preprocesado:** la imagen debe generarse con el mismo pipeline. Otra
  imagen produce resultados sin sentido.
- **No es un dispositivo médico.** No debe usarse con datos clínicos reales en la demo
  pública ni para tomar decisiones.

---

## Cita y licencia

Si usas este proyecto o los datos, cita la colección original:

```bibtex
@misc{fdg_pet_ct_lesions,
  title        = {FDG-PET-CT-Lesions},
  howpublished = {Imaging Data Commons (IDC) / The Cancer Imaging Archive (TCIA)},
  doi          = {10.7937/gkr0-xv29},
  url          = {https://doi.org/10.7937/gkr0-xv29},
  note         = {Datos adquiridos en el Hospital Universitario de Tubinga;
                  usados en el reto autoPET (MICCAI 2022)}
}
```

- **Datos:** CC BY 4.0 (versión anonimizada de TCIA/IDC).
- **Código:** licencia MIT (ver [`LICENSE`](LICENSE)).
- **Modelo:** entrenado con los datos anteriores; uso exclusivamente académico.

---

Proyecto de fin de carrera · 2026. Hecho con PyTorch, torchvision y Streamlit.
