"""Aplicación Streamlit: clasificador de cáncer en PET-CT.

Ejecutar en local:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import random
import sys
import threading
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import EJEMPLOS, MODELO, RESULTADOS
from src.modelo.arquitectura import cargar_modelo
from src.modelo.datos import transformaciones
from src.modelo.grad_cam import GradCAM

st.set_page_config(
    page_title="OncoPET · Detección asistida de cáncer",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

VERDE = "#1e8449"
ROJO = "#c0392b"

st.markdown("""
<style>
    .titulo {font-size: 2.2rem; font-weight: 700; margin-bottom: 0;}
    .subtitulo {color: #666; font-size: 1.05rem; margin-top: 0;}
    .tarjeta {background: #f7f7f9; border-radius: 14px; padding: 1.2rem 1.4rem;
              border: 1px solid #e6e6ea;}
    .prob {font-size: 3rem; font-weight: 800; line-height: 1;}
    .barra {background: #e9e9ee; border-radius: 10px; height: 16px; overflow: hidden;}
    .barra > div {height: 16px; border-radius: 10px;}
    .aviso {background: #fff4e5; border-left: 5px solid #e67e22; padding: 0.8rem 1rem;
            border-radius: 6px; font-size: 0.95rem;}
    .ok {color: #1e8449; font-weight: 700;}
    .mal {color: #c0392b; font-weight: 700;}
    div[data-testid="stButton"] > button {
        border-radius: 9px;
        border: 1px solid #d9d9e0;
        font-weight: 600;
    }
    div[data-testid="stButton"] > button:hover {
        border-color: #c0392b;
        color: #c0392b;
    }
</style>
""", unsafe_allow_html=True)


# ----------------------------- carga de recursos -----------------------------
@st.cache_resource
def obtener_modelo():
    return cargar_modelo(MODELO)


@st.cache_data(ttl=60)
def leer_json(ruta: str):
    p = Path(ruta)
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data
def listar_ejemplos():
    salida = []
    for clase in ("positivo", "negativo"):
        for ruta in sorted((EJEMPLOS / clase).glob("*.png")):
            salida.append({"ruta": str(ruta), "clase": clase, "nombre": ruta.stem})
    return salida


TF = transformaciones(False)
_BLOQUEO_CAM = threading.Lock()


def predecir(imagen: Image.Image) -> float:
    x = TF(imagen.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        return float(torch.sigmoid(obtener_modelo()(x)).item())


def mapa_gradcam(imagen: Image.Image) -> np.ndarray:
    x = TF(imagen.convert("RGB")).unsqueeze(0)
    with _BLOQUEO_CAM:
        motor = GradCAM(obtener_modelo())
        try:
            cam = motor(x)
        finally:
            motor.cerrar()
    base = np.asarray(imagen.convert("RGB").resize((cam.shape[1], cam.shape[0])),
                      dtype=np.float32) / 255.0
    color = plt.get_cmap("jet")(cam)[..., :3]
    return np.clip(0.55 * base + 0.45 * color, 0, 1)


def umbral_actual() -> float:
    metrics = leer_json(str(RESULTADOS / "metrics.json"))
    if metrics and "umbral" in metrics:
        return float(metrics["umbral"])
    cv = leer_json(str(RESULTADOS / "cv_resumen.json"))
    if cv and "umbral" in cv:
        return float(cv["umbral"])
    return 0.5


# ------------------------------- componentes --------------------------------
def barra_prob(prob: float, umbral: float) -> None:
    color = ROJO if prob >= umbral else VERDE
    st.markdown(f"""
    <div class="tarjeta">
        <div style="color:#666;font-size:0.9rem;text-transform:uppercase;
                    letter-spacing:0.08em;">Probabilidad de cáncer</div>
        <div class="prob" style="color:{color};">{prob:.1%}</div>
        <div class="barra" style="margin-top:0.7rem;">
            <div style="width:{prob * 100:.1f}%;background:{color};"></div>
        </div>
        <div style="color:#777;font-size:0.85rem;margin-top:0.5rem;">
            Umbral de decisión: {umbral:.0%}
        </div>
    </div>
    """, unsafe_allow_html=True)


def mostrar_resultado(imagen: Image.Image, etiqueta_real: str | None) -> None:
    umbral = umbral_actual()
    prob = predecir(imagen)
    positivo = prob >= umbral

    st.divider()
    izq, der = st.columns([1.1, 1], gap="large")

    with izq:
        st.image(imagen, caption="Imagen analizada (MIP coronal)", width=300)

    with der:
        barra_prob(prob, umbral)
        if positivo:
            st.markdown("### 🟥 Señales compatibles con **cáncer**")
            st.write("El modelo encuentra patrones similares a los de los casos oncológicos "
                     "de su entrenamiento.")
        else:
            st.markdown("### 🟩 **No** se detectan señales claras de cáncer")
            st.write("El modelo no encuentra patrones compatibles con los casos oncológicos "
                     "de su entrenamiento.")

        if etiqueta_real:
            acierto = (etiqueta_real == "positivo") == positivo
            clase = "con cáncer" if etiqueta_real == "positivo" else "sin cáncer"
            if acierto:
                st.markdown(f"<span class='ok'>✓ Coincide con el diagnóstico real "
                            f"({clase}).</span>", unsafe_allow_html=True)
            else:
                st.markdown(f"<span class='mal'>✗ No coincide con el diagnóstico real "
                            f"({clase}).</span>", unsafe_allow_html=True)

    ver_cam = st.checkbox("Mostrar mapa de atención (Grad-CAM)", value=False)
    if ver_cam:
        st.caption("El Grad-CAM resalta las zonas de la imagen que más han influido en la "
                   "predicción. No es una segmentación del tumor.")
        st.image(mapa_gradcam(imagen), caption="Mapa de atención", width=300)

    with st.expander("¿Qué significa este resultado?"):
        st.markdown(f"""
        El modelo devuelve una **probabilidad** de que la imagen corresponda a un paciente
        con cáncer. Si supera el umbral de **{umbral:.0%}**, se muestra como positivo.

        - Una probabilidad alta **no es un diagnóstico**.
        - El umbral se eligió en la validación cruzada para equilibrar sensibilidad y
          especificidad.
        - El sistema solo debe usarse con imágenes preparadas como las de ejemplo
          (MIP coronal de cuerpo entero, escala de SUV fija).
        """)


POR_CLASE_GALERIA = 6


def seleccion_aleatoria(ejemplos: list[dict]) -> list[dict]:
    """Elige unos pocos casos de cada clase y los mezcla."""
    rng = random.Random()
    elegidos: list[dict] = []
    for clase in ("positivo", "negativo"):
        grupo = [e for e in ejemplos if e["clase"] == clase]
        elegidos += rng.sample(grupo, min(POR_CLASE_GALERIA, len(grupo)))
    rng.shuffle(elegidos)
    return elegidos


def galeria() -> None:
    ejemplos = listar_ejemplos()
    if not ejemplos:
        st.info("Todavía no hay casos de ejemplo en la carpeta `ejemplos/`.")
        return

    if "galeria" not in st.session_state:
        st.session_state["galeria"] = seleccion_aleatoria(ejemplos)
    casos = st.session_state["galeria"]

    st.write("Casos reales del conjunto de test. El modelo no los usó para entrenar y el "
             "diagnóstico no se muestra hasta que analices el caso:")
    columnas = st.columns(6, gap="small")
    for i, caso in enumerate(casos, start=1):
        with columnas[(i - 1) % 6]:
            with st.container(border=True):
                st.image(caso["ruta"], use_container_width=True)
                st.caption(f"Caso {i:02d}")
                if st.button("Analizar", key=f"elegir_{caso['nombre']}",
                             use_container_width=True):
                    st.session_state["seleccion"] = caso["ruta"]
                    st.session_state["clase_real"] = caso["clase"]
                    st.session_state["nombre_caso"] = f"Caso {i:02d}"
                    st.rerun()

    if st.button("🔄 Ver otros casos"):
        st.session_state.pop("galeria", None)
        st.rerun()

    st.caption("Solo se muestran casos ya preparados con el mismo procesado que usa el "
               "modelo (MIP coronal de cuerpo entero, 256×512).")


# --------------------------------- páginas ----------------------------------
def pagina_demo() -> None:
    st.subheader("Prueba el clasificador")

    if not st.session_state.get("seleccion"):
        st.write("Elige uno de los casos preparados. Son pacientes reales del conjunto de "
                 "test, así que el modelo nunca los ha visto al entrenar.")
        galeria()
        with st.expander("¿Por qué no puedo subir mi propia imagen?"):
            st.markdown("""
            El modelo no analiza una radiografía ni una captura cualquiera: espera una
            imagen PET de cuerpo entero **ya procesada** (proyección MIP coronal, 4 mm por
            píxel, escala de SUV 0–10 y lienzo de 256×512 píxeles).

            Una imagen descargada de internet suele estar recortada, tener otra escala o
            incluir texto y bordes. Aunque el caso fuese evidente, el resultado sería
            engañoso. Por eso la demo solo admite los casos preparados.
            """)
        return

    seleccion = st.session_state["seleccion"]
    imagen = Image.open(seleccion).convert("RGB")
    etiqueta = st.session_state.get("clase_real")
    nombre = st.session_state.get("nombre_caso")
    if nombre:
        st.caption(f"Analizando {nombre}")
    mostrar_resultado(imagen, etiqueta)
    if st.button("← Elegir otro caso"):
        st.session_state.pop("seleccion", None)
        st.session_state.pop("clase_real", None)
        st.session_state.pop("nombre_caso", None)
        st.rerun()


def pagina_como_funciona() -> None:
    st.subheader("Cómo funciona")
    st.markdown("""
    El sistema analiza una **imagen 2D del cuerpo entero** obtenida a partir de un estudio
    PET-CT y estima la probabilidad de que el paciente tenga lesiones cancerosas.

    **1. Del DICOM a una imagen**
    Se leen los cortes PET, se calcula el **SUV** (una medida de captación del trazador
    ajustada por peso y dosis) y se proyecta el volumen en una **MIP coronal**: para cada
    punto se queda con el valor máximo a lo largo de la profundidad. Así el cuerpo entero
    cabe en una sola imagen.

    **2. Normalización**
    La imagen se reescala a una resolución física fija (4 mm/píxel), se recorta el fondo y
    se centra en un lienzo de **256×512** píxeles con una escala de SUV de 0 a 10.

    **3. Clasificación**
    Una **ResNet18** preentrenada en ImageNet se ajusta con las imágenes del estudio. La
    última capa se sustituye por una única salida que, tras una sigmoide, se interpreta
    como probabilidad de cáncer.

    **4. Decisión**
    Se compara la probabilidad con un **umbral** elegido en la validación cruzada. El
    umbral no es 0,5 por defecto: se optimiza para equilibrar sensibilidad y especificidad.
    """)

    st.markdown("### Datos")
    st.markdown("""
    - **Fuente:** colección pública *FDG-PET-CT-Lesions* del Imaging Data Commons (IDC),
      Hospital Universitario de Tubinga.
    - **Pacientes:** 400 (200 con cáncer y 200 sin cáncer), un estudio por paciente.
    - **Cánceres:** melanoma, linfoma y cáncer de pulmón no microcítico.
    - **Partición:** 70 % entrenamiento, 15 % validación, 15 % test, siempre por paciente.
    - **Test:** 60 pacientes que no se usan en entrenamiento ni en la elección del umbral.
    """)

    st.markdown("### Entrenamiento")
    st.markdown("""
    - ResNet18 preentrenada, pérdida BCE, Adam con `lr=1e-4`.
    - Aumentos suaves: rotación ±5°, traslación, escala y volteo horizontal.
    - **Validación cruzada 5-fold** sobre train+val para estimar el rendimiento y elegir
      la época y el umbral.
    - El conjunto de **test se evalúa una sola vez**, al final.
    """)


def pagina_resultados() -> None:
    st.subheader("Resultados del modelo")
    metrics = leer_json(str(RESULTADOS / "metrics.json"))
    if not metrics:
        st.info("Las métricas aparecerán aquí cuando termine la evaluación del test.")
        return

    m = metrics["en_umbral"]
    cols = st.columns(5)
    cols[0].metric("AUC (test)", f"{metrics['auc']:.3f}",
                   help=f"IC 95 %: {metrics['auc_ic95'][0]:.2f}–{metrics['auc_ic95'][1]:.2f}")
    cols[1].metric("Sensibilidad", f"{m['sensibilidad']:.1%}")
    cols[2].metric("Especificidad", f"{m['especificidad']:.1%}")
    cols[3].metric("Acierto", f"{m['accuracy']:.1%}")
    cols[4].metric("Casos test", f"{metrics['n']}")

    st.caption(
        f"Umbral de decisión: {metrics['umbral']:.2f} · "
        f"{metrics['n_positivos']} con cáncer y {metrics['n_negativos']} sin cáncer · "
        f"AUC con IC 95 %: {metrics['auc']:.3f} "
        f"({metrics['auc_ic95'][0]:.3f}–{metrics['auc_ic95'][1]:.3f})"
    )
    st.caption("El conjunto de test se evaluó una única vez, al final del desarrollo.")

    cv = metrics.get("validacion_cruzada")
    if cv:
        st.markdown("### Validación cruzada (train + val)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("AUC global (OOF)", f"{cv['auc_oof']:.3f}",
                  help=f"IC 95 %: {cv['auc_ic95'][0]:.2f}–{cv['auc_ic95'][1]:.2f}")
        if "auc_folds_media" in cv:
            c2.metric("AUC por fold", f"{cv['auc_folds_media']:.3f}",
                      help=f"Media ± desviación: {cv['auc_folds_media']:.3f} ± "
                           f"{cv['auc_folds_de']:.3f}")
        c3.metric("Sensibilidad", f"{cv['sensibilidad']:.1%}")
        c4.metric("Especificidad", f"{cv['especificidad']:.1%}")
        st.caption(f"Mejor época: {cv['mejor_epoca']} · {cv['folds']} folds · "
                   f"{cv['n']} pacientes")

    st.markdown("### Curvas y matrices")
    a, b = st.columns(2)
    for col, nombre, titulo in [
        (a, "roc_test.png", "ROC · test"),
        (b, "confusion_test.png", "Matriz de confusión · test"),
        (a, "distribucion_test.png", "Distribución de probabilidades · test"),
        (b, "roc_cv.png", "ROC · validación cruzada"),
    ]:
        ruta = RESULTADOS / nombre
        if ruta.exists():
            col.image(str(ruta), caption=titulo, use_container_width=True)

    ruta_cam = RESULTADOS / "gradcam_test.png"
    if ruta_cam.exists():
        st.markdown("### Dónde mira el modelo")
        st.image(str(ruta_cam), caption="Ejemplos de Grad-CAM (aciertos y errores)",
                 use_container_width=True)


def pagina_limitaciones() -> None:
    st.subheader("Limitaciones y uso responsable")
    st.markdown("""
    <div class="aviso">
    <b>Esto es una demostración académica, no un dispositivo médico.</b>
    No sirve para diagnosticar, descartar ni tomar decisiones clínicas. Cualquier resultado
    debe ser revisado por un profesional sanitario.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Limitaciones del estudio")
    st.markdown("""
    - **Muestra pequeña:** 400 pacientes. Es suficiente para una prueba de concepto, pero
      no para conclusiones clínicas firmes.
    - **Un solo centro y escáner:** todas las imágenes provienen del Hospital Universitario
      de Tubinga (Siemens Biograph mCT). El modelo puede aprender particularidades del
      equipo o del protocolo y no generalizar a otros hospitales.
    - **Sin validación externa:** no se ha probado en una cohorte independiente.
    - **Solo PET:** se usa una proyección 2D del PET; no se aprovecha el CT ni la información
      3D completa.
    - **Clases agrupadas:** melanoma, linfoma y cáncer de pulmón se tratan como una única
      clase “cáncer”. El modelo no distingue el tipo de tumor.
    - **Posibles atajos:** aunque se filtraron estudios de cuerpo entero para evitar el
      sesgo de “cuerpo cortado = negativo”, el modelo podría apoyarse en características
      del paciente o del escaneo poco relacionadas con el tumor.
    - **Dependencia del preprocesado:** la imagen debe generarse exactamente con el mismo
      pipeline (SUV, MIP coronal, 256×512). Otra imagen produce resultados sin sentido.
    """)

    st.markdown("### Buenas prácticas")
    st.markdown("""
    - Usar el resultado como una señal de apoyo, nunca como diagnóstico.
    - Revisar siempre con un especialista y con el estudio completo.
    - No introducir datos clínicos reales de pacientes en la demo pública.
    """)


# ---------------------------------- layout ----------------------------------
with st.sidebar:
    st.markdown("## 🩺 OncoPET")
    st.caption("Detección asistida de cáncer en PET")
    pagina = st.radio("Sección", ["Demo", "Cómo funciona", "Resultados", "Limitaciones"])
    st.divider()
    st.markdown("""
    <div class="aviso">
    Demostración académica.<br>
    <b>No es un dispositivo médico.</b>
    </div>
    """, unsafe_allow_html=True)
    st.divider()
    st.caption("Proyecto de fin de carrera · 2026")

st.markdown('<p class="titulo">OncoPET</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitulo">Detección asistida de cáncer en PET de cuerpo entero '
            'con aprendizaje profundo</p>', unsafe_allow_html=True)
st.write("")

if pagina == "Demo":
    pagina_demo()
elif pagina == "Cómo funciona":
    pagina_como_funciona()
elif pagina == "Resultados":
    pagina_resultados()
else:
    pagina_limitaciones()

st.divider()
st.caption("Fuente de datos: FDG-PET-CT-Lesions (Imaging Data Commons, Hospital "
           "Universitario de Tubinga). Uso educativo.")
