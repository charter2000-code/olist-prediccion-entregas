"""Aplicación Olist de SENATI para Streamlit Cloud.

Admite archivos en carpetas (models/, results/, docs/) o en la raíz del
repositorio. Archivos gráficos y el PDF son opcionales para arrancar.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Olist | Predicción de entregas", page_icon="📦", layout="wide")


def buscar_archivo(*rutas):
    """Localiza un recurso tanto en su carpeta habitual como en la raíz."""
    for ruta in rutas:
        archivo = ROOT / ruta
        if archivo.is_file():
            return archivo
    return None


@st.cache_resource
def cargar_modelos():
    ruta_metricas = buscar_archivo("results/metrics.json", "metrics.json")
    if ruta_metricas is None:
        st.error("Falta metrics.json. Súbelo al repositorio de GitHub (raíz o results/).")
        st.stop()
    metricas = json.loads(ruta_metricas.read_text(encoding="utf-8"))
    seleccion = metricas["selected"]
    clasificador_nombre = seleccion["classifier"]
    regresor_nombre = seleccion["regressor"]
    ruta_clasificador = buscar_archivo(f"models/{clasificador_nombre}.joblib", f"{clasificador_nombre}.joblib")
    ruta_regresor = buscar_archivo(f"models/{regresor_nombre}.joblib", f"{regresor_nombre}.joblib")
    if ruta_clasificador is None or ruta_regresor is None:
        faltan = [nombre for nombre, ruta in [(f"{clasificador_nombre}.joblib", ruta_clasificador),
                                                    (f"{regresor_nombre}.joblib", ruta_regresor)] if ruta is None]
        st.error("Faltan modelos entrenados en GitHub: " + ", ".join(faltan))
        st.stop()
    return metricas, joblib.load(ruta_clasificador), joblib.load(ruta_regresor)


summary, classifier, regressor = cargar_modelos()
st.title("Predicción de entregas con Olist")
st.caption("Proyecto final SENATI · Seminario de Complementación Práctica")
st.write("Dos tareas: clasificar retrasos y estimar días de entrega con datos históricos de Brasil.")
simulate, results, method = st.tabs(["Simulador", "Resultados", "Método e informe"])

with simulate:
    categories = classifier.named_steps["pre"].named_transformers_["cat"].categories_

    def indice_opcion(opciones, valor):
        return list(opciones).index(valor) if valor in opciones else 0

    with st.form("pedido"):
        a, b, c = st.columns(3)
        customer_state = a.selectbox("Estado del cliente", categories[0], index=indice_opcion(categories[0], "SP"))
        seller_state = b.selectbox("Estado del vendedor principal", categories[1], index=indice_opcion(categories[1], "SP"))
        category = c.selectbox("Categoría principal", categories[2], index=indice_opcion(categories[2], "health_beauty"))
        price = a.number_input("Precio total (R$)", min_value=0.01, value=140.0)
        freight = b.number_input("Flete total (R$)", min_value=0.0, value=25.0)
        promised_days = c.number_input("Plazo prometido (días)", min_value=0, max_value=100, value=24)
        items = a.number_input("Cantidad de artículos", min_value=1, max_value=100, value=1)
        sellers = b.number_input("Cantidad de vendedores", min_value=1, max_value=100, value=1)
        weight_kg = c.number_input("Peso total (kg)", min_value=0.001, value=1.2, format="%.3f")
        volume_l = a.number_input("Volumen total (litros)", min_value=0.001, value=8.0, format="%.3f")
        month = b.selectbox("Mes de compra", range(1, 13), index=4)
        weekday = c.selectbox("Día de compra", range(7), index=2,
                             format_func=lambda d: ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"][d])
        st.caption("Categoría y origen: artículo de mayor precio. Peso y volumen: totales del pedido.")
        submitted = st.form_submit_button("Estimar entrega", type="primary")

    if submitted:
        if sellers > items:
            st.error("La cantidad de vendedores no puede superar la de artículos.")
        else:
            x = pd.DataFrame([dict(price=price, freight=freight, items=items, sellers=sellers,
                                   weight_kg=weight_kg, volume_l=volume_l, promised_days=promised_days,
                                   month=month, weekday=weekday, customer_state=customer_state,
                                   seller_state=seller_state, category=category)])
            score = float(classifier.predict_proba(x)[0, 1])
            days = max(0, float(regressor.predict(x)[0]))
            threshold = summary["models"][summary["selected"]["classifier"]]["threshold"]
            a, b, c = st.columns(3)
            a.metric("Clasificación", "Tardía" if score >= threshold else "Puntual")
            b.metric("Días estimados", f"{days:.1f}")
            c.metric("Puntaje de retraso", f"{score*100:.1f} / 100")
            st.caption(f"Umbral: {threshold:.3f}. El puntaje no es una probabilidad calibrada. Los dos modelos son independientes.")

with results:
    st.subheader("Comparación sobre pedidos posteriores al entrenamiento")
    ruta_comparacion = buscar_archivo("results/comparison.csv", "comparison.csv")
    if ruta_comparacion is not None:
        st.dataframe(pd.read_csv(ruta_comparacion).round(4), hide_index=True)
    else:
        st.info("comparison.csv aún no está disponible. Se muestran las métricas que sí existen.")
        filas = []
        for clave, resultado in summary["models"].items():
            filas.append({"modelo": resultado["name"], "tipo": resultado["task"], **resultado["test"]})
        st.dataframe(pd.DataFrame(filas), hide_index=True)

    st.write("Seleccionados por validación:",
             {tipo: summary["models"][nombre]["name"] for tipo, nombre in summary["selected"].items()})
    st.warning("La clasificación tiene rendimiento limitado y numerosas falsas alertas. Ver precisión, recall y F1.")
    st.json(summary["baselines"])
    for nombre in ["01_datos.png", "02_clasificacion.png", "03_regresion.png"]:
        ruta_imagen = buscar_archivo(f"results/figures/{nombre}", nombre)
        if ruta_imagen is not None:
            st.image(str(ruta_imagen))

with method:
    st.write("Seis tablas de Kaggle, una fila por pedido. División temporal aproximada 70/15/15. Imputación, escalado y one-hot dentro del pipeline.")
    st.write("Datos históricos de 2016–2018 y solo pedidos entregados. El resultado no demuestra rendimiento actual.")
    ruta_informe = buscar_archivo("docs/Informe_Olist.pdf", "Informe_Olist.pdf", "informe.pdf")
    if ruta_informe is not None:
        st.download_button("Descargar informe PDF", ruta_informe.read_bytes(),
                           file_name="Informe_Olist.pdf", mime="application/pdf")
    else:
        st.info("El informe PDF todavía no está disponible en GitHub.")
    st.markdown("Fuente: [Olist en Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). Uso académico.")
