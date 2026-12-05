"""Aplicación de presentación: streamlit run streamlit_app.py."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Olist | Predicción de entregas", page_icon="📦", layout="wide")

@st.cache_resource
def load_artifacts():
    summary = json.loads((ROOT / "results/metrics.json").read_text(encoding="utf-8"))
    chosen = summary["selected"]
    return summary, joblib.load(ROOT / f"models/{chosen['classifier']}.joblib"), joblib.load(ROOT / f"models/{chosen['regressor']}.joblib")

summary, classifier, regressor = load_artifacts()
st.title("Predicción de entregas con Olist")
st.caption("Charly Carlos Mayhua Martínez · SENATI · Seminario de Complementación Práctica")
st.write("Dos tareas: clasificar retrasos y estimar días de entrega. Modelos entrenados con datos históricos de Brasil.")
simulate, results, method = st.tabs(["Simulador", "Resultados", "Método e informe"])
with simulate:
    categories = classifier.named_steps['pre'].named_transformers_['cat'].categories_
    with st.form("pedido"):
        a,b,c = st.columns(3)
        customer_state = a.selectbox("Estado del cliente", categories[0], index=list(categories[0]).index('SP'))
        seller_state = b.selectbox("Estado del vendedor principal", categories[1], index=list(categories[1]).index('SP'))
        category = c.selectbox("Categoría principal", categories[2], index=list(categories[2]).index('health_beauty'))
        price=a.number_input("Precio total (R$)",min_value=0.01,value=140.0)
        freight=b.number_input("Flete total (R$)",min_value=0.0,value=25.0)
        promised_days=c.number_input("Plazo prometido (días)",min_value=0,max_value=100,value=24)
        items=a.number_input("Cantidad de artículos",min_value=1,max_value=100,value=1)
        sellers=b.number_input("Cantidad de vendedores",min_value=1,max_value=100,value=1)
        weight_kg=c.number_input("Peso total (kg)",min_value=0.001,value=1.2,format="%.3f")
        volume_l=a.number_input("Volumen total (litros)",min_value=0.001,value=8.0,format="%.3f")
        month=b.selectbox("Mes de compra",range(1,13),index=4)
        weekday=c.selectbox("Día de compra",range(7),index=2,format_func=lambda d:['Lunes','Martes','Miércoles','Jueves','Viernes','Sábado','Domingo'][d])
        st.caption("La categoría y el origen representan el artículo de mayor precio. Las medidas corresponden al total del pedido.")
        submitted=st.form_submit_button("Estimar entrega",type="primary")
    if submitted:
        if sellers>items:
            st.error("La cantidad de vendedores no puede superar la de artículos.")
        else:
            x=pd.DataFrame([dict(price=price,freight=freight,items=items,sellers=sellers,weight_kg=weight_kg,volume_l=volume_l,promised_days=promised_days,month=month,weekday=weekday,customer_state=customer_state,seller_state=seller_state,category=category)])
            score=float(classifier.predict_proba(x)[0,1]); days=max(0,float(regressor.predict(x)[0]))
            threshold=summary['models'][summary['selected']['classifier']]['threshold']
            a,b,c=st.columns(3)
            a.metric("Clasificación","Tardía" if score>=threshold else "Puntual")
            b.metric("Días estimados",f"{days:.1f}")
            c.metric("Puntaje de retraso",f"{score*100:.1f} / 100")
            st.caption(f"Umbral: {threshold:.3f}. El puntaje no es una probabilidad calibrada. Los modelos son independientes y no garantizan una fecha de entrega.")
with results:
    st.subheader("Comparación sobre pedidos posteriores al entrenamiento")
    st.dataframe(pd.read_csv(ROOT/'results/comparison.csv').round(4),hide_index=True)
    st.write("Seleccionados por validación:", {k:summary['models'][v]['name'] for k,v in summary['selected'].items()})
    st.warning("La clasificación presenta rendimiento limitado y numerosas falsas alertas. Consulte precisión, recall y F1; la exactitud aislada no describe la detección de atrasos.")
    st.json(summary['baselines'])
    for name in ['01_datos.png','02_clasificacion.png','03_regresion.png']:
        st.image(str(ROOT/'results/figures'/name))
with method:
    st.write("Seis tablas de Kaggle, una fila por pedido. División temporal aproximada 70/15/15 y uso exclusivo de etiquetas conocidas antes de cada corte. Imputación, escalado y one-hot se ajustan dentro del pipeline.")
    st.write("Datos de 2016–2018, condicionados a pedidos entregados. No predice cancelaciones ni demuestra rendimiento actual. El informe incluido documenta también la interfaz web original; esta versión usa directamente los mismos modelos de Python.")
    st.download_button("Descargar informe PDF",(ROOT/'docs/Informe_Olist.pdf').read_bytes(),file_name='Informe_Olist.pdf',mime='application/pdf')
    st.markdown("Fuente: [Olist en Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). Versión 2. Datos y derivados: CC BY-NC-SA 4.0. Uso académico.")
