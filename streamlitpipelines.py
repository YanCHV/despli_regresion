from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
MODELO = BASE / "Modelopipeline.joblib"

st.set_page_config(page_title="PUNKU Áncash - Regresión", page_icon="📶")
st.title("Predicción de conexiones de Internet fijo en Áncash")
st.caption("Modelo de regresión con datos PUNKU–OSIPTEL")

if not MODELO.exists():
    st.error("No existe modelos/Modelopipeline.joblib. Ejecuta todas las celdas de entrenamiento.ipynb.")
    st.stop()

artefacto = joblib.load(MODELO)
pipeline = artefacto["pipeline"]
datos = pd.DataFrame(artefacto.get("historico_modelado", []))
modelado = datos.copy()

def opciones(columna):
    return artefacto.get("opciones", {}).get(columna, sorted(datos[columna].dropna().astype(str).unique().tolist()))

def periodo_legible(valor):
    meses = {3: "marzo", 6: "junio", 9: "septiembre", 12: "diciembre"}
    periodo = pd.Period(str(valor), freq="M")
    return f"{meses.get(periodo.month, periodo.month)} de {periodo.year}"

st.info(
    f"Último dato: {periodo_legible(artefacto['periodo_ultimo_dato'])}. "
    f"Estimación siguiente: {periodo_legible(artefacto['periodo_siguiente_estimable'])}. "
    "Los datos recientes son trimestrales."
)

empresa = st.selectbox("Empresa operadora", opciones("empresa"))
tecnologia = st.selectbox("Tecnología", opciones("tecnologia"))
segmento = st.selectbox("Segmento", opciones("segmento"))
rango = st.selectbox("Rango de velocidad de bajada", opciones("rango_velocidad"))

filtro = modelado[
    (modelado["empresa"] == empresa) &
    (modelado["tecnologia"] == tecnologia) &
    (modelado["segmento"] == segmento) &
    (modelado["rango_velocidad"] == rango)
].sort_values("periodo") if not modelado.empty else pd.DataFrame()

if not filtro.empty:
    ultimo = filtro.iloc[-1]
    valores = [float(ultimo.get(f"lag_{i}", 0) or 0) for i in range(1, 5)]
else:
    valores = [0.0] * 4

st.subheader("Información histórica")
st.caption("El modelo utiliza los cuatro trimestres anteriores para estimar el siguiente trimestre.")
c1, c2 = st.columns(2)
with c1:
    anterior = st.number_input("Conexiones del trimestre anterior", min_value=0.0, value=valores[0], step=1.0)
    hace_2 = st.number_input("Conexiones de hace 2 trimestres", min_value=0.0, value=valores[1], step=1.0)
with c2:
    hace_3 = st.number_input("Conexiones de hace 3 trimestres", min_value=0.0, value=valores[2], step=1.0)
    hace_4 = st.number_input("Conexiones de hace 4 trimestres", min_value=0.0, value=valores[3], step=1.0)

siguiente = pd.Period(artefacto["periodo_ultimo_dato"], freq="M") + 3
entrada = pd.DataFrame([{
    "empresa": empresa, "tecnologia": tecnologia, "segmento": segmento,
    "departamento": "ANCASH", "rango_velocidad": rango,
    "anio_objetivo": siguiente.year, "trimestre_objetivo": siguiente.quarter,
    "lag_1": anterior, "lag_2": hace_2, "lag_3": hace_3, "lag_4": hace_4,
}])

if st.button("Predecir siguiente trimestre", type="primary"):
    prediccion = max(0.0, float(pipeline.predict(entrada)[0]))
    st.success(f"Estimación para {periodo_legible(siguiente)}: **{prediccion:,.0f} conexiones**")
    st.caption("Resultado académico; no reemplaza la cifra oficial de OSIPTEL.")

with st.expander("Ver histórico explicado"):
    if filtro.empty:
        st.warning("No existe esta combinación en el histórico modelado.")
    else:
        tabla = filtro[["periodo", "conexiones", "lag_1", "lag_2", "lag_3", "lag_4"]].tail(16).copy()
        tabla["periodo"] = tabla["periodo"].map(periodo_legible)
        tabla = tabla.rename(columns={
            "periodo": "Periodo", "conexiones": "Conexiones observadas",
            "lag_1": "1 trimestre anterior", "lag_2": "2 trimestres anteriores",
            "lag_3": "3 trimestres anteriores", "lag_4": "4 trimestres anteriores",
        })
        st.dataframe(tabla, use_container_width=True, hide_index=True)
