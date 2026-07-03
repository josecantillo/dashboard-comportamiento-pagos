"""
Dashboard de análisis y predicción del comportamiento de pagos.

Analiza el histórico de facturas por cliente y periodo, calcula indicadores de
efectividad de pago y entrena un modelo para estimar la probabilidad de pago del
próximo periodo. Dominio genérico (facturación / cobranza), sin datos reales.

Ejecutar:  streamlit run app.py
"""
import datetime
from io import BytesIO

import pandas as pd
import plotly.express as px
import pyarrow.parquet as pq
import streamlit as st
from sklearn.ensemble import RandomForestClassifier

pd.options.mode.chained_assignment = None

# Estados de factura que se consideran "pago realizado"
ESTADOS_PAGADOS = {"Pagada", "Pago parcial", "Pagada anticipada"}
COLS_REQUERIDAS = ["ESTADO_FACTURA", "PERIODO", "CLIENTE_ID"]

st.set_page_config(layout="wide", page_title="Análisis Predictivo de Pagos")
st.title("📊 Análisis Predictivo de Comportamiento de Pagos")
st.markdown(
    "**Análisis histórico y predictivo del pago de facturas por cliente.**  \n"
    "*Carga un archivo Parquet con el histórico de facturación.*"
)


@st.cache_data
def cargar_datos(file_buffer):
    try:
        df = pq.read_table(file_buffer).to_pandas()
    except Exception as e:
        st.error(f"Error al cargar datos: {e}")
        return None
    faltantes = [c for c in COLS_REQUERIDAS if c not in df.columns]
    if faltantes:
        st.error(f"Columnas faltantes: {', '.join(faltantes)}")
        return None
    df["PAGO_REALIZADO"] = df["ESTADO_FACTURA"].isin(ESTADOS_PAGADOS)
    return df


uploaded_file = st.sidebar.file_uploader("📥 Subir archivo Parquet", type=["parquet"])

if not uploaded_file:
    st.info("Sube un archivo Parquet para comenzar. Puedes generar uno de ejemplo con "
            "`python generar_datos_ejemplo.py`.")
    st.stop()

df = cargar_datos(BytesIO(uploaded_file.getvalue()))
if df is None:
    st.stop()

st.sidebar.success(f"Datos cargados: {len(df):,} registros")

df["PERIODO"] = pd.to_numeric(df["PERIODO"], errors="coerce")
df = df.dropna(subset=["PERIODO"])
df["PERIODO"] = df["PERIODO"].astype(int)

# Una factura por cliente y periodo
df_unique = df.drop_duplicates(subset=["CLIENTE_ID", "PERIODO"])

# ---------------------------------------------------------------- Filtros
with st.sidebar:
    st.header("🔎 Filtros")
    periodos = sorted(df_unique["PERIODO"].unique())
    periodo_min, periodo_max = st.select_slider(
        "Rango de periodos:", options=periodos, value=(min(periodos), max(periodos))
    )
    segmento_sel = categoria_sel = None
    if "SEGMENTO" in df.columns:
        segmento_sel = st.selectbox("Segmento:", ["Todos"] + list(df["SEGMENTO"].dropna().unique()))
    if "CATEGORIA" in df.columns:
        categoria_sel = st.selectbox("Categoría:", ["Todas"] + list(df["CATEGORIA"].dropna().unique()))

df_f = df_unique[(df_unique["PERIODO"] >= periodo_min) & (df_unique["PERIODO"] <= periodo_max)]
if segmento_sel and segmento_sel != "Todos":
    df_f = df_f[df_f["SEGMENTO"] == segmento_sel]
if categoria_sel and categoria_sel != "Todas":
    df_f = df_f[df_f["CATEGORIA"] == categoria_sel]

# ---------------------------------------------------------------- KPIs
total_clientes = df_unique["CLIENTE_ID"].nunique()
total_facturas = len(df_unique)
promedio_periodo = int(round(total_facturas / df_unique["PERIODO"].nunique()))
pagos = int(df_unique["PAGO_REALIZADO"].sum())
efectividad = round(pagos / total_facturas * 100, 2)

c1, c2, c3 = st.columns(3)
c1.metric("Clientes Únicos", f"{total_clientes:,}")
c1.metric("Total Facturas", f"{total_facturas:,}")
c2.metric("Promedio x Periodo", f"{promedio_periodo:,}")
c2.metric("Pagos Realizados", f"{pagos:,}")
c3.metric("% Efectividad", f"{efectividad}%")
c3.metric("% No Pago", f"{round(100 - efectividad, 2)}%")

# ---------------------------------------------------------------- 1. Por periodo
st.header("1. Comportamiento por periodo")
df_f["PAGO_REALIZADO"] = df_f["PAGO_REALIZADO"].astype(int)
resumen = (df_f.groupby(["PERIODO", "PAGO_REALIZADO"], as_index=False).size()
           .pivot(index="PERIODO", columns="PAGO_REALIZADO", values="size")
           .fillna(0).astype(int)
           .rename(columns={0: "No Pagadas", 1: "Pagadas"}).reset_index())
resumen_m = resumen.melt(id_vars="PERIODO", value_vars=[c for c in ("Pagadas", "No Pagadas") if c in resumen],
                         var_name="Estado", value_name="Cantidad")
st.plotly_chart(px.bar(resumen_m, x="PERIODO", y="Cantidad", color="Estado", barmode="group",
                       title="Facturas pagadas vs. no pagadas por periodo"),
                use_container_width=True)

# ---------------------------------------------------------------- 2. Extremos
st.header("2. Clientes con comportamiento extremo")
comp = df_unique.groupby("CLIENTE_ID").agg(
    Periodos_Totales=("PERIODO", "count"), Pagadas=("PAGO_REALIZADO", "sum")).reset_index()
comp["Efectividad"] = (comp["Pagadas"] / comp["Periodos_Totales"] * 100).round(1)
c4, c5 = st.columns(2)
c4.subheader("✅ Siempre pagan")
c4.dataframe(comp[comp["Efectividad"] == 100].sort_values("Periodos_Totales", ascending=False).head(20))
c5.subheader("❌ Nunca pagan")
c5.dataframe(comp[comp["Efectividad"] == 0].sort_values("Periodos_Totales", ascending=False).head(20))

# ---------------------------------------------------------------- 3. Predicción
periodo_objetivo = int(df_unique["PERIODO"].max()) + 1
st.header(f"3. Modelo predictivo de pago para el periodo {periodo_objetivo}")

hist = df_unique.groupby(["CLIENTE_ID", "PERIODO"]).agg(Pago=("PAGO_REALIZADO", "max")).reset_index()
ultimos = hist.loc[hist.groupby("CLIENTE_ID")["PERIODO"].idxmax()].rename(
    columns={"Pago": "Pago_Reciente"})[["CLIENTE_ID", "Pago_Reciente"]]
res = hist.groupby("CLIENTE_ID").agg(
    Periodos_Registrados=("PERIODO", "count"), Periodos_Pagados=("Pago", "sum")).reset_index()
res["Tasa_Historica"] = res["Periodos_Pagados"] / res["Periodos_Registrados"]
comp = res.merge(ultimos, on="CLIENTE_ID", how="left")

X = comp[["Periodos_Registrados", "Tasa_Historica", "Pago_Reciente"]]
y = (comp["Tasa_Historica"] > 0.5).astype(int)
modelo = RandomForestClassifier(n_estimators=100, random_state=42).fit(X, y)
comp[f"Prob_Pago_{periodo_objetivo}"] = modelo.predict_proba(X)[:, 1]

pagaran = int((comp[f"Prob_Pago_{periodo_objetivo}"] >= 0.5).sum())
c6, c7 = st.columns(2)
c6.metric("Clientes que pagarían", f"{pagaran:,}")
c7.metric("Clientes que no pagarían", f"{len(comp) - pagaran:,}")
st.plotly_chart(px.pie(names=["Pagarán", "No pagarán"], values=[pagaran, len(comp) - pagaran],
                       title=f"Predicción de pago para {periodo_objetivo}"),
                use_container_width=True)
st.subheader(f"🔮 Top 20 por probabilidad de pago en {periodo_objetivo}")
st.dataframe(comp.sort_values(f"Prob_Pago_{periodo_objetivo}", ascending=False).head(20).round(3))

# ---------------------------------------------------------------- 4. Por segmento
if "SEGMENTO" in df_unique.columns:
    st.header("4. Efectividad de pago por segmento")
    du = df_unique.copy()
    du["SEGMENTO"] = du["SEGMENTO"].fillna("Desconocido")
    por_cli = du.groupby("CLIENTE_ID").agg(
        SEGMENTO=("SEGMENTO", lambda x: x.mode().iloc[0] if not x.mode().empty else x.iloc[0]),
        Pagos=("PAGO_REALIZADO", "sum")).reset_index()
    por_cli["Con_Pago"] = por_cli["Pagos"] > 0
    rs = por_cli.groupby("SEGMENTO").agg(
        Total=("CLIENTE_ID", "count"), Con_Pago=("Con_Pago", "sum")).reset_index()
    rs["Efectividad"] = (rs["Con_Pago"] / rs["Total"] * 100).round(1)
    rs = rs.sort_values("Total", ascending=False)
    fig = px.bar(rs.head(10), x="Total", y="SEGMENTO", orientation="h", text="Efectividad",
                 title="Top 10 segmentos por número de clientes y % de efectividad",
                 color_discrete_sequence=["#1f77b4"])
    fig.update_traces(texttemplate="%{text}%", textposition="outside")
    fig.update_layout(yaxis=dict(title="Segmento", categoryorder="total ascending"),
                      xaxis_title="Clientes", showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(rs.rename(columns={"Total": "Clientes", "Con_Pago": "Con pago", "Efectividad": "% Efectividad"}))
