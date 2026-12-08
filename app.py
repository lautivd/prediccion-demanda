"""App web: subí tus ventas y te digo cuánto comprar.

Uso:  streamlit run app.py
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import modelo

CARPETA = Path(__file__).parent
EJEMPLO = CARPETA / "datos" / "ventas_almacen.csv"

st.set_page_config(page_title="¿Cuánto tengo que comprar?", page_icon="📦", layout="wide")


@st.cache_data(show_spinner="Analizando tus ventas...")
def calcular(contenido: bytes, dias: int):
    from io import BytesIO
    df = modelo.preparar(pd.read_csv(BytesIO(contenido)))
    ev = modelo.evaluar(df)
    pron = modelo.pronosticar(df, dias)
    return df, ev, pron


# ---------------- Barra lateral ----------------
with st.sidebar:
    st.header("Tus datos")
    origen = st.radio("¿Con qué datos?", ["Almacén de ejemplo", "Subir mis ventas (CSV)"])
    contenido = None
    if origen == "Subir mis ventas (CSV)":
        archivo = st.file_uploader("Archivo CSV", type="csv")
        st.caption("Columnas: **fecha, producto, unidades**. Una fila por producto y día.")
        plantilla = "fecha,producto,unidades\n01/03/2025,Yerba mate 1kg,12\n01/03/2025,Leche 1L,25\n"
        st.download_button("Descargar plantilla", plantilla, "plantilla_ventas.csv", "text/csv")
        if archivo:
            contenido = archivo.getvalue()
    else:
        contenido = EJEMPLO.read_bytes()
        st.caption("Ventas simuladas de un almacén de barrio (2024-2025).")
    dias = st.slider("¿Para cuántos días querés comprar?", 7, modelo.HORIZONTE_MAX, 30)

st.title("📦 ¿Cuánto tengo que comprar?")
st.write("Predicción de ventas con inteligencia artificial para comercios: "
         "comprá lo justo, sin quedarte sin stock y sin plata inmovilizada.")

if contenido is None:
    st.info("Subí tu archivo de ventas en la barra de la izquierda para empezar.")
    st.stop()

try:
    df, ev, pron = calcular(contenido, dias)
except ValueError as e:
    st.error(str(e))
    st.stop()

# ---------------- Indicadores ----------------
c1, c2, c3 = st.columns(3)
c1.metric("Error modelo (mes)", f"{ev.error_mes_modelo:.1f}%",
          help="Cuánto se equivoca en el TOTAL vendido en 30 días, en promedio por producto. "
               "Medido con 30 días que el modelo no vio.")
c2.metric("Error a ojo (mes)", f"{ev.error_mes_intuicion:.1f}%",
          help="Repetir el promedio de las últimas 4 semanas para cada día de la semana.")
c3.metric("Historia analizada", f"{df['fecha'].nunique()} días",
          f"{df['producto'].nunique()} productos", delta_color="off")

# ---------------- Lista de compras ----------------
st.subheader(f"🛒 Lista de compras para los próximos {dias} días")
st.caption("Cargá cuánto tenés hoy en la columna **Stock actual** y la lista se recalcula.")
COLUMNAS = {"producto": "Producto", "venta_esperada": "Venta esperada",
            "stock_seguridad": "Margen de seguridad", "stock_actual": "Stock actual", "comprar": "Comprar"}
# El stock que el usuario ya cargó en la tabla (Streamlit guarda las ediciones en session_state).
productos = sorted(pron["producto"].unique())
stock = st.session_state.setdefault("stock", {})
for fila, cambios in st.session_state.get("editor_stock", {}).get("edited_rows", {}).items():
    if "Stock actual" in cambios:
        stock[productos[int(fila)]] = cambios["Stock actual"] or 0
tabla = modelo.lista_de_compras(pron, ev, stock).rename(columns=COLUMNAS)
st.data_editor(
    tabla, hide_index=True, width="stretch", key="editor_stock",
    disabled=[c for c in tabla.columns if c != "Stock actual"],
    column_config={"Stock actual": st.column_config.NumberColumn(min_value=0, step=1,
                                                                 help="Editá esta columna"),
                   "Comprar": st.column_config.NumberColumn(format="%d ✅")})
st.download_button("Descargar lista de compras", tabla.to_csv(index=False).encode("utf-8-sig"),
                   "lista_de_compras.csv", "text/csv")

# ---------------- Gráfico por producto ----------------
st.subheader("📈 Ventas y predicción por producto")
producto = st.selectbox("Producto", sorted(df["producto"].unique()))
hist = df[(df["producto"] == producto) & (df["fecha"] > df["fecha"].max() - pd.Timedelta(days=120))]
fut = pron[pron["producto"] == producto]
fig = go.Figure()
fig.add_scatter(x=hist["fecha"], y=hist["unidades"], name="Ventas reales", line=dict(color="#4B6A88"))
fig.add_scatter(x=fut["fecha"], y=fut["prediccion"], name="Predicción",
                line=dict(color="#E4572E", width=3))
fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Unidades por día",
                  legend=dict(orientation="h", y=1.08))
st.plotly_chart(fig, width="stretch")

# ---------------- Confiabilidad ----------------
with st.expander("¿Qué tan confiable es? (prueba con los últimos 60 días)"):
    st.write("Le escondimos al modelo los últimos 60 días, le pedimos que los prediga y "
             "comparamos contra lo que realmente se vendió.")
    st.write(f"- **Total del mes** (lo que importa para comprar): el modelo erra un "
             f"**{ev.error_mes_modelo:.1f}%** y a ojo un **{ev.error_mes_intuicion:.1f}%**.\n"
             f"- **Día por día:** el modelo erra un {ev.error_modelo:.0f}% y a ojo un "
             f"{ev.error_intuicion:.0f}%. Es más alto porque las ventas de un día varían mucho "
             f"por azar, pero esas diferencias se compensan a lo largo del mes.")
    det = ev.detalle[ev.detalle["producto"] == producto]
    fig2 = go.Figure()
    fig2.add_scatter(x=det["fecha"], y=det["real"], name="Lo que se vendió", line=dict(color="#4B6A88"))
    fig2.add_scatter(x=det["fecha"], y=det["prediccion"], name="Modelo", line=dict(color="#E4572E", width=3))
    fig2.add_scatter(x=det["fecha"], y=det["intuicion"], name="A ojo",
                     line=dict(color="#9AA5B1", dash="dot"))
    fig2.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10),
                       legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig2, width="stretch")
    st.dataframe(ev.por_producto.drop(columns="desvio_diario")
                 .rename(columns={"producto": "Producto",
                                  "error_mes_modelo_%": "Mes: modelo %", "error_mes_intuicion_%": "Mes: a ojo %",
                                  "error_modelo_%": "Diario: modelo %", "error_intuicion_%": "Diario: a ojo %"}),
                 hide_index=True, width="stretch")
