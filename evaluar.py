"""Mide qué tan bien predice el modelo y guarda el gráfico para el README.

Uso:  python evaluar.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import modelo

CARPETA = Path(__file__).parent

df = modelo.preparar(pd.read_csv(CARPETA / "datos" / "ventas_almacen.csv"))
ev = modelo.evaluar(df)

print(ev.por_producto.drop(columns="desvio_diario").to_string(index=False))
print(f"\nError en el total del mes -> modelo: {ev.error_mes_modelo:.1f}%  |  a ojo: {ev.error_mes_intuicion:.1f}%")
print(f"Error día por día        -> modelo: {ev.error_modelo:.1f}%  |  a ojo: {ev.error_intuicion:.1f}%")

# Gráfico: últimos 60 días de cerveza, lo real vs. el modelo vs. calcular a ojo
det = ev.detalle[ev.detalle["producto"] == "Cerveza 1L"]
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(det["fecha"], det["real"], color="#4B6A88", label="Lo que se vendió")
ax.plot(det["fecha"], det["prediccion"], color="#E4572E", lw=2.5, label="Modelo")
ax.plot(det["fecha"], det["intuicion"], color="#9AA5B1", ls=":", lw=2, label="A ojo (últimas 4 semanas)")
ax.set_title("Cerveza 1L: predicción de los últimos 60 días (datos que el modelo no vio)", loc="left")
ax.set_ylabel("Unidades por día")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, ncol=3, loc="upper left")
fig.tight_layout()
salida = CARPETA / "imagenes" / "prueba_cerveza.png"
salida.parent.mkdir(exist_ok=True)
fig.savefig(salida, dpi=130)
print(f"Gráfico guardado en {salida}")
