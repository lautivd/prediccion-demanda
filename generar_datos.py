"""Genera 2 años de ventas diarias SIMULADAS de un almacén de barrio en Argentina.

Los datos son inventados pero siguen patrones reales de un comercio:
- más ventas los sábados y a principio de mes (cobro de sueldos),
- helado, gaseosa y cerveza venden más en verano; la yerba, en invierno,
- en los feriados sube la bebida y baja el pan,
- un leve crecimiento a lo largo del tiempo.

Uso:  python generar_datos.py   ->  crea datos/ventas_almacen.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

from modelo import es_feriado

SEMILLA = 42
INICIO, FIN = "2024-01-01", "2025-12-31"

# producto: (ventas base por día, fuerza de la estacionalidad de verano)
# estacionalidad > 0 vende más en verano (dic-feb), < 0 vende más en invierno.
PRODUCTOS = {
    "Yerba mate 1kg": (14, -0.25),
    "Pan (kg)": (32, -0.05),
    "Leche 1L": (26, 0.0),
    "Gaseosa 2.25L": (18, 0.45),
    "Cerveza 1L": (15, 0.55),
    "Helado 1kg": (5, 1.10),
    "Galletitas": (20, 0.0),
    "Aceite 1.5L": (7, 0.0),
}
BEBIDAS = {"Gaseosa 2.25L", "Cerveza 1L", "Helado 1kg"}

# Efecto del día de la semana (lunes=0 ... domingo=6)
DIA_SEMANA = [0.85, 0.92, 0.95, 1.00, 1.12, 1.30, 0.80]


def generar() -> pd.DataFrame:
    rng = np.random.default_rng(SEMILLA)
    fechas = pd.date_range(INICIO, FIN, freq="D")
    t = np.arange(len(fechas))
    # Verano en Argentina: pico a mediados de enero (día ~15 del año)
    verano = np.cos(2 * np.pi * (fechas.dayofyear.to_numpy() - 15) / 365.25)
    dia_sem = np.array(DIA_SEMANA)[fechas.dayofweek]
    cobro = np.where(fechas.day <= 5, 1.15, np.where(fechas.day >= 25, 0.92, 1.0))
    aguinaldo = np.where((fechas.month.isin([6, 12])) & (fechas.day >= 18), 1.10, 1.0)
    feriado = np.array([es_feriado(f) for f in fechas])
    vispera = np.array([es_feriado(f + pd.Timedelta(days=1)) for f in fechas])
    crecimiento = 1 + 0.10 * t / len(t)  # +10% en 2 años

    filas = []
    for producto, (base, estac) in PRODUCTOS.items():
        media = base * dia_sem * cobro * aguinaldo * crecimiento * (1 + estac * verano).clip(0.15)
        if producto in BEBIDAS:
            media = media * np.where(feriado | vispera, 1.40, 1.0)
        elif producto == "Pan (kg)":
            media = media * np.where(feriado, 0.70, 1.0)
        ruido = rng.normal(1, 0.08, len(fechas))  # días buenos y malos
        unidades = rng.poisson((media * ruido).clip(0))
        filas.append(pd.DataFrame({"fecha": fechas, "producto": producto, "unidades": unidades}))
    return pd.concat(filas, ignore_index=True)


if __name__ == "__main__":
    df = generar()
    salida = Path(__file__).parent / "datos" / "ventas_almacen.csv"
    salida.parent.mkdir(exist_ok=True)
    df.to_csv(salida, index=False)
    print(f"{len(df):,} filas guardadas en {salida}")
    print(df.groupby("producto")["unidades"].mean().round(1).to_string())
