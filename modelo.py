"""Modelo de predicción de demanda para un comercio.

Entrada: un CSV con columnas  fecha, producto, unidades  (una fila por producto y día).
Salida: cuántas unidades se van a vender en los próximos días y cuánto conviene comprar.
"""
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HORIZONTE_MAX = 60   # máximo de días a predecir
VENTANA_NIVEL = 28   # días usados para medir el "nivel reciente" de ventas
DIAS_PRUEBA = 60     # días que se esconden al modelo para medir su error
DIAS_MES = 30        # el error "del mes" se mide sobre el total de los primeros 30 días de prueba
Z_SERVICIO = 1.65    # stock de seguridad para cubrir ~95% de los casos

# Feriados nacionales de fecha fija (mes, día). Los móviles (Carnaval, Semana Santa) no se incluyen.
FERIADOS_FIJOS = {(1, 1), (3, 24), (4, 2), (5, 1), (5, 25), (6, 20), (7, 9), (12, 8), (12, 25)}

FEATURES = ["producto_id", "dia_semana", "dia_mes", "mes", "anio_sin", "anio_cos",
            "feriado", "vispera", "nivel"]


def es_feriado(fecha) -> bool:
    return (fecha.month, fecha.day) in FERIADOS_FIJOS


def preparar(df: pd.DataFrame) -> pd.DataFrame:
    """Valida el CSV y completa los días sin ventas con 0."""
    df = df.rename(columns=str.lower).rename(columns=str.strip)
    faltan = {"fecha", "producto", "unidades"} - set(df.columns)
    if faltan:
        raise ValueError(f"Al archivo le faltan las columnas: {', '.join(sorted(faltan))}")
    df = df[["fecha", "producto", "unidades"]].copy()
    df["fecha"] = pd.to_datetime(df["fecha"], format="mixed", dayfirst=True)
    df["producto"] = df["producto"].astype(str).str.strip()
    df["unidades"] = pd.to_numeric(df["unidades"], errors="coerce").fillna(0).clip(lower=0)
    df = df.groupby(["fecha", "producto"], as_index=False)["unidades"].sum()
    dias = pd.date_range(df["fecha"].min(), df["fecha"].max(), freq="D")
    grilla = pd.MultiIndex.from_product([dias, df["producto"].unique()], names=["fecha", "producto"])
    df = df.set_index(["fecha", "producto"]).reindex(grilla, fill_value=0).reset_index()
    if len(dias) < 120:
        raise ValueError("Se necesitan al menos 120 días de ventas para predecir con confianza.")
    return df.sort_values(["producto", "fecha"]).reset_index(drop=True)


def _features(df: pd.DataFrame, productos: list[str]) -> pd.DataFrame:
    """Agrega las variables que usa el modelo. `unidades` puede ser NaN en días futuros."""
    out = df.copy()
    f = out["fecha"]
    out["producto_id"] = out["producto"].map({p: i for i, p in enumerate(productos)})
    out["dia_semana"] = f.dt.dayofweek
    out["dia_mes"] = f.dt.day
    out["mes"] = f.dt.month
    out["anio_sin"] = np.sin(2 * np.pi * f.dt.dayofyear / 365.25)
    out["anio_cos"] = np.cos(2 * np.pi * f.dt.dayofyear / 365.25)
    out["feriado"] = f.map(es_feriado).astype(int)
    out["vispera"] = (f + pd.Timedelta(days=1)).map(es_feriado).astype(int)
    # Nivel reciente: promedio de 28 días que terminan HORIZONTE_MAX días antes,
    # así el dato siempre existe aunque predigamos 60 días hacia adelante.
    out["nivel"] = (out.groupby("producto")["unidades"]
                    .transform(lambda s: s.shift(HORIZONTE_MAX)
                               .rolling(VENTANA_NIVEL, min_periods=20).mean()))
    return out


def _nuevo_modelo() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(loss="poisson", learning_rate=0.05, max_iter=400,
                                         categorical_features=[0], random_state=0)


def _entrenar(historia: pd.DataFrame, productos: list[str]):
    datos = _features(historia, productos).dropna(subset=["nivel"])
    modelo = _nuevo_modelo()
    modelo.fit(datos[FEATURES], datos["unidades"])
    return modelo


def _predecir(modelo, historia: pd.DataFrame, fechas_futuras, productos: list[str]) -> pd.DataFrame:
    futuro = pd.MultiIndex.from_product([fechas_futuras, productos], names=["fecha", "producto"])
    futuro = futuro.to_frame(index=False).assign(unidades=np.nan)
    todo = pd.concat([historia, futuro], ignore_index=True).sort_values(["producto", "fecha"])
    todo = _features(todo, productos)
    pred = todo[todo["fecha"].isin(fechas_futuras)].copy()
    pred["prediccion"] = modelo.predict(pred[FEATURES]).clip(min=0)
    return pred[["fecha", "producto", "prediccion"]].reset_index(drop=True)


@dataclass
class Evaluacion:
    detalle: pd.DataFrame      # fecha, producto, real, prediccion, intuicion
    por_producto: pd.DataFrame  # error % del modelo vs. la intuición, por producto
    error_modelo: float         # error % global del modelo
    error_intuicion: float      # error % global de "lo mismo que las últimas 4 semanas"
    error_mes_modelo: float     # error % en el TOTAL del mes, promedio entre productos
    error_mes_intuicion: float  # (cada producto pesa igual: un kg de pan no es comparable a un helado)


def _error_total_pct(det: pd.DataFrame, col: str) -> float:
    """Error en el total por producto: |total predicho - total real| / total real, sumado entre productos."""
    tot = det.groupby("producto")[["real", col]].sum()
    return float((tot[col] - tot["real"]).abs().sum() / max(tot["real"].sum(), 1) * 100)


def _error_pct(real, pred) -> float:
    """WAPE: cuántas unidades le erramos, en % de lo que realmente se vendió."""
    return float(np.abs(real - pred).sum() / max(real.sum(), 1) * 100)


def evaluar(df: pd.DataFrame) -> Evaluacion:
    """Esconde los últimos 60 días, predice y compara contra lo que realmente pasó."""
    productos = sorted(df["producto"].unique())
    corte = df["fecha"].max() - pd.Timedelta(days=DIAS_PRUEBA)
    pasado, prueba = df[df["fecha"] <= corte], df[df["fecha"] > corte]
    modelo = _entrenar(pasado, productos)
    pred = _predecir(modelo, pasado, sorted(prueba["fecha"].unique()), productos)

    # "Intuición" del comerciante: vender lo mismo que el promedio de las últimas 4 semanas
    # para ese día de la semana.
    ult = pasado[pasado["fecha"] > corte - pd.Timedelta(days=28)]
    intuicion = (ult.assign(dia_semana=ult["fecha"].dt.dayofweek)
                 .groupby(["producto", "dia_semana"])["unidades"].mean().rename("intuicion"))
    det = (prueba.rename(columns={"unidades": "real"})
           .merge(pred, on=["fecha", "producto"])
           .assign(dia_semana=lambda d: d["fecha"].dt.dayofweek)
           .join(intuicion, on=["producto", "dia_semana"])
           .drop(columns="dia_semana"))

    mes = det[det["fecha"] < det["fecha"].min() + pd.Timedelta(days=DIAS_MES)]
    filas = []
    for p, g in det.groupby("producto"):
        m = mes[mes["producto"] == p]
        filas.append({"producto": p,
                      "error_mes_modelo_%": round(_error_total_pct(m, "prediccion"), 1),
                      "error_mes_intuicion_%": round(_error_total_pct(m, "intuicion"), 1),
                      "error_modelo_%": round(_error_pct(g["real"], g["prediccion"]), 1),
                      "error_intuicion_%": round(_error_pct(g["real"], g["intuicion"]), 1),
                      "desvio_diario": float((g["real"] - g["prediccion"]).std())})
    tabla = pd.DataFrame(filas)
    return Evaluacion(det, tabla,
                      _error_pct(det["real"], det["prediccion"]),
                      _error_pct(det["real"], det["intuicion"]),
                      float(tabla["error_mes_modelo_%"].mean()),
                      float(tabla["error_mes_intuicion_%"].mean()))


def pronosticar(df: pd.DataFrame, dias: int) -> pd.DataFrame:
    """Entrena con toda la historia y predice los próximos `dias` días."""
    if not 1 <= dias <= HORIZONTE_MAX:
        raise ValueError(f"Se pueden predecir entre 1 y {HORIZONTE_MAX} días.")
    productos = sorted(df["producto"].unique())
    modelo = _entrenar(df, productos)
    inicio = df["fecha"].max() + pd.Timedelta(days=1)
    return _predecir(modelo, df, pd.date_range(inicio, periods=dias, freq="D"), productos)


def lista_de_compras(pronostico: pd.DataFrame, evaluacion: Evaluacion,
                     stock_actual: dict[str, float] | None = None) -> pd.DataFrame:
    """Cuánto comprar de cada producto: venta esperada + stock de seguridad - stock actual."""
    stock_actual = stock_actual or {}
    dias = pronostico["fecha"].nunique()
    desvio = evaluacion.por_producto.set_index("producto")["desvio_diario"]
    filas = []
    for p, g in pronostico.groupby("producto"):
        esperado = g["prediccion"].sum()
        seguridad = Z_SERVICIO * desvio.get(p, 0) * math.sqrt(dias)
        stock = stock_actual.get(p, 0)
        filas.append({"producto": p,
                      "venta_esperada": round(esperado),
                      "stock_seguridad": math.ceil(seguridad),
                      "stock_actual": stock,
                      "comprar": max(0, math.ceil(esperado + seguridad - stock))})
    return pd.DataFrame(filas)
