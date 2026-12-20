# 📦 ¿Cuánto tengo que comprar? Predicción de demanda para comercios

App web que predice cuánto va a vender un comercio en los próximos días y arma la **lista de compras**: cuánto pedir de cada producto para no quedarse sin stock ni inmovilizar plata.

El comerciante sube un CSV con sus ventas (`fecha, producto, unidades`), carga el stock que tiene hoy y la app le dice cuánto comprar.

### 🌐 [Probá la app acá](https://prediccion-demanda-lautaro.streamlit.app/)

> Si la app estaba sin uso, puede mostrar un botón para "despertarla". Hacé clic y esperá unos segundos.

## Resultado

Probado con los últimos 60 días de ventas, que el modelo no vio durante el entrenamiento:

| | Error en el total del mes | Error día por día |
|---|---|---|
| Calcular a ojo (repetir las últimas 4 semanas) | 10,2 % | 29,3 % |
| **Modelo** | **5,4 %** | **21,8 %** |

**En el total del mes, que es lo que importa para comprar, el error baja del 10,2 % al 5,4 %.** El error diario es más alto porque las ventas de un día varían mucho por azar, pero esas diferencias se compensan a lo largo del mes.

Dónde gana y dónde no (error en el total del mes):

| Producto | Modelo | A ojo |
|---|---|---|
| Helado 1kg | 0,1 % | 25,5 % |
| Yerba mate 1kg | 6,1 % | 22,5 % |
| Gaseosa 2.25L | 7,4 % | 17,2 % |
| Cerveza 1L | 3,5 % | 6,5 % |
| Leche 1L | 2,3 % | 1,7 % |
| Pan (kg) | 7,7 % | 1,9 % |
| Galletitas | 8,8 % | 2,1 % |
| Aceite 1.5L | 7,2 % | 3,9 % |

El modelo gana claro en los **productos de temporada**, que son los más difíciles de calcular a ojo. En los productos estables (leche, pan, galletitas, aceite), repetir las últimas semanas funciona igual o mejor, porque se venden siempre parecido.

![Predicción de cerveza vs. lo que realmente se vendió](imagenes/prueba_cerveza.png)

En diciembre las ventas de cerveza suben por el calor, las fiestas y el aguinaldo. Calcular a ojo se queda atrás porque repite el pasado; el modelo anticipa la suba.

## Cómo funciona

1. **Datos:** ventas diarias por producto. Los días sin ventas se completan con 0.
2. **Variables:** día de la semana, día del mes (cobro de sueldos), época del año, feriados y vísperas, y el nivel de ventas reciente de cada producto.
3. **Modelo:** `HistGradientBoostingRegressor` de scikit-learn con pérdida de Poisson (adecuada para contar unidades vendidas). Un solo modelo aprende de todos los productos a la vez.
4. **Evaluación:** se esconden los últimos 60 días, se predicen y se comparan contra lo que realmente pasó. Dos métricas:
   - **Error del mes:** diferencia entre el total predicho y el total vendido en 30 días, promediada entre productos (cada producto pesa igual, porque un kg de pan no es comparable a un helado).
   - **Error diario (WAPE):** unidades erradas día por día sobre unidades vendidas.
5. **Lista de compras:** venta esperada + margen de seguridad (cubre ~95 % de los casos, según el error medido) − stock actual.

## Datos

Los datos de ejemplo son **simulados** (`generar_datos.py`): 2 años de ventas de 8 productos de un almacén de barrio en Argentina. Siguen patrones reales del comercio: más ventas los sábados y a principio de mes, bebidas y helado en verano, yerba en invierno, efecto de feriados y aguinaldo. La app funciona igual con las ventas reales de cualquier comercio.

## Cómo usarlo

```bash
pip install -r requirements.txt
python generar_datos.py      # crea datos/ventas_almacen.csv
python evaluar.py            # mide el error y genera el gráfico
streamlit run app.py         # abre la app en el navegador
```

## Estructura

```
generar_datos.py   genera las ventas simuladas
modelo.py          preparación de datos, modelo, evaluación y lista de compras
evaluar.py         métricas y gráfico del README
app.py             app web (Streamlit)
```

## Tecnologías

Python · Pandas · NumPy · scikit-learn · Streamlit · Plotly · Matplotlib

---

Hecho por **Lautaro Viera**, estudiante de Ciencia de Datos (UCASAL), con ayuda de [Claude](https://claude.ai).
[LinkedIn](https://www.linkedin.com/in/lautaro-viera-dt) · [GitHub](https://github.com/lautivd)
