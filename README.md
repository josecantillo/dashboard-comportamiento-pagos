# 📊 dashboard-comportamiento-pagos

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/charts-Plotly-3F4F75?logo=plotly&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

Dashboard interactivo en **Streamlit** para analizar el **comportamiento de pago de facturas** por cliente a lo largo de varios periodos, con **indicadores de efectividad**, análisis por segmento y un **modelo predictivo** (RandomForest) que estima la probabilidad de pago del próximo periodo.

Dominio genérico de **facturación / cobranza**; los datos incluidos son sintéticos.

## ✨ Qué incluye

- **KPIs**: clientes únicos, total de facturas, % de efectividad de pago.
- **Serie por periodo**: facturas pagadas vs. no pagadas.
- **Clientes extremos**: los que siempre pagan y los que nunca pagan.
- **Modelo predictivo**: probabilidad de pago del próximo periodo por cliente.
- **Análisis por segmento** con ranking de efectividad.
- Filtros interactivos por rango de periodos, segmento y categoría.

## 📦 Instalación

```bash
git clone https://github.com/josecantillo/dashboard-comportamiento-pagos.git
cd dashboard-comportamiento-pagos
python -m venv .venv
.venv\Scripts\activate        # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
python generar_datos_ejemplo.py     # crea data/ejemplo/pagos_ejemplo.parquet (sintético)
```

## 🚀 Uso

```bash
streamlit run app.py
```

Se abre en el navegador (`http://localhost:8501`). En la barra lateral, **sube** `data/ejemplo/pagos_ejemplo.parquet` y explora los filtros.

### Formato de datos esperado (Parquet)

| Columna | Descripción |
|---|---|
| `CLIENTE_ID` | Identificador del cliente |
| `PERIODO` | Año/periodo de la factura (entero) |
| `ESTADO_FACTURA` | Estado (`Pagada`, `Pendiente`, `Vencida`, …) |
| `SEGMENTO` *(opcional)* | Segmento del cliente |
| `CATEGORIA` *(opcional)* | Categoría del cliente |

## 🖼️ Capturas

**KPIs y comportamiento por periodo**

![KPIs y comportamiento por periodo](docs/captura_dashboard.png)

**Modelo predictivo de pago para el próximo periodo**

![Modelo predictivo de pago](docs/captura_prediccion.png)

## 🧪 Datos de ejemplo

`data/ejemplo/pagos_ejemplo.parquet` se genera con `generar_datos_ejemplo.py` y es **100 % sintético** (semilla fija; cada cliente tiene un perfil de pago aleatorio). No proviene de ninguna fuente real.

## 🗂️ Estructura

```
dashboard-comportamiento-pagos/
├── app.py                    # dashboard Streamlit
├── generar_datos_ejemplo.py  # generador de datos sintéticos (Parquet)
├── data/ejemplo/pagos_ejemplo.parquet
├── requirements.txt
└── LICENSE
```

## 📄 Licencia

[MIT](LICENSE) © 2026 José Cantillo
