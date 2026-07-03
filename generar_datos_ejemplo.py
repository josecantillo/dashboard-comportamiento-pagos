"""
Genera un dataset SINTÉTICO de facturación (sin datos reales) en formato Parquet
para el dashboard: clientes con distintos perfiles de pago a lo largo de varios
periodos.

    python generar_datos_ejemplo.py
"""
import random
from pathlib import Path

import pandas as pd

random.seed(42)

N_CLIENTES = 600
PERIODOS = list(range(2019, 2026))
SEGMENTOS = ["Norte", "Sur", "Centro", "Oriente", "Occidente"]
CATEGORIAS = ["Básico", "Estándar", "Premium", "Corporativo"]
ESTADOS_PAGO = ["Pagada", "Pago parcial", "Pagada anticipada"]
ESTADOS_NO_PAGO = ["Pendiente", "Vencida"]


def main() -> None:
    filas = []
    for cid in range(1, N_CLIENTES + 1):
        # perfil de pago del cliente: su probabilidad base de pagar
        prob_pago = random.betavariate(2, 2)
        segmento = random.choice(SEGMENTOS)
        categoria = random.choice(CATEGORIAS)
        for periodo in PERIODOS:
            if random.random() < 0.9:  # no todos los clientes existen en todos los periodos
                pago = random.random() < prob_pago
                estado = random.choice(ESTADOS_PAGO if pago else ESTADOS_NO_PAGO)
                filas.append({
                    "CLIENTE_ID": f"CLI-{cid:05d}",
                    "PERIODO": periodo,
                    "ESTADO_FACTURA": estado,
                    "SEGMENTO": segmento,
                    "CATEGORIA": categoria,
                })
    df = pd.DataFrame(filas)
    destino = Path(__file__).parent / "data" / "ejemplo"
    destino.mkdir(parents=True, exist_ok=True)
    ruta = destino / "pagos_ejemplo.parquet"
    df.to_parquet(ruta, index=False)
    print(f"Dataset sintético: {ruta}  ({len(df):,} facturas, {N_CLIENTES} clientes)")


if __name__ == "__main__":
    main()
