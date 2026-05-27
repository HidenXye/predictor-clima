"""
PASO 2: Limpieza de datos NASA POWER
================================================================
Uso: python src/clean_sort.py

- Elimina filas con fill_value (-999.0)
- Elimina valores fisicamente imposibles
- Convierte fecha a datetime
- Guarda data/processed/datos_limpios.csv
"""

import os
import numpy as np
import pandas as pd

# ─── configuracion ──────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATOS_CRUDOS = os.path.join(BASE_DIR, "data", "datos_crudos.csv")
OUT_DIR = os.path.join(BASE_DIR, "data", "processed")
OUT_CSV = os.path.join(OUT_DIR, "datos_limpios.csv")
os.makedirs(OUT_DIR, exist_ok=True)

PARAMETROS = [
    "T2M", "T2M_MIN", "T2M_MAX", "T2MDEW",
    "RH2M", "WS2M", "PRECTOTCORR", "PS", "QV2M",
]
FILL_VALUE = -999.0


def limpiar_datos():
    """Carga datos crudos y aplica limpieza."""
    print("=" * 60)
    print("PASO 2: Limpieza de datos NASA POWER")
    print("=" * 60)

    print(f"\nCargando {DATOS_CRUDOS}...")
    df = pd.read_csv(DATOS_CRUDOS)
    print(f"  Filas originales: {len(df):,}")

    n_fill = (df[PARAMETROS] == FILL_VALUE).any(axis=1).sum()
    print(f"\n  Filas con fill_value (-999.0): {n_fill}")
    if n_fill > 0:
        fechas_con_fill = df[(df[PARAMETROS] == FILL_VALUE).any(axis=1)]["fecha"].unique()
        for f in fechas_con_fill:
            n = ((df[PARAMETROS] == FILL_VALUE).any(axis=1) & (df["fecha"] == f)).sum()
            print(f"    Fecha {f}: {n} filas")

    df = df[~(df[PARAMETROS] == FILL_VALUE).any(axis=1)].copy()
    print(f"\n  Filas tras eliminar fill_value: {len(df):,}")

    df["fecha"] = pd.to_datetime(df["fecha"], format="%Y%m%d")

    n_out_before = len(df)
    df = df[df["RH2M"] <= 100]
    df = df[df["WS2M"] >= 0]
    df = df[df["PRECTOTCORR"] >= 0]
    n_removed = n_out_before - len(df)
    if n_removed > 0:
        print(f"\n  Filas con valores imposibles eliminadas: {n_removed}")

    n_dup = df.duplicated(subset=["lat", "lon", "fecha"]).sum()
    if n_dup > 0:
        df = df.drop_duplicates(subset=["lat", "lon", "fecha"])
        print(f"\n  Duplicados eliminados: {n_dup}")

    df["dia_del_anio"] = df["fecha"].dt.dayofyear
    df["mes"] = df["fecha"].dt.month
    df["anio"] = df["fecha"].dt.year

    df = df.sort_values(["fecha", "lat", "lon"]).reset_index(drop=True)

    df = df[[
        "lat", "lon", "elev", "fecha",
        "anio", "mes", "dia_del_anio",
        "T2M", "T2M_MIN", "T2M_MAX", "T2MDEW",
        "RH2M", "WS2M", "PRECTOTCORR", "PS", "QV2M",
    ]]

    df.to_csv(OUT_CSV, index=False)
    mb = os.path.getsize(OUT_CSV) / 1024 / 1024
    print(f"\n  Guardado: {OUT_CSV}")
    print(f"  Filas finales: {len(df):,}")
    print(f"  Celdas unicas: {df[['lat','lon']].drop_duplicates().shape[0]}")
    print(f"  Fechas unicas: {df['fecha'].nunique()}")
    print(f"  Rango fechas:  {df['fecha'].min().date()} a {df['fecha'].max().date()}")
    print(f"  Tamano disco:  {mb:.1f} MB")
    print(f"  Columnas:      {list(df.columns)}")

    print("\nEstadisticas tras limpieza:")
    for param in PARAMETROS:
        s = df[param]
        print(f"  {param:15s}: min={s.min():.2f}  max={s.max():.2f}  "
              f"mean={s.mean():.2f}  std={s.std():.2f}")

    print("\n" + "=" * 60)
    print("PASO 2 COMPLETADO")
    print("=" * 60)
    return df


if __name__ == "__main__":
    limpiar_datos()
