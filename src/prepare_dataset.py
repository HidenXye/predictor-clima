"""
PASO 4: Feature engineering y preparacion de datasets
================================================================
Uso: python src/prepare_dataset.py

Genera features para prediccion de heladas:
  - Rezagos (lag 1, 2, 3 dias)
  - Estadisticas moviles (rolling mean/std 3d, 7d)
  - Variables ciclicas de fecha (dia y mes)
  - Amplitud termica, deltas de temperatura
  - Deficit de rocio: DEW_DEFICIT = T2M_MIN - T2MDEW
  - Target: helada_manana (T2M_MIN del dia siguiente <= 0)

Split temporal: train = anio <= 2023, test = anio >= 2024

Genera dos datasets (train/test):
  - Modelo A (altura): incluye lat, lon, elev para prediccion por provincia
  - Modelo B (regional): sin lat, lon, elev para toda la region
"""

import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATOS_LIMPIOS = os.path.join(BASE_DIR, "data", "processed", "datos_limpios.csv")
OUT_DIR = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(OUT_DIR, exist_ok=True)


def crear_features_por_celda(grupo):
    """Crea features para una celda (lat, lon) agrupada."""
    g = grupo.sort_values("fecha").copy()

    # ── Rezagos T2M_MIN ──────────────────────────────────────────
    g["T2M_MIN_lag1"] = g["T2M_MIN"].shift(1)
    g["T2M_MIN_lag2"] = g["T2M_MIN"].shift(2)
    g["T2M_MIN_lag3"] = g["T2M_MIN"].shift(3)

    # ── Rezagos T2M_MAX ──────────────────────────────────────────
    g["T2M_MAX_lag1"] = g["T2M_MAX"].shift(1)
    g["T2M_MAX_lag2"] = g["T2M_MAX"].shift(2)
    g["T2M_MAX_lag3"] = g["T2M_MAX"].shift(3)

    # ── Rezagos otras variables ───────────────────────────────────
    g["T2MDEW_lag1"]       = g["T2MDEW"].shift(1)
    g["RH2M_lag1"]         = g["RH2M"].shift(1)
    g["WS2M_lag1"]         = g["WS2M"].shift(1)
    g["PRECTOTCORR_lag1"]  = g["PRECTOTCORR"].shift(1)
    g["PS_lag1"]           = g["PS"].shift(1)

    # ── Amplitud termica ──────────────────────────────────────────
    g["amplitud_termica"] = g["T2M_MAX"] - g["T2M_MIN"]
    g["amplitud_lag1"]    = g["amplitud_termica"].shift(1)

    # ── Deltas de temperatura (tendencias) ───────────────────────
    # Delta1: cambio de hoy respecto a ayer
    g["T2M_MIN_delta1"] = g["T2M_MIN"] - g["T2M_MIN"].shift(1)
    # Delta2: cambio de ayer respecto a anteayer (aceleracion)
    g["T2M_MIN_delta2"] = g["T2M_MIN"].shift(1) - g["T2M_MIN"].shift(2)

    # ── Deficit de rocio (indicador fisico clave de helada) ───────
    # DEW_DEFICIT > 0: Tmin esta sobre el punto de rocio -> menor riesgo
    # DEW_DEFICIT < 0: Tmin bajo el punto de rocio -> condensacion y helada
    g["DEW_DEFICIT"] = g["T2M_MIN"] - g["T2MDEW"]

    # ── Estadisticas moviles ──────────────────────────────────────
    g["T2M_MIN_roll3_mean"] = g["T2M_MIN"].rolling(3, min_periods=1).mean().shift(1)
    g["T2M_MIN_roll7_mean"] = g["T2M_MIN"].rolling(7, min_periods=1).mean().shift(1)
    g["T2M_MIN_roll7_std"]  = g["T2M_MIN"].rolling(7, min_periods=1).std().shift(1)

    # ── Target ───────────────────────────────────────────────────
    g["target_T2M_MIN"] = g["T2M_MIN"].shift(-1)
    g["helada_manana"]  = (g["target_T2M_MIN"] <= 0).astype(int)

    return g


def preparar_dataset():
    """Carga datos limpios, aplica feature engineering y guarda datasets."""
    print("=" * 60)
    print("PASO 4: Feature engineering")
    print("=" * 60)

    print(f"\nCargando {DATOS_LIMPIOS}...")
    df = pd.read_csv(DATOS_LIMPIOS, parse_dates=["fecha"])
    print(f"  Filas: {len(df):,}")

    # Asegurar columna anio
    if "anio" not in df.columns:
        df["anio"] = df["fecha"].dt.year

    print("\nCreando features por celda...")
    partes = []
    for (lat, lon), grupo in df.groupby(["lat", "lon"]):
        partes.append(crear_features_por_celda(grupo))
    df = pd.concat(partes, ignore_index=True)
    print("  OK")

    # ── Variables ciclicas de fecha ───────────────────────────────
    df["dia_sin"] = np.sin(2 * np.pi * df["dia_del_anio"] / 365.25)
    df["dia_cos"] = np.cos(2 * np.pi * df["dia_del_anio"] / 365.25)
    df["mes_sin"] = np.sin(2 * np.pi * df["mes"] / 12.0)
    df["mes_cos"] = np.cos(2 * np.pi * df["mes"] / 12.0)

    # Eliminar filas sin target (ultimo dia de cada celda)
    df = df.dropna(subset=["target_T2M_MIN"]).reset_index(drop=True)
    print(f"  Filas tras dropna: {len(df):,}")

    # ── Split temporal por año ────────────────────────────────────
    df["split"] = "train"
    df.loc[df["anio"] >= 2024, "split"] = "test"

    n_train = (df["split"] == "train").sum()
    n_test  = (df["split"] == "test").sum()
    fecha_min_test = df.loc[df["split"] == "test", "fecha"].min()
    print(f"\nSplit temporal:")
    print(f"  Train (anio <= 2023): {n_train:,} filas")
    print(f"  Test  (anio >= 2024): {n_test:,} filas  (desde {fecha_min_test.date()})")

    # ── Definicion de features ────────────────────────────────────
    features_base = [
        # Temporales ciclicas
        "dia_del_anio", "mes",
        "dia_sin", "dia_cos",
        "mes_sin", "mes_cos",
        # Variables meteorologicas del dia actual
        "T2M", "T2M_MIN", "T2M_MAX", "T2MDEW",
        "RH2M", "WS2M", "PRECTOTCORR", "PS", "QV2M",
        # Indicadores fisicos del dia actual
        "amplitud_termica",
        "DEW_DEFICIT",
        # Rezagos T2M_MIN
        "T2M_MIN_lag1", "T2M_MIN_lag2", "T2M_MIN_lag3",
        # Rezagos T2M_MAX
        "T2M_MAX_lag1", "T2M_MAX_lag2", "T2M_MAX_lag3",
        # Rezagos otras variables
        "T2MDEW_lag1", "RH2M_lag1", "WS2M_lag1",
        "PRECTOTCORR_lag1", "PS_lag1",
        # Amplitud y deltas
        "amplitud_lag1",
        "T2M_MIN_delta1",
        "T2M_MIN_delta2",
        # Estadisticas moviles
        "T2M_MIN_roll3_mean", "T2M_MIN_roll7_mean", "T2M_MIN_roll7_std",
    ]

    features_A = ["lat", "lon", "elev"] + features_base
    features_B = features_base
    target = "helada_manana"

    # Verificar columnas
    for name, feats in [("Modelo A", features_A), ("Modelo B", features_B)]:
        missing = [c for c in feats + [target] if c not in df.columns]
        if missing:
            print(f"\n  ADVERTENCIA - Columnas faltantes en {name}: {missing}")

    # ── Guardar archivos ──────────────────────────────────────────
    for split_name in ["train", "test"]:
        mask = df["split"] == split_name
        subset = df[mask]

        cols_A = [c for c in features_A + [target] if c in df.columns]
        cols_B = [c for c in features_B + [target] if c in df.columns]

        out_A = os.path.join(OUT_DIR, f"dataset_modelo_A_{split_name}.csv")
        out_B = os.path.join(OUT_DIR, f"dataset_train_{split_name}.csv")

        subset[cols_A].to_csv(out_A, index=False)
        subset[cols_B].to_csv(out_B, index=False)

    # ── Reporte final ─────────────────────────────────────────────
    for name, feats, prefix in [
        ("Modelo A (con lat/lon/elev)", features_A, "dataset_modelo_A"),
        ("Modelo B (regional)",         features_B, "dataset_train"),
    ]:
        train_path = os.path.join(OUT_DIR, f"{prefix}_train.csv")
        test_path  = os.path.join(OUT_DIR, f"{prefix}_test.csv")
        df_tr = pd.read_csv(train_path)
        df_te = pd.read_csv(test_path)

        n_heladas_train = df_tr[target].sum()
        n_heladas_test  = df_te[target].sum()

        print(f"\n{name}:")
        print(f"  Train: {len(df_tr):,} filas  |  Heladas: {n_heladas_train:,} "
              f"({100*n_heladas_train/len(df_tr):.1f}%)")
        print(f"  Test:  {len(df_te):,} filas  |  Heladas: {n_heladas_test:,} "
              f"({100*n_heladas_test/len(df_te):.1f}%)")
        print(f"  Features: {len(feats)}")

    print(f"\nArchivos en {OUT_DIR}:")
    for fname in sorted(os.listdir(OUT_DIR)):
        path = os.path.join(OUT_DIR, fname)
        mb = os.path.getsize(path) / 1024 / 1024
        print(f"  {fname:45s} {mb:8.1f} MB")

    print("\n" + "=" * 60)
    print("PASO 4 COMPLETADO")
    print("=" * 60)


if __name__ == "__main__":
    preparar_dataset()
