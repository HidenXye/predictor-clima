"""
src/predecir_hoy.py
===================
Prediccion de helada para manana usando datos meteorologicos en tiempo real
descargados de Open-Meteo.

Funciones publicas
------------------
  predecir_helada_manana(predictor, provincia, umbral, modelo) -> dict
      Predice helada para una provincia especifica.

  predecir_region_manana(predictor, umbral, modelo) -> dict
      Predice heladas para toda la region de Puno (77 celdas en paralelo).

Parametro modelo
----------------
  'xgb' | 'rf' | 'lgbm' | 'et' | 'ensemble'
  Si se pasa 'ensemble', se promedian las probabilidades de los 4 algoritmos.

Flujo
-----
  1. Descarga datos de Open-Meteo para los ultimos 14 dias + hoy.
  2. Usa el ultimo dia como "dia de consulta" y los anteriores como rezagos.
  3. Construye features identicas a las del entrenamiento (via construir_features).
  4. Aplica el modelo seleccionado (o ensemble).
  5. Retorna prediccion, probabilidad y datos meteorologicos.
"""

import os
import sys

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from clima_actual import obtener_clima_reciente, obtener_clima_multiples_celdas
from predict import (
    PredictorHeladas,
    celda_mas_cercana,
    construir_features,
    FEATURE_ORDER_A,
    FEATURE_ORDER_B,
    ALGORITMOS_VALIDOS,
)


# ---------------------------------------------------------------------------
# Prediccion por provincia (Modelo A)
# ---------------------------------------------------------------------------

def predecir_helada_manana(
    predictor: PredictorHeladas,
    provincia: str,
    umbral: float = None,
    modelo: str = "xgb",
    tipo_modelo: str = "a",
) -> dict:
    """Predice si habra helada manana en la provincia dada, usando datos en vivo.

    Parametros
    ----------
    predictor   : instancia de PredictorHeladas (con modelos ya cargados)
    provincia   : nombre de la provincia (debe estar en provincias_puno.csv)
    umbral      : umbral de decision (usa el optimo guardado si es None)
    modelo      : 'xgb' | 'rf' | 'lgbm' | 'et' | 'ensemble'
    tipo_modelo : 'a' (37 features con lat/lon/elev) | 'b' (34 features solo clima)

    Retorna
    -------
    dict con las mismas claves que PredictorHeladas.predecir_provincia,
    mas 'fuente_datos' y 'serie_live'.
    """
    if modelo not in ALGORITMOS_VALIDOS:
        return {"error": f"Algoritmo no valido: {modelo}"}
    if tipo_modelo not in ("a", "b"):
        return {"error": f"tipo_modelo no valido: {tipo_modelo}. Use 'a' o 'b'"}
    # Verificar que exista al menos un modelo de la familia solicitada
    if predictor._modelos.get(f"{tipo_modelo}_xgb") is None:
        return {"error": f"Modelos familia {tipo_modelo.upper()} no cargados"}
    if predictor.provincias is None:
        return {"error": "Datos de provincias no cargados"}

    if umbral is None:
        umbral = predictor.get_umbral(tipo_modelo, modelo)

    # ── Coordenadas de la provincia ──────────────────────────────────────────
    prov_row = predictor.provincias[predictor.provincias["provincia"] == provincia]
    if len(prov_row) == 0:
        return {"error": f"Provincia no encontrada: {provincia}"}

    lat_p  = float(prov_row.iloc[0]["lat"])
    lon_p  = float(prov_row.iloc[0]["lon"])
    elev_p = float(prov_row.iloc[0]["elev_m"])

    # ── Celda NASA mas cercana (para georreferenciar la descarga) ─────────────
    if predictor.df is not None:
        celda_lat, celda_lon, dist_km = celda_mas_cercana(lat_p, lon_p, predictor.df)
    else:
        celda_lat, celda_lon, dist_km = lat_p, lon_p, 0.0

    # ── Descarga Open-Meteo ──────────────────────────────────────────────────
    df_live = obtener_clima_reciente(celda_lat, celda_lon, dias_pasados=14)
    if df_live is None or df_live.empty:
        return {"error": "No se pudo obtener datos de Open-Meteo. Verifica conexion a internet."}

    hoy_row = df_live.iloc[[-1]].copy()
    previos = df_live.iloc[:-1].copy()

    hoy    = pd.Timestamp(hoy_row.iloc[0]["fecha"])
    manana = hoy + pd.Timedelta(days=1)

    # ── Construccion de features segun tipo de modelo ────────────────────────
    if tipo_modelo == "a":
        features = construir_features(
            hoy_row, previos,
            incluir_espaciales=True,
            lat=lat_p, lon=lon_p, elev=elev_p,
        )
        X     = pd.DataFrame([features])[FEATURE_ORDER_A]
        proba = predictor._proba_a(X, modelo)
    else:
        features = construir_features(hoy_row, previos)
        X        = pd.DataFrame([features])[FEATURE_ORDER_B]
        proba    = predictor._proba_b(X, modelo)

    prediccion = int(proba >= umbral)

    return {
        "provincia":           provincia,
        "fuente_datos":        "Open-Meteo (tiempo real)",
        "fecha_consulta":      hoy.date().isoformat(),
        "fecha_predicha":      manana.date().isoformat(),
        "probabilidad_helada": round(proba, 4),
        "prediccion":          "HELADA" if prediccion == 1 else "NO HELADA",
        "probabilidad_pct":    round(proba * 100, 1),
        "umbral_usado":        round(umbral, 3),
        "algoritmo":           modelo,
        "tipo_modelo":         tipo_modelo,
        "celda_nasa": {
            "lat":          celda_lat,
            "lon":          celda_lon,
            "distancia_km": round(dist_km, 1),
        },
        "provincia_coords": {"lat": lat_p, "lon": lon_p, "elev_m": elev_p},
        "datos_del_dia": {
            "T2M_MIN": float(hoy_row.iloc[0]["T2M_MIN"]),
            "T2M_MAX": float(hoy_row.iloc[0]["T2M_MAX"]),
            "T2M":     float(hoy_row.iloc[0]["T2M"]),
            "RH2M":    float(hoy_row.iloc[0]["RH2M"]),
        },
        "serie_live": df_live,
    }


# ---------------------------------------------------------------------------
# Prediccion regional (Modelo B)
# ---------------------------------------------------------------------------

def predecir_region_manana(
    predictor: PredictorHeladas,
    umbral: float = None,
    modelo: str = "xgb",
    tipo_modelo: str = "b",
) -> dict:
    """Predice heladas para toda la region de Puno usando datos en tiempo real.

    Descarga datos de las 77 celdas de la grilla en paralelo (~10-20 s).
    El formato de retorno es identico a PredictorHeladas.predecir_region.

    Parametros
    ----------
    predictor   : instancia de PredictorHeladas (con modelos ya cargados)
    umbral      : umbral de decision (usa el optimo guardado si es None)
    modelo      : 'xgb' | 'rf' | 'lgbm' | 'et' | 'ensemble'
    tipo_modelo : 'a' (37 features con lat/lon/elev) | 'b' (34 features solo clima)
    """
    if modelo not in ALGORITMOS_VALIDOS:
        return {"error": f"Algoritmo no valido: {modelo}"}
    if tipo_modelo not in ("a", "b"):
        return {"error": f"tipo_modelo no valido: {tipo_modelo}. Use 'a' o 'b'"}
    if predictor._modelos.get(f"{tipo_modelo}_xgb") is None:
        return {"error": f"Modelos familia {tipo_modelo.upper()} no cargados"}
    if predictor.df is None:
        return {"error": "Datos NASA no cargados (necesarios para la grilla de celdas)"}

    if umbral is None:
        umbral = predictor.get_umbral(tipo_modelo, modelo)

    # ── Descargar todas las celdas en paralelo ───────────────────────────────
    celdas_unicas = (
        predictor.df[["lat", "lon"]]
        .drop_duplicates()
        .to_dict("records")
    )
    print(f"[predecir_hoy] Descargando {len(celdas_unicas)} celdas de Open-Meteo...")
    datos_celdas = obtener_clima_multiples_celdas(celdas_unicas, dias_pasados=14)

    # ── Predecir por celda ───────────────────────────────────────────────────
    predicciones  = []
    total_heladas = 0
    fecha_hoy     = None

    for celda in celdas_unicas:
        lat_c = celda["lat"]
        lon_c = celda["lon"]

        df_live = datos_celdas.get((lat_c, lon_c))
        if df_live is None or df_live.empty:
            continue

        hoy_row = df_live.iloc[[-1]].copy()
        previos = df_live.iloc[:-1].copy()

        hoy = pd.Timestamp(hoy_row.iloc[0]["fecha"])
        if fecha_hoy is None:
            fecha_hoy = hoy

        # ── Elevacion de la celda (necesaria para Modelo A) ──────────────────
        elev_c = None
        if "elev" in predictor.df.columns:
            filas_elev = predictor.df[
                (predictor.df["lat"] == lat_c) &
                (predictor.df["lon"] == lon_c)
            ]
            if len(filas_elev) > 0:
                elev_c = float(filas_elev.iloc[0]["elev"])

        # ── Features y prediccion segun tipo de modelo ───────────────────────
        if tipo_modelo == "a":
            features = construir_features(
                hoy_row, previos,
                incluir_espaciales=True,
                lat=lat_c, lon=lon_c, elev=elev_c or 0.0,
            )
            X     = pd.DataFrame([features])[FEATURE_ORDER_A]
            proba = predictor._proba_a(X, modelo)
        else:
            features = construir_features(hoy_row, previos)
            X        = pd.DataFrame([features])[FEATURE_ORDER_B]
            proba    = predictor._proba_b(X, modelo)

        prediccion = int(proba >= umbral)

        predicciones.append({
            "lat":                 lat_c,
            "lon":                 lon_c,
            "elev":                elev_c,
            "probabilidad_helada": round(proba, 4),
            "prediccion":          "HELADA" if prediccion == 1 else "NO HELADA",
        })
        if prediccion == 1:
            total_heladas += 1

    if not predicciones:
        return {"error": "No se pudo obtener datos de Open-Meteo para ninguna celda."}

    n_total        = len(predicciones)
    proba_promedio = np.mean([p["probabilidad_helada"] for p in predicciones])
    proba_max      = max(p["probabilidad_helada"] for p in predicciones)

    manana_iso = (
        (fecha_hoy + pd.Timedelta(days=1)).date().isoformat()
        if fecha_hoy is not None else "?"
    )
    hoy_iso = fecha_hoy.date().isoformat() if fecha_hoy is not None else "?"

    pct = total_heladas / n_total
    if pct >= 0.50:
        nivel = "ALTO"
    elif pct >= 0.25:
        nivel = "MODERADO"
    elif pct >= 0.05:
        nivel = "BAJO"
    else:
        nivel = "MUY BAJO"

    return {
        "fuente_datos":          "Open-Meteo (tiempo real)",
        "fecha_consulta":        hoy_iso,
        "fecha_predicha":        manana_iso,
        "celdas_con_helada":     total_heladas,
        "celdas_totales":        n_total,
        "porcentaje_helada":     round(100 * total_heladas / n_total, 1),
        "probabilidad_promedio": round(proba_promedio * 100, 1),
        "probabilidad_maxima":   round(proba_max * 100, 1),
        "nivel_riesgo":          nivel,
        "umbral_usado":          round(umbral, 3),
        "algoritmo":             modelo,
        "tipo_modelo":           tipo_modelo,
        "detalle_celdas":        predicciones,
    }
