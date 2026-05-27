"""
src/clima_actual.py
===================
Obtiene datos meteorologicos recientes desde Open-Meteo (gratuito, sin clave API).
Se usa para prediccion en tiempo real: predice la helada de manana usando los datos
de hoy y los ultimos dias como variables de rezago.

Variables devueltas (equivalentes a NASA POWER):
  T2M         - temperatura media 2m (C)
  T2M_MIN     - temperatura minima 2m (C)
  T2M_MAX     - temperatura maxima 2m (C)
  T2MDEW      - punto de rocio 2m (C)
  RH2M        - humedad relativa 2m (%)
  WS2M        - velocidad del viento 2m (m/s), aproximada desde 10m con factor 0.75
  PRECTOTCORR - precipitacion (mm/dia)
  PS          - presion superficial (kPa)
  QV2M        - humedad especifica 2m (g/kg), calculada via formula de Magnus

Cache en disco
--------------
  Cada celda se guarda en  data/cache_openmeteo/<lat>_<lon>.parquet
  La cache es valida si el dia actual ya esta presente en los datos.
  En ese caso se sirve directamente del disco sin llamar a la API.
  Al dia siguiente la cache esta desfasada y se descarga de nuevo.

Retry con backoff
-----------------
  Si la API responde con 429 (Too Many Requests), se reintenta hasta 3 veces
  con espera exponencial: 2s -> 6s -> 18s.

Notas:
  - WS2M = WS10M * 0.75  (perfil logaritmico de viento, aproximacion).
  - QV2M: e_sat = 0.6108*exp(17.27*T/(T+237.3)) [kPa]; q = 622*e/(PS-0.378*e) [g/kg]
  - Se usa timezone=America/Lima para alinear dias con los datos NASA POWER.
"""

import math
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

OPEN_METEO_URL       = "https://api.open-meteo.com/v1/forecast"
TIMEOUT              = 30          # segundos por request
WS_10M_TO_2M         = 0.75        # factor de correccion de altura 10m -> 2m
DIAS_PASADOS_DEFAULT = 14
MAX_WORKERS_DEFAULT  = 8           # concurrencia reducida para evitar 429
MAX_RETRIES          = 3           # intentos ante 429
RETRY_BASE_SECS      = 2           # backoff: 2s, 6s, 18s

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR  = os.path.join(BASE_DIR, "data", "cache_openmeteo")
os.makedirs(CACHE_DIR, exist_ok=True)

COLUMNAS = [
    "fecha", "lat", "lon",
    "T2M", "T2M_MIN", "T2M_MAX", "T2MDEW",
    "RH2M", "WS2M", "PRECTOTCORR", "PS", "QV2M",
]


# ─────────────────────────────────────────────────────────────────────────────
# Cache helpers
# ─────────────────────────────────────────────────────────────────────────────

def _cache_path(lat: float, lon: float) -> str:
    """Ruta del archivo cache para una celda."""
    return os.path.join(CACHE_DIR, f"{lat:.4f}_{lon:.4f}.parquet")


def _cargar_cache(lat: float, lon: float) -> pd.DataFrame | None:
    """Carga cache desde disco. Retorna DataFrame o None si no existe."""
    path = _cache_path(lat, lon)
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_parquet(path)
        df["fecha"] = pd.to_datetime(df["fecha"])
        return df
    except Exception:
        return None


def _cache_fresca(df: pd.DataFrame) -> bool:
    """Retorna True si el cache ya incluye el dia de hoy."""
    hoy = pd.Timestamp.today().normalize()
    return df["fecha"].max() >= hoy


def _guardar_cache(lat: float, lon: float, df: pd.DataFrame) -> None:
    """Guarda DataFrame en disco como Parquet."""
    try:
        path = _cache_path(lat, lon)
        df.to_parquet(path, index=False)
    except Exception as exc:
        print(f"[clima_actual] No se pudo guardar cache para ({lat}, {lon}): {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# Magnus / QV2M
# ─────────────────────────────────────────────────────────────────────────────

def _calcular_qv2m(T_c: float, rh: float, ps_kpa: float) -> float:
    """Humedad especifica QV2M [g/kg] via formula de Magnus."""
    if ps_kpa <= 0:
        return 0.0
    e_sat = 0.6108 * math.exp(17.27 * T_c / (T_c + 237.3))  # kPa
    e     = (rh / 100.0) * e_sat                              # kPa
    return 622.0 * e / max(ps_kpa - 0.378 * e, 1e-6)         # g/kg


# ─────────────────────────────────────────────────────────────────────────────
# Descarga con retry
# ─────────────────────────────────────────────────────────────────────────────

def _descargar_openmeteo(lat: float, lon: float,
                         dias_pasados: int) -> pd.DataFrame | None:
    """Llama a la API Open-Meteo con retry ante 429. Retorna DataFrame diario o None."""
    params = {
        "latitude":        lat,
        "longitude":       lon,
        "hourly":          ",".join([
            "temperature_2m",
            "relative_humidity_2m",
            "dewpoint_2m",
            "precipitation",
            "surface_pressure",
            "windspeed_10m",
        ]),
        "wind_speed_unit": "ms",
        "timezone":        "America/Lima",
        "past_days":       dias_pasados,
        "forecast_days":   1,
    }

    for intento in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(OPEN_METEO_URL, params=params, timeout=TIMEOUT)

            # Manejo especifico de 429
            if resp.status_code == 429:
                espera = RETRY_BASE_SECS * (3 ** (intento - 1))   # 2, 6, 18
                print(f"[clima_actual] 429 lat={lat:.4f},lon={lon:.4f}  "
                      f"reintento {intento}/{MAX_RETRIES} en {espera}s...")
                time.sleep(espera)
                continue

            resp.raise_for_status()
            data = resp.json()
            break   # exito

        except requests.exceptions.HTTPError as exc:
            if intento < MAX_RETRIES:
                espera = RETRY_BASE_SECS * (3 ** (intento - 1))
                print(f"[clima_actual] HTTP error lat={lat:.4f},lon={lon:.4f}: {exc}  "
                      f"reintento {intento}/{MAX_RETRIES} en {espera}s...")
                time.sleep(espera)
            else:
                print(f"[clima_actual] Error lat={lat:.4f}, lon={lon:.4f}: {exc}")
                return None
        except Exception as exc:
            print(f"[clima_actual] Error lat={lat:.4f}, lon={lon:.4f}: {exc}")
            return None
    else:
        # Agotados todos los reintentos (solo llega aqui por 429 persistente)
        print(f"[clima_actual] Reintentos agotados para lat={lat:.4f}, lon={lon:.4f}")
        return None

    # Procesar respuesta
    hourly = data.get("hourly", {})
    times  = hourly.get("time", [])
    if not times:
        return None

    df_h = pd.DataFrame({
        "time":    times,
        "T2M_H":   hourly.get("temperature_2m",        [None] * len(times)),
        "RH2M_H":  hourly.get("relative_humidity_2m",  [None] * len(times)),
        "DEW_H":   hourly.get("dewpoint_2m",            [None] * len(times)),
        "PREC_H":  hourly.get("precipitation",          [None] * len(times)),
        "PS_H":    hourly.get("surface_pressure",       [None] * len(times)),
        "WS10_H":  hourly.get("windspeed_10m",          [None] * len(times)),
    })

    df_h["time"]  = pd.to_datetime(df_h["time"])
    df_h["fecha"] = df_h["time"].dt.date
    df_h = df_h.dropna(subset=["T2M_H"])
    if df_h.empty:
        return None

    agg = df_h.groupby("fecha").agg(
        T2M         =("T2M_H",  "mean"),
        T2M_MIN     =("T2M_H",  "min"),
        T2M_MAX     =("T2M_H",  "max"),
        T2MDEW      =("DEW_H",  "mean"),
        RH2M        =("RH2M_H", "mean"),
        WS10M       =("WS10_H", "mean"),
        PRECTOTCORR =("PREC_H", "sum"),
        PS_HPA      =("PS_H",   "mean"),
    ).reset_index()

    agg["WS2M"] = agg["WS10M"] * WS_10M_TO_2M
    agg["PS"]   = agg["PS_HPA"] / 10.0
    agg["QV2M"] = agg.apply(
        lambda r: _calcular_qv2m(r["T2M"], r["RH2M"], r["PS"]), axis=1
    )
    agg["lat"]   = lat
    agg["lon"]   = lon
    agg["fecha"] = pd.to_datetime(agg["fecha"])

    # Nunca incluir dias futuros (forecast_days=1 puede agregar manana)
    hoy = pd.Timestamp.today().normalize()
    agg = agg[agg["fecha"] <= hoy]

    return agg[COLUMNAS].sort_values("fecha").reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# API publica
# ─────────────────────────────────────────────────────────────────────────────

def obtener_clima_reciente(lat: float, lon: float,
                           dias_pasados: int = DIAS_PASADOS_DEFAULT,
                           forzar_descarga: bool = False) -> pd.DataFrame | None:
    """Devuelve datos diarios recientes para una celda.

    Flujo:
      1. Busca en cache (data/cache_openmeteo/).
      2. Si el cache incluye hoy y no se fuerza descarga -> retorna cache.
      3. Si no -> descarga de Open-Meteo, guarda en cache, retorna.

    Parametros
    ----------
    lat, lon        : coordenadas del punto
    dias_pasados    : cuantos dias hacia atras incluir (mas hoy)
    forzar_descarga : ignora el cache y descarga siempre de la API
    """
    if not forzar_descarga:
        cached = _cargar_cache(lat, lon)
        if cached is not None and _cache_fresca(cached):
            return cached

    df = _descargar_openmeteo(lat, lon, dias_pasados)
    if df is not None:
        _guardar_cache(lat, lon, df)
    return df


def obtener_clima_multiples_celdas(
    celdas: list,
    dias_pasados: int = DIAS_PASADOS_DEFAULT,
    max_workers: int = MAX_WORKERS_DEFAULT,
    forzar_descarga: bool = False,
) -> dict:
    """Descarga datos de multiples celdas en paralelo con cache.

    Las celdas con cache fresca se sirven sin llamada a la API.
    Solo se descargan las celdas con cache ausente o desfasada.

    Parametros
    ----------
    celdas          : lista de dicts con claves 'lat' y 'lon'
    dias_pasados    : dias hacia atras a incluir
    max_workers     : hilos paralelos para las celdas que requieren descarga
    forzar_descarga : ignora el cache y descarga todas desde la API

    Retorna
    -------
    dict  {(lat, lon): DataFrame | None}
    """
    resultados  = {}
    a_descargar = []

    # Separar celdas que tienen cache fresca de las que necesitan descarga
    for c in celdas:
        lat, lon = c["lat"], c["lon"]
        if not forzar_descarga:
            cached = _cargar_cache(lat, lon)
            if cached is not None and _cache_fresca(cached):
                resultados[(lat, lon)] = cached
                continue
        a_descargar.append(c)

    n_cache    = len(resultados)
    n_descarga = len(a_descargar)

    if n_cache:
        print(f"[clima_actual] {n_cache}/{len(celdas)} celdas servidas desde cache.")
    if n_descarga:
        print(f"[clima_actual] Descargando {n_descarga} celdas de Open-Meteo "
              f"({max_workers} hilos)...")

    if a_descargar:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futuros = {
                executor.submit(
                    obtener_clima_reciente,
                    c["lat"], c["lon"], dias_pasados, forzar_descarga,
                ): (c["lat"], c["lon"])
                for c in a_descargar
            }
            for futuro in as_completed(futuros):
                lat, lon = futuros[futuro]
                try:
                    resultados[(lat, lon)] = futuro.result()
                except Exception as exc:
                    print(f"[clima_actual] Excepcion lat={lat}, lon={lon}: {exc}")
                    resultados[(lat, lon)] = None

    ok = sum(1 for v in resultados.values() if v is not None)
    print(f"[clima_actual] {ok}/{len(celdas)} celdas disponibles en total.")
    return resultados


def limpiar_cache() -> int:
    """Elimina todos los archivos de cache. Retorna el numero de archivos borrados."""
    n = 0
    for fname in os.listdir(CACHE_DIR):
        if fname.endswith(".parquet"):
            try:
                os.remove(os.path.join(CACHE_DIR, fname))
                n += 1
            except Exception:
                pass
    print(f"[clima_actual] Cache limpiada: {n} archivos eliminados.")
    return n
