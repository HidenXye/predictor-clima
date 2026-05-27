"""
PASO 1: Descarga de datos meteorologicos desde NASA POWER API
================================================================
Uso: python src/download_data.py

Estrategia:
  1. Una llamada regional (T2M_MIN, 3 dias) para obtener la grilla de celdas.
  2. Para cada celda, una llamada point con los 9 parametros y rango completo.
  3. Consolidar todo en data/datos_crudos.csv

La API point acepta hasta 20 parametros y no tiene limite de fechas.
La grilla es 0.5 lat x 0.625 lon (resolucion nativa MERRA-2).
"""

import os
import json
import time
import requests
import pandas as pd
from datetime import datetime

# --- configuracion ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
os.makedirs(RAW_DIR, exist_ok=True)

START_DATE = "20000101"
END_DATE = "20260331"
LAT_MIN, LAT_MAX = -18.0, -13.0
LON_MIN, LON_MAX = -72.0, -68.0
COMMUNITY = "AG"

PARAMETROS = [
    "T2M",
    "T2M_MIN",
    "T2M_MAX",
    "T2MDEW",
    "RH2M",
    "WS2M",
    "PRECTOTCORR",
    "PS",
    "QV2M",
]

REGIONAL_URL = "https://power.larc.nasa.gov/api/temporal/daily/regional"
POINT_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
DELAY = 0.5  # segundos entre peticiones


def obtener_grilla():
    """Obtiene las coordenadas de todas las celdas via API regional."""
    print("Obteniendo grilla de celdas...", end=" ", flush=True)
    url = (
        f"{REGIONAL_URL}?"
        f"latitude-min={LAT_MIN}&latitude-max={LAT_MAX}&"
        f"longitude-min={LON_MIN}&longitude-max={LON_MAX}&"
        f"parameters=T2M_MIN&community={COMMUNITY}&"
        f"start=20200101&end=20200103&format=JSON"
    )
    resp = requests.get(url, timeout=60)
    data = resp.json()
    celdas = []
    for feat in data["features"]:
        lon, lat, elev = feat["geometry"]["coordinates"]
        celdas.append({
            "lat": round(lat, 4),
            "lon": round(lon, 4),
            "elev": round(elev, 2),
        })
    celdas.sort(key=lambda c: (c["lat"], c["lon"]))
    print(f"OK ({len(celdas)} celdas)")
    return celdas


def descargar_punto(lat, lon):
    """Descarga todos los parametros para una coordenada via API point."""
    params_str = ",".join(PARAMETROS)
    url = (
        f"{POINT_URL}?"
        f"parameters={params_str}&community={COMMUNITY}&"
        f"longitude={lon}&latitude={lat}&"
        f"start={START_DATE}&end={END_DATE}&"
        f"format=JSON"
    )
    resp = requests.get(url, timeout=120)
    if resp.status_code == 200:
        return resp.json()
    return None


def descargar_todos_los_puntos(celdas):
    """Descarga datos para todas las celdas de la grilla."""
    print(f"Descargando {len(celdas)} celdas (9 parametros, "
          f"{START_DATE[:4]}-{START_DATE[4:6]}-{START_DATE[6:8]} a "
          f"{END_DATE[:4]}-{END_DATE[4:6]}-{END_DATE[6:8]})...")
    print("-" * 60)

    resultados = []
    errores = 0

    for i, celda in enumerate(celdas, 1):
        lat, lon = celda["lat"], celda["lon"]
        print(f"[{i:3d}/{len(celdas)}] lat={lat:7.2f} lon={lon:8.3f} ...",
              end=" ", flush=True)

        data = descargar_punto(lat, lon)
        if data:
            lat_s = str(lat).replace(".", "p").replace("-", "m")
            lon_s = str(lon).replace(".", "p").replace("-", "m")
            fname = f"nasa_lat{lat_s}_lon{lon_s}.json"
            path = os.path.join(RAW_DIR, fname)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
            n_dias = len(data["properties"]["parameter"]["T2M"])
            print(f"OK ({n_dias} dias)")
            resultados.append(data)
        else:
            print("ERROR - reintentando...", end=" ", flush=True)
            time.sleep(2)
            data = descargar_punto(lat, lon)
            if data:
                fname = f"nasa_lat{lat}_lon{lon}.json".replace(".", "_")
                path = os.path.join(RAW_DIR, fname)
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False)
                n_dias = len(data["properties"]["parameter"]["T2M"])
                print(f"OK ({n_dias} dias)")
                resultados.append(data)
            else:
                print("ERROR definitivo")
                errores += 1

        if i < len(celdas):
            time.sleep(DELAY)

    print("-" * 60)
    print(f"Descargadas: {len(resultados)}/{len(celdas)} celdas con exito")
    if errores:
        print(f"Errores: {errores}")
    return resultados


def procesar_punto_a_filas(data):
    """Convierte la respuesta JSON point en una lista de filas (diccionarios)."""
    lon = data["geometry"]["coordinates"][0]
    lat = data["geometry"]["coordinates"][1]
    elev = data["geometry"]["coordinates"][2]

    params_data = data["properties"]["parameter"]

    filas = []
    fechas = sorted(params_data[PARAMETROS[0]].keys())

    for fecha in fechas:
        fila = {
            "lat": round(lat, 4),
            "lon": round(lon, 4),
            "elev": round(elev, 2),
            "fecha": fecha,
        }
        for param in PARAMETROS:
            valor = params_data[param].get(fecha, -999.0)
            fila[param] = valor
        filas.append(fila)

    return filas


def mergear_todos_los_json():
    """Lee todos los JSONs guardados y los consolida en un CSV."""
    print("\n" + "-" * 60)
    print("Consolidando todos los JSONs en CSV...")

    todas_filas = []
    archivos = sorted(os.listdir(RAW_DIR))

    for archivo in archivos:
        if not archivo.startswith("nasa_lat") or not archivo.endswith(".json"):
            continue
        path = os.path.join(RAW_DIR, archivo)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        filas = procesar_punto_a_filas(data)
        todas_filas.extend(filas)

    df = pd.DataFrame(todas_filas)

    columnas_orden = ["lat", "lon", "elev", "fecha"] + PARAMETROS
    df = df[columnas_orden]
    df = df.sort_values(["fecha", "lat", "lon"]).reset_index(drop=True)

    out_csv = os.path.join(BASE_DIR, "data", "datos_crudos.csv")
    df.to_csv(out_csv, index=False)

    print(f"  Celdas unicas: {df[['lat','lon']].drop_duplicates().shape[0]}")
    print(f"  Fechas unicas: {df['fecha'].nunique()}")
    print(f"  Total filas:   {len(df):,}")
    print(f"  Columnas:      {list(df.columns)}")
    meta_size_mb = os.path.getsize(out_csv) / 1024 / 1024
    print(f"  Guardado:      {out_csv}")
    print(f"  Tamano disco:  {meta_size_mb:.1f} MB")

    return df


def main():
    print("=" * 60)
    print("PASO 1: Descarga de datos NASA POWER para Puno")
    print("=" * 60)
    print(f"Periodo: {START_DATE[:4]}-{START_DATE[4:6]}-{START_DATE[6:8]}"
          f"  ->  {END_DATE[:4]}-{END_DATE[4:6]}-{END_DATE[6:8]}")
    print(f"Region: lat [{LAT_MIN}, {LAT_MAX}], lon [{LON_MIN}, {LON_MAX}]")
    print(f"Parametros: {len(PARAMETROS)}")
    print("-" * 60)

    celdas = obtener_grilla()
    descargar_todos_los_puntos(celdas)
    df = mergear_todos_los_json()

    print("\n" + "=" * 60)
    print("PASO 1 COMPLETADO")
    print("=" * 60)
    return df


if __name__ == "__main__":
    main()
