"""
Utilidades compartidas para el predictor de heladas de Puno.

Contiene:
  - Definicion de parametros NASA POWER
  - Constantes del proyecto
  - Funciones de carga de datos y provincias
"""

import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATOS_CRUDOS = os.path.join(BASE_DIR, "data", "datos_crudos.csv")
DATOS_LIMPIOS = os.path.join(BASE_DIR, "data", "processed", "datos_limpios.csv")
DATASET_TRAIN = os.path.join(BASE_DIR, "data", "processed", "dataset_train.csv")
PROVINCIAS_CSV = os.path.join(BASE_DIR, "provincias_puno.csv")
MODELO_ALTURA = os.path.join(BASE_DIR, "models", "modelo_altura.pkl")
MODELO_REGIONAL = os.path.join(BASE_DIR, "models", "modelo_regional.pkl")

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

FILL_VALUE = -999.0


def cargar_datos_crudos():
    """Carga el archivo datos_crudos.csv si existe."""
    if os.path.exists(DATOS_CRUDOS):
        return pd.read_csv(DATOS_CRUDOS)
    return None


def cargar_datos_limpios():
    """Carga los datos limpios y ordenados si existen."""
    if os.path.exists(DATOS_LIMPIOS):
        return pd.read_csv(DATOS_LIMPIOS)
    return None


def cargar_provincias():
    """Carga las coordenadas y altitudes de las provincias de Puno."""
    if os.path.exists(PROVINCIAS_CSV):
        return pd.read_csv(PROVINCIAS_CSV)
    return None
