"""
Modulo de prediccion de heladas para Puno.
================================================================
Soporta 4 algoritmos + ensemble por familia:

  Familia A (modelo por provincia): lat, lon, elev + 34 base = 37 features
  Familia B (modelo regional):      34 base features

Algoritmos disponibles:  xgb | rf | lgbm | et | ensemble
Ensemble = promedio de probabilidades de los 4 algoritmos del mismo tipo.

Los umbrales optimos se leen de models/thresholds.json.
Si no existe el archivo, se usa 0.5 como fallback.
"""

import os
import json
import numpy as np
import pandas as pd
import joblib

BASE_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR       = os.path.join(BASE_DIR, "models")
THRESHOLDS_PATH = os.path.join(MODEL_DIR, "thresholds.json")
DATOS_LIMPIOS   = os.path.join(BASE_DIR, "data", "processed", "datos_limpios.csv")
PROVINCIAS_CSV  = os.path.join(BASE_DIR, "provincias_puno.csv")

# Rutas de los 8 modelos
_PATHS = {
    "a_xgb":  os.path.join(MODEL_DIR, "modelo_altura.pkl"),
    "a_rf":   os.path.join(MODEL_DIR, "modelo_altura_rf.pkl"),
    "a_lgbm": os.path.join(MODEL_DIR, "modelo_altura_lgbm.pkl"),
    "a_et":   os.path.join(MODEL_DIR, "modelo_altura_et.pkl"),
    "b_xgb":  os.path.join(MODEL_DIR, "modelo_regional.pkl"),
    "b_rf":   os.path.join(MODEL_DIR, "modelo_regional_rf.pkl"),
    "b_lgbm": os.path.join(MODEL_DIR, "modelo_regional_lgbm.pkl"),
    "b_et":   os.path.join(MODEL_DIR, "modelo_regional_et.pkl"),
}

ALGORITMOS_VALIDOS = {"xgb", "rf", "lgbm", "et", "ensemble"}

PARAMETROS = [
    "T2M", "T2M_MIN", "T2M_MAX", "T2MDEW",
    "RH2M", "WS2M", "PRECTOTCORR", "PS", "QV2M",
]

FEATURE_ORDER_BASE = [
    "dia_del_anio", "mes",
    "dia_sin", "dia_cos",
    "mes_sin", "mes_cos",
    "T2M", "T2M_MIN", "T2M_MAX", "T2MDEW",
    "RH2M", "WS2M", "PRECTOTCORR", "PS", "QV2M",
    "amplitud_termica",
    "DEW_DEFICIT",
    "T2M_MIN_lag1", "T2M_MIN_lag2", "T2M_MIN_lag3",
    "T2M_MAX_lag1", "T2M_MAX_lag2", "T2M_MAX_lag3",
    "T2MDEW_lag1", "RH2M_lag1", "WS2M_lag1",
    "PRECTOTCORR_lag1", "PS_lag1",
    "amplitud_lag1",
    "T2M_MIN_delta1",
    "T2M_MIN_delta2",
    "T2M_MIN_roll3_mean", "T2M_MIN_roll7_mean", "T2M_MIN_roll7_std",
]

FEATURE_ORDER_A = ["lat", "lon", "elev"] + FEATURE_ORDER_BASE
FEATURE_ORDER_B = FEATURE_ORDER_BASE


# ─────────────────────────────────────────────────────────────────────────────
# Utilidades geometricas
# ─────────────────────────────────────────────────────────────────────────────

def haversine_distance(lat1, lon1, lat2, lon2):
    """Distancia en km entre dos coordenadas (formula de Haversine)."""
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = (np.sin(dlat / 2) ** 2 +
         np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) *
         np.sin(dlon / 2) ** 2)
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return R * c


def celda_mas_cercana(lat_obj, lon_obj, df):
    """Encuentra la celda de grilla NASA mas cercana a un punto."""
    celdas = df[["lat", "lon"]].drop_duplicates()
    distancias = celdas.apply(
        lambda row: haversine_distance(lat_obj, lon_obj, row["lat"], row["lon"]),
        axis=1,
    )
    idx = distancias.idxmin()
    return celdas.loc[idx, "lat"], celdas.loc[idx, "lon"], distancias.min()


# ─────────────────────────────────────────────────────────────────────────────
# Construccion de features
# ─────────────────────────────────────────────────────────────────────────────

def construir_features(fila_datos, dias_previos_df, incluir_espaciales=False,
                       lat=None, lon=None, elev=None):
    """Construye el vector de features a partir de datos de un dia."""
    row = fila_datos.iloc[0] if isinstance(fila_datos, pd.DataFrame) else fila_datos

    features = {}
    fecha        = row["fecha"]
    ts           = pd.Timestamp(fecha)
    dia_del_anio = ts.timetuple().tm_yday
    mes          = ts.month

    features["dia_del_anio"] = dia_del_anio
    features["mes"]          = mes
    features["dia_sin"]      = np.sin(2 * np.pi * dia_del_anio / 365.25)
    features["dia_cos"]      = np.cos(2 * np.pi * dia_del_anio / 365.25)
    features["mes_sin"]      = np.sin(2 * np.pi * mes / 12.0)
    features["mes_cos"]      = np.cos(2 * np.pi * mes / 12.0)

    for p in PARAMETROS:
        features[p] = row[p]

    features["amplitud_termica"] = features["T2M_MAX"] - features["T2M_MIN"]
    features["DEW_DEFICIT"]      = features["T2M_MIN"] - features["T2MDEW"]

    if dias_previos_df is not None and len(dias_previos_df) > 0:
        prev = dias_previos_df.sort_values("fecha")

        for lag in [1, 2, 3]:
            if lag <= len(prev):
                features[f"T2M_MIN_lag{lag}"] = float(prev.iloc[-lag]["T2M_MIN"])
                features[f"T2M_MAX_lag{lag}"] = float(prev.iloc[-lag]["T2M_MAX"])
            else:
                features[f"T2M_MIN_lag{lag}"] = features["T2M_MIN"]
                features[f"T2M_MAX_lag{lag}"] = features["T2M_MAX"]

        for col, lag_key in [
            ("T2MDEW",       "T2MDEW_lag1"),
            ("RH2M",         "RH2M_lag1"),
            ("WS2M",         "WS2M_lag1"),
            ("PRECTOTCORR",  "PRECTOTCORR_lag1"),
            ("PS",           "PS_lag1"),
        ]:
            features[lag_key] = float(prev.iloc[-1][col]) if len(prev) >= 1 else features[col]

        if len(prev) >= 1:
            prev_amp = float(prev.iloc[-1]["T2M_MAX"]) - float(prev.iloc[-1]["T2M_MIN"])
            features["amplitud_lag1"]   = prev_amp
            features["T2M_MIN_delta1"]  = features["T2M_MIN"] - float(prev.iloc[-1]["T2M_MIN"])
        else:
            features["amplitud_lag1"]   = features["amplitud_termica"]
            features["T2M_MIN_delta1"]  = 0.0

        if len(prev) >= 2:
            features["T2M_MIN_delta2"] = (float(prev.iloc[-1]["T2M_MIN"])
                                          - float(prev.iloc[-2]["T2M_MIN"]))
        else:
            features["T2M_MIN_delta2"] = 0.0

        tmin_3d = list(prev["T2M_MIN"].iloc[-3:]) + [features["T2M_MIN"]]
        features["T2M_MIN_roll3_mean"] = float(np.mean(tmin_3d[-3:]))

        tmin_7d = list(prev["T2M_MIN"].iloc[-7:]) + [features["T2M_MIN"]]
        features["T2M_MIN_roll7_mean"] = float(np.mean(tmin_7d[-7:]))
        features["T2M_MIN_roll7_std"]  = float(np.std(tmin_7d[-7:])) if len(tmin_7d) >= 2 else 0.0

    else:
        for lag in [1, 2, 3]:
            features[f"T2M_MIN_lag{lag}"] = features["T2M_MIN"]
            features[f"T2M_MAX_lag{lag}"] = features["T2M_MAX"]
        features["T2MDEW_lag1"]        = features["T2MDEW"]
        features["RH2M_lag1"]          = features["RH2M"]
        features["WS2M_lag1"]          = features["WS2M"]
        features["PRECTOTCORR_lag1"]   = features["PRECTOTCORR"]
        features["PS_lag1"]            = features["PS"]
        features["amplitud_lag1"]      = features["amplitud_termica"]
        features["T2M_MIN_delta1"]     = 0.0
        features["T2M_MIN_delta2"]     = 0.0
        features["T2M_MIN_roll3_mean"] = features["T2M_MIN"]
        features["T2M_MIN_roll7_mean"] = features["T2M_MIN"]
        features["T2M_MIN_roll7_std"]  = 0.0

    if incluir_espaciales:
        features["lat"]  = lat
        features["lon"]  = lon
        features["elev"] = elev

    return features


# ─────────────────────────────────────────────────────────────────────────────
# Clase principal
# ─────────────────────────────────────────────────────────────────────────────

class PredictorHeladas:
    """Predictor de heladas con soporte para 4 algoritmos + ensemble."""

    def __init__(self):
        self._modelos   = {}   # clave: "a_xgb", "a_rf", etc.
        self.df         = None
        self.provincias = None
        self.thresholds = {}
        self._cargar()

    # ------------------------------------------------------------------
    # Carga
    # ------------------------------------------------------------------

    def _cargar(self):
        """Carga modelos, datos, provincias y umbrales."""
        for key, path in _PATHS.items():
            if os.path.exists(path):
                self._modelos[key] = joblib.load(path)

        if os.path.exists(DATOS_LIMPIOS):
            self.df = pd.read_csv(DATOS_LIMPIOS, parse_dates=["fecha"])
        if os.path.exists(PROVINCIAS_CSV):
            self.provincias = pd.read_csv(PROVINCIAS_CSV)
        if os.path.exists(THRESHOLDS_PATH):
            with open(THRESHOLDS_PATH) as f:
                self.thresholds = json.load(f)

    # ------------------------------------------------------------------
    # Propiedades de conveniencia
    # ------------------------------------------------------------------

    @property
    def modelo_a(self):
        """Modelo A XGBoost (retrocompatibilidad)."""
        return self._modelos.get("a_xgb")

    @property
    def modelo_b(self):
        """Modelo B XGBoost (retrocompatibilidad)."""
        return self._modelos.get("b_xgb")

    @property
    def ultima_fecha(self):
        if self.df is not None:
            return self.df["fecha"].max()
        return None

    @property
    def fechas_disponibles(self):
        if self.df is not None:
            return sorted(self.df["fecha"].unique())
        return []

    @property
    def lista_provincias(self):
        if self.provincias is not None:
            return sorted(self.provincias["provincia"].tolist())
        return []

    # ------------------------------------------------------------------
    # Umbrales
    # ------------------------------------------------------------------

    def get_umbral(self, tipo: str, modelo: str = "xgb") -> float:
        """Devuelve el umbral optimo segun tipo ('a'/'b') y algoritmo.

        tipo   : 'a' (provincia) o 'b' (regional)
        modelo : 'xgb' | 'rf' | 'lgbm' | 'et' | 'ensemble'
        """
        if modelo == "ensemble":
            key = f"ensemble_{tipo}"
        else:
            key = f"modelo_{tipo}_{modelo}"
        return self.thresholds.get(key, 0.5)

    # Aliases de retrocompatibilidad
    def get_umbral_a(self) -> float:
        return self.get_umbral("a", "xgb")

    def get_umbral_b(self) -> float:
        return self.get_umbral("b", "xgb")

    # ------------------------------------------------------------------
    # Prediccion por provincia (Modelo A)
    # ------------------------------------------------------------------

    def predecir_provincia(self, provincia, fecha=None, umbral=None,
                           modelo: str = "xgb", tipo_modelo: str = "a"):
        """Predice probabilidad de helada para una provincia.

        modelo      : 'xgb' | 'rf' | 'lgbm' | 'et' | 'ensemble'
        tipo_modelo : 'a' (37 features con lat/lon/elev) | 'b' (34 features solo clima)
        """
        if modelo not in ALGORITMOS_VALIDOS:
            return {"error": f"Algoritmo no valido: {modelo}. Use uno de {ALGORITMOS_VALIDOS}"}
        if tipo_modelo not in ("a", "b"):
            return {"error": f"tipo_modelo no valido: {tipo_modelo}. Use 'a' o 'b'"}
        if self.df is None:
            return {"error": "Datos historicos no cargados"}

        if fecha is None:
            fecha = self.ultima_fecha
        fecha = pd.Timestamp(fecha)

        if umbral is None:
            umbral = self.get_umbral(tipo_modelo, modelo)

        prov = self.provincias[self.provincias["provincia"] == provincia]
        if len(prov) == 0:
            return {"error": f"Provincia no encontrada: {provincia}"}

        lat_p  = prov.iloc[0]["lat"]
        lon_p  = prov.iloc[0]["lon"]
        elev_p = prov.iloc[0]["elev_m"]

        celda_lat, celda_lon, dist_km = celda_mas_cercana(lat_p, lon_p, self.df)

        datos_celda = self.df[
            (self.df["lat"] == celda_lat) &
            (self.df["lon"] == celda_lon)
        ].sort_values("fecha")

        datos_fecha = datos_celda[datos_celda["fecha"] == fecha]
        if len(datos_fecha) == 0:
            return {"error": f"Sin datos para la fecha {fecha.date()}"}

        previos = datos_celda[datos_celda["fecha"] < fecha].tail(30)

        if tipo_modelo == "a":
            features = construir_features(
                datos_fecha, previos,
                incluir_espaciales=True,
                lat=lat_p, lon=lon_p, elev=elev_p,
            )
            X     = pd.DataFrame([features])[FEATURE_ORDER_A]
            proba = self._proba_a(X, modelo)
        else:
            features = construir_features(datos_fecha, previos)
            X        = pd.DataFrame([features])[FEATURE_ORDER_B]
            proba    = self._proba_b(X, modelo)

        prediccion = int(proba >= umbral)

        return {
            "provincia":           provincia,
            "fecha_consulta":      fecha.date().isoformat(),
            "fecha_predicha":      (fecha + pd.Timedelta(days=1)).date().isoformat(),
            "probabilidad_helada": round(proba, 4),
            "prediccion":          "HELADA" if prediccion == 1 else "NO HELADA",
            "probabilidad_pct":    round(proba * 100, 1),
            "umbral_usado":        round(umbral, 3),
            "algoritmo":           modelo,
            "tipo_modelo":         tipo_modelo,
            "celda_nasa":          {"lat": celda_lat, "lon": celda_lon,
                                    "distancia_km": round(dist_km, 1)},
            "provincia_coords":    {"lat": lat_p, "lon": lon_p, "elev_m": elev_p},
            "datos_del_dia": {
                "T2M_MIN": float(datos_fecha.iloc[0]["T2M_MIN"]),
                "T2M_MAX": float(datos_fecha.iloc[0]["T2M_MAX"]),
                "T2M":     float(datos_fecha.iloc[0]["T2M"]),
                "RH2M":    float(datos_fecha.iloc[0]["RH2M"]),
            },
        }

    # ------------------------------------------------------------------
    # Prediccion regional (Modelo B)
    # ------------------------------------------------------------------

    def predecir_region(self, fecha=None, umbral=None, modelo: str = "xgb",
                        tipo_modelo: str = "b"):
        """Predice heladas para toda la region de Puno.

        modelo      : 'xgb' | 'rf' | 'lgbm' | 'et' | 'ensemble'
        tipo_modelo : 'a' (37 features con lat/lon/elev) | 'b' (34 features solo clima)
        """
        if modelo not in ALGORITMOS_VALIDOS:
            return {"error": f"Algoritmo no valido: {modelo}. Use uno de {ALGORITMOS_VALIDOS}"}
        if tipo_modelo not in ("a", "b"):
            return {"error": f"tipo_modelo no valido: {tipo_modelo}. Use 'a' o 'b'"}
        if self.df is None:
            return {"error": "Datos historicos no cargados"}

        if fecha is None:
            fecha = self.ultima_fecha
        fecha = pd.Timestamp(fecha)

        if umbral is None:
            umbral = self.get_umbral(tipo_modelo, modelo)

        celdas        = self.df[["lat", "lon", "elev"]].drop_duplicates()
        predicciones  = []
        total_heladas = 0

        for _, celda in celdas.iterrows():
            lat_c  = celda["lat"]
            lon_c  = celda["lon"]
            elev_c = celda["elev"]

            datos_celda = self.df[
                (self.df["lat"] == lat_c) &
                (self.df["lon"] == lon_c)
            ].sort_values("fecha")

            datos_fecha = datos_celda[datos_celda["fecha"] == fecha]
            if len(datos_fecha) == 0:
                continue

            previos = datos_celda[datos_celda["fecha"] < fecha].tail(30)

            if tipo_modelo == "a":
                features = construir_features(
                    datos_fecha, previos,
                    incluir_espaciales=True,
                    lat=lat_c, lon=lon_c, elev=elev_c,
                )
                X     = pd.DataFrame([features])[FEATURE_ORDER_A]
                proba = self._proba_a(X, modelo)
            else:
                features = construir_features(datos_fecha, previos)
                X        = pd.DataFrame([features])[FEATURE_ORDER_B]
                proba    = self._proba_b(X, modelo)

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
            return {"error": f"Sin datos para la fecha {fecha.date()}"}

        n_total        = len(predicciones)
        proba_promedio = np.mean([p["probabilidad_helada"] for p in predicciones])
        proba_max      = max(p["probabilidad_helada"] for p in predicciones)

        pct = total_heladas / n_total
        if pct >= 0.5:
            nivel = "ALTO"
        elif pct >= 0.25:
            nivel = "MODERADO"
        elif pct >= 0.05:
            nivel = "BAJO"
        else:
            nivel = "MUY BAJO"

        return {
            "fecha_consulta":        fecha.date().isoformat(),
            "fecha_predicha":        (fecha + pd.Timedelta(days=1)).date().isoformat(),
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

    # ------------------------------------------------------------------
    # Helpers internos: calculo de probabilidad
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Prediccion desde datos manuales
    # ------------------------------------------------------------------

    def predecir_desde_datos(self, datos: dict, provincia: str,
                             modelo: str = "xgb", tipo_modelo: str = "a",
                             umbral: float = None) -> dict:
        """Predice helada a partir de datos meteorologicos ingresados manualmente.

        Parametros
        ----------
        datos : dict con claves obligatorias:
                  fecha, T2M, T2M_MIN, T2M_MAX, T2MDEW,
                  RH2M, WS2M, PRECTOTCORR, PS, QV2M
        provincia   : nombre de la provincia (para lat/lon/elev con tipo_modelo='a')
        modelo      : 'xgb' | 'rf' | 'lgbm' | 'et' | 'ensemble'
        tipo_modelo : 'a' (37 features) | 'b' (34 features)
        umbral      : umbral de decision (usa el optimo si es None)

        Notas
        -----
        Sin datos historicos previos, los rezagos se rellenan automaticamente
        con el valor del dia actual (comportamiento de construir_features cuando
        dias_previos_df=None).
        """
        if modelo not in ALGORITMOS_VALIDOS:
            return {"error": f"Algoritmo no valido: {modelo}"}
        if tipo_modelo not in ("a", "b"):
            return {"error": f"tipo_modelo no valido: {tipo_modelo}. Use 'a' o 'b'"}

        if umbral is None:
            umbral = self.get_umbral(tipo_modelo, modelo)

        # Coordenadas de la provincia (necesarias siempre para identificarla)
        if self.provincias is None:
            return {"error": "Datos de provincias no cargados"}
        prov = self.provincias[self.provincias["provincia"] == provincia]
        if len(prov) == 0:
            return {"error": f"Provincia no encontrada: {provincia}"}
        lat_p  = float(prov.iloc[0]["lat"])
        lon_p  = float(prov.iloc[0]["lon"])
        elev_p = float(prov.iloc[0]["elev_m"])

        # Construir DataFrame de una fila a partir del dict
        campos_requeridos = [
            "fecha", "T2M", "T2M_MIN", "T2M_MAX", "T2MDEW",
            "RH2M", "WS2M", "PRECTOTCORR", "PS", "QV2M",
        ]
        for c in campos_requeridos:
            if c not in datos:
                return {"error": f"Campo obligatorio faltante: {c}"}

        try:
            fila = pd.DataFrame([datos])
            fila["fecha"] = pd.to_datetime(fila["fecha"])
            for col in campos_requeridos[1:]:
                fila[col] = fila[col].astype(float)
        except Exception as e:
            return {"error": f"Error al procesar datos: {e}"}

        fecha = pd.Timestamp(datos["fecha"])

        # Features (sin datos historicos -> rezagos = valor actual)
        if tipo_modelo == "a":
            features = construir_features(
                fila, None,
                incluir_espaciales=True,
                lat=lat_p, lon=lon_p, elev=elev_p,
            )
            X     = pd.DataFrame([features])[FEATURE_ORDER_A]
            proba = self._proba_a(X, modelo)
        else:
            features = construir_features(fila, None)
            X        = pd.DataFrame([features])[FEATURE_ORDER_B]
            proba    = self._proba_b(X, modelo)

        prediccion = int(proba >= umbral)

        return {
            "provincia":           provincia,
            "fuente_datos":        "Manual",
            "fecha_consulta":      fecha.date().isoformat(),
            "fecha_predicha":      (fecha + pd.Timedelta(days=1)).date().isoformat(),
            "probabilidad_helada": round(proba, 4),
            "prediccion":          "HELADA" if prediccion == 1 else "NO HELADA",
            "probabilidad_pct":    round(proba * 100, 1),
            "umbral_usado":        round(umbral, 3),
            "algoritmo":           modelo,
            "tipo_modelo":         tipo_modelo,
            "provincia_coords":    {"lat": lat_p, "lon": lon_p, "elev_m": elev_p},
            "datos_del_dia": {
                "T2M_MIN": float(datos["T2M_MIN"]),
                "T2M_MAX": float(datos["T2M_MAX"]),
                "T2M":     float(datos["T2M"]),
                "RH2M":    float(datos["RH2M"]),
            },
        }

    # ------------------------------------------------------------------
    # Helpers internos: calculo de probabilidad
    # ------------------------------------------------------------------

    def _proba_a(self, X: pd.DataFrame, modelo: str) -> float:
        """Probabilidad Modelo A para la fila X."""
        if modelo == "ensemble":
            probas = []
            for alg in ("xgb", "rf", "lgbm", "et"):
                m = self._modelos.get(f"a_{alg}")
                if m is not None:
                    probas.append(float(m.predict_proba(X)[0, 1]))
            return float(np.mean(probas)) if probas else 0.0
        m = self._modelos.get(f"a_{modelo}")
        if m is None:
            return 0.0
        return float(m.predict_proba(X)[0, 1])

    def _proba_b(self, X: pd.DataFrame, modelo: str) -> float:
        """Probabilidad Modelo B para la fila X."""
        if modelo == "ensemble":
            probas = []
            for alg in ("xgb", "rf", "lgbm", "et"):
                m = self._modelos.get(f"b_{alg}")
                if m is not None:
                    probas.append(float(m.predict_proba(X)[0, 1]))
            return float(np.mean(probas)) if probas else 0.0
        m = self._modelos.get(f"b_{modelo}")
        if m is None:
            return 0.0
        return float(m.predict_proba(X)[0, 1])
