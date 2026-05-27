"""
PASO 6 (v2): Interfaz grafica Tkinter para el Predictor de Heladas - Puno
==========================================================================
Uso: python app.py

Enrutamiento automatico por fecha:
  fecha <= 2026-04-30          -> datos NASA POWER locales (historico)
  fecha en (2026-04-30, hoy+11d] -> Open-Meteo (tiempo real / pronostico)
  fecha > hoy+11d              -> Error (fuera de rango de pronostico)

Algoritmos disponibles:
  XGBoost | Random Forest | LightGBM | ExtraTrees | Ensemble (promedio 4)
  El umbral optimo se ajusta automaticamente al cambiar el algoritmo.
"""

import os
import sys
import threading
import tkinter as tk
from tkinter import ttk, messagebox
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from predict import PredictorHeladas

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Fecha tope de la API NASA POWER
NASA_END_DATE = pd.Timestamp("2026-04-30")

COLOR_HELADA    = "#E74C3C"
COLOR_NO_HELADA = "#2ECC71"
COLOR_FONDO     = "#1C1C1E"
COLOR_TEXTO     = "#ECF0F1"
COLOR_FRAME     = "#2D2D30"
COLOR_BOTON     = "#3498DB"
COLOR_ENTRY     = "#3C3C40"
COLOR_LIVE      = "#F39C12"

# Mapeo etiqueta -> clave de algoritmo
ALGORITMO_MAP = {
    "XGBoost":      "xgb",
    "Random Forest": "rf",
    "LightGBM":     "lgbm",
    "ExtraTrees":   "et",
    "Ensemble":     "ensemble",
}

# Mapeo etiqueta -> familia de modelo
TIPO_MODELO_MAP = {
    "Modelo A (con altura)": "a",
    "Modelo B (solo clima)": "b",
}


class PredictorApp:
    """Aplicacion principal Tkinter."""

    def __init__(self, root):
        self.root = root
        self.root.title("Predictor de Heladas - Puno")
        self.root.geometry("1000x800")
        self.root.configure(bg=COLOR_FONDO)
        self.root.minsize(900, 700)

        self.predictor  = PredictorHeladas()
        self._en_proceso = False
        self.cbar        = None

        self._crear_widgets()
        self._actualizar_info_carga()

        # Fecha por defecto: ultima fecha NASA disponible
        if self.predictor.ultima_fecha is not None:
            self.fecha_var.set(self.predictor.ultima_fecha.strftime("%Y-%m-%d"))

        # Inicializar umbral segun algoritmo por defecto
        self._on_algoritmo_change()

    # =========================================================================
    # Construccion de la interfaz
    # =========================================================================

    def _crear_widgets(self):

        # ── Header ──────────────────────────────────────────────────────────
        header = tk.Frame(self.root, bg=COLOR_FRAME, pady=10)
        header.pack(fill=tk.X)
        tk.Label(
            header,
            text="PREDICTOR DE HELADAS - REGION PUNO",
            font=("Arial", 16, "bold"),
            bg=COLOR_FRAME, fg=COLOR_TEXTO,
        ).pack()
        tk.Label(
            header,
            text="Prediccion de heladas a 24 horas  |  "
                 "Fuente automatica segun fecha: NASA POWER (historico) / Open-Meteo (tiempo real)",
            font=("Arial", 9),
            bg=COLOR_FRAME, fg="#AAAAAA",
        ).pack()

        # ── Frame de seleccion ──────────────────────────────────────────────
        sel_frame = tk.Frame(self.root, bg=COLOR_FONDO, pady=10)
        sel_frame.pack(fill=tk.X, padx=20)

        # Fila 0: Provincia + Fecha + PREDECIR
        tk.Label(
            sel_frame, text="Provincia:", font=("Arial", 10, "bold"),
            bg=COLOR_FONDO, fg=COLOR_TEXTO,
        ).grid(row=0, column=0, sticky="w", padx=(0, 10))

        provincias = ["TODA LA REGION PUNO"] + self.predictor.lista_provincias
        self.provincia_var = tk.StringVar(value=provincias[0])
        self.cmb_provincia = ttk.Combobox(
            sel_frame, textvariable=self.provincia_var,
            values=provincias, state="readonly", width=25,
            font=("Arial", 10),
        )
        self.cmb_provincia.grid(row=0, column=1, padx=5)
        self.cmb_provincia.bind("<<ComboboxSelected>>", self._on_cambio_provincia)

        tk.Label(
            sel_frame, text="Fecha (YYYY-MM-DD):", font=("Arial", 10, "bold"),
            bg=COLOR_FONDO, fg=COLOR_TEXTO,
        ).grid(row=0, column=2, sticky="w", padx=(20, 10))

        self.fecha_var = tk.StringVar()
        self.entry_fecha = tk.Entry(
            sel_frame, textvariable=self.fecha_var,
            font=("Arial", 10), width=12,
            bg=COLOR_ENTRY, fg=COLOR_TEXTO,
            insertbackground=COLOR_TEXTO,
        )
        self.entry_fecha.grid(row=0, column=3, padx=5)

        self.btn_predecir = tk.Button(
            sel_frame, text="PREDECIR", font=("Arial", 10, "bold"),
            bg=COLOR_BOTON, fg="white",
            activebackground="#2980B9", activeforeground="white",
            padx=20, pady=5, cursor="hand2",
            command=self._predecir,
        )
        self.btn_predecir.grid(row=0, column=4, padx=(15, 5))

        self.btn_limpiar_cache = tk.Button(
            sel_frame, text="Limpiar cache",
            font=("Arial", 8), bg=COLOR_ENTRY, fg="#AAAAAA",
            activebackground="#555555", activeforeground=COLOR_TEXTO,
            padx=8, pady=2, cursor="hand2",
            relief="flat", borderwidth=1,
            command=self._limpiar_cache,
        )
        self.btn_limpiar_cache.grid(row=0, column=5, padx=(4, 0))

        # Fila 1: Algoritmo + Tipo de modelo + indicador de fuente automatica
        tk.Label(
            sel_frame, text="Algoritmo:", font=("Arial", 9, "bold"),
            bg=COLOR_FONDO, fg="#AAAAAA",
        ).grid(row=1, column=0, sticky="w", pady=(8, 0))

        self.algoritmo_var = tk.StringVar(value="XGBoost")
        self.cmb_algoritmo = ttk.Combobox(
            sel_frame, textvariable=self.algoritmo_var,
            values=list(ALGORITMO_MAP.keys()),
            state="readonly", width=20,
            font=("Arial", 9),
        )
        self.cmb_algoritmo.grid(row=1, column=1, sticky="w", pady=(8, 0))
        self.cmb_algoritmo.bind("<<ComboboxSelected>>", lambda e: self._on_algoritmo_change())

        tk.Label(
            sel_frame, text="Tipo modelo:", font=("Arial", 9, "bold"),
            bg=COLOR_FONDO, fg="#AAAAAA",
        ).grid(row=1, column=2, sticky="w", padx=(20, 5), pady=(8, 0))

        self.tipo_modelo_var = tk.StringVar(value="Modelo A (con altura)")
        self.cmb_tipo_modelo = ttk.Combobox(
            sel_frame, textvariable=self.tipo_modelo_var,
            values=list(TIPO_MODELO_MAP.keys()),
            state="readonly", width=20,
            font=("Arial", 9),
        )
        self.cmb_tipo_modelo.grid(row=1, column=3, sticky="w", pady=(8, 0))
        self.cmb_tipo_modelo.bind("<<ComboboxSelected>>", lambda e: self._on_algoritmo_change())

        self.lbl_fuente = tk.Label(
            sel_frame, text="",
            font=("Arial", 8, "italic"), bg=COLOR_FONDO, fg=COLOR_LIVE,
        )
        self.lbl_fuente.grid(row=1, column=4, columnspan=2, sticky="w",
                             padx=(20, 0), pady=(8, 0))

        # Fila 2: Slider de umbral
        tk.Label(
            sel_frame, text="Umbral de decision:",
            font=("Arial", 9), bg=COLOR_FONDO, fg="#AAAAAA",
        ).grid(row=2, column=0, sticky="w", pady=(6, 0))

        self.umbral_var = tk.DoubleVar(value=0.74)
        self.slider_umbral = tk.Scale(
            sel_frame, from_=0.10, to=0.90, resolution=0.01,
            orient=tk.HORIZONTAL, variable=self.umbral_var,
            bg=COLOR_FONDO, fg=COLOR_TEXTO, troughcolor=COLOR_ENTRY,
            highlightthickness=0, length=200,
            command=self._on_umbral_change,
        )
        self.slider_umbral.grid(row=2, column=1, columnspan=2, sticky="w", pady=(4, 0))

        self.lbl_umbral_info = tk.Label(
            sel_frame, text="",
            font=("Arial", 8), bg=COLOR_FONDO, fg="#AAAAAA",
        )
        self.lbl_umbral_info.grid(row=2, column=3, columnspan=2, sticky="w",
                                   padx=5, pady=(4, 0))

        # Fila 3: Checkbox Modo Manual
        self.modo_manual = tk.BooleanVar(value=False)
        self.chk_manual = tk.Checkbutton(
            sel_frame, text="Modo Manual  (ingresar datos meteorologicos directamente)",
            variable=self.modo_manual,
            font=("Arial", 9), bg=COLOR_FONDO, fg="#AAAAAA",
            selectcolor=COLOR_ENTRY, activebackground=COLOR_FONDO,
            activeforeground=COLOR_TEXTO,
            command=self._on_modo_manual_change,
        )
        self.chk_manual.grid(row=3, column=0, columnspan=6, sticky="w", pady=(10, 0))

        # ── Frame de entrada manual (oculto por defecto) ─────────────────────
        self.manual_frame = tk.Frame(self.root, bg=COLOR_FRAME, pady=8, padx=12)
        # NO se empaqueta aqui; se muestra/oculta en _on_modo_manual_change

        tk.Label(
            self.manual_frame,
            text="Datos meteorologicos del dia de consulta",
            font=("Arial", 9, "bold"), bg=COLOR_FRAME, fg=COLOR_TEXTO,
        ).grid(row=0, column=0, columnspan=6, sticky="w", pady=(0, 6))

        # 9 parametros en 3 filas x 3 columnas
        _CAMPOS = [
            ("T2M",          "Temp. media (C)",     "10.0"),
            ("T2M_MIN",      "Temp. minima (C)",    "2.0"),
            ("T2M_MAX",      "Temp. maxima (C)",    "18.0"),
            ("T2MDEW",       "Punto rocio (C)",     "0.0"),
            ("RH2M",         "Humedad rel. (%)",    "70.0"),
            ("WS2M",         "Viento 2m (m/s)",     "3.0"),
            ("PRECTOTCORR",  "Precip. (mm/dia)",    "0.0"),
            ("PS",           "Presion (kPa)",       "63.0"),
            ("QV2M",         "Hum. espec. (kg/kg)", "0.005"),
        ]
        self.manual_entries = {}
        for idx, (clave, etiqueta, default) in enumerate(_CAMPOS):
            fila_g = 1 + idx // 3
            col_g  = (idx % 3) * 2
            tk.Label(
                self.manual_frame, text=etiqueta,
                font=("Arial", 8), bg=COLOR_FRAME, fg="#CCCCCC",
                anchor="e", width=17,
            ).grid(row=fila_g, column=col_g, sticky="e", padx=(8, 2), pady=3)
            var = tk.StringVar(value=default)
            entry = tk.Entry(
                self.manual_frame, textvariable=var,
                font=("Arial", 9), width=9,
                bg=COLOR_ENTRY, fg=COLOR_TEXTO,
                insertbackground=COLOR_TEXTO,
            )
            entry.grid(row=fila_g, column=col_g + 1, sticky="w", padx=(0, 12), pady=3)
            self.manual_entries[clave] = var

        tk.Label(
            self.manual_frame,
            text="Nota: sin datos previos, los rezagos se rellenan automaticamente con el valor actual.",
            font=("Arial", 7, "italic"), bg=COLOR_FRAME, fg="#888888",
        ).grid(row=4, column=0, columnspan=6, sticky="w", pady=(4, 0))

        # ── Frame de resultados ──────────────────────────────────────────────
        self.result_frame = tk.Frame(self.root, bg=COLOR_FONDO, pady=10)
        self.result_frame.pack(fill=tk.X, padx=20)

        self.lbl_resultado = tk.Label(
            self.result_frame,
            text="Seleccione provincia, fecha y algoritmo, luego presione PREDECIR",
            font=("Arial", 11),
            bg=COLOR_FONDO, fg="#AAAAAA",
            wraplength=700, justify="center",
        )
        self.lbl_resultado.pack(pady=5)

        self.detalle_frame = tk.Frame(self.result_frame, bg=COLOR_FONDO)
        self.detalle_frame.pack(pady=5)

        # ── Frame del grafico ────────────────────────────────────────────────
        self.grafico_frame = tk.Frame(self.root, bg=COLOR_FONDO)
        self.grafico_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=(5, 10))

        self.fig = Figure(figsize=(9, 4), dpi=100, facecolor=COLOR_FONDO)
        self.ax  = self.fig.add_subplot(111)
        self._estilizar_ax()

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.grafico_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # ── Barra de estado ──────────────────────────────────────────────────
        self.status_bar = tk.Label(
            self.root, text="", font=("Arial", 8),
            bg=COLOR_FRAME, fg="#888888", anchor="w", padx=10,
        )
        self.status_bar.pack(fill=tk.X, side=tk.BOTTOM)

    # =========================================================================
    # Helpers de estilo
    # =========================================================================

    def _estilizar_ax(self):
        self.ax.set_facecolor(COLOR_FONDO)
        self.ax.tick_params(colors=COLOR_TEXTO)
        for spine in ["bottom", "left"]:
            self.ax.spines[spine].set_color("#555555")
        for spine in ["top", "right"]:
            self.ax.spines[spine].set_visible(False)
        self.ax.yaxis.label.set_color(COLOR_TEXTO)
        self.ax.xaxis.label.set_color(COLOR_TEXTO)
        self.ax.title.set_color(COLOR_TEXTO)

    def _actualizar_info_carga(self):
        import glob
        from clima_actual import CACHE_DIR
        cargados = [k for k in self.predictor._modelos]
        info = [f"Modelos cargados: {len(cargados)}/8"]
        if self.predictor.df is not None:
            n_celdas = self.predictor.df[["lat", "lon"]].drop_duplicates().shape[0]
            n_fechas = self.predictor.df["fecha"].nunique()
            info.append(f"Datos: {n_celdas} celdas x {n_fechas} dias")
        if self.predictor.ultima_fecha is not None:
            info.append(f"Ultima fecha NASA: {self.predictor.ultima_fecha.strftime('%Y-%m-%d')}")
        n_cache = len(glob.glob(os.path.join(CACHE_DIR, "*.parquet")))
        info.append(f"Cache Open-Meteo: {n_cache} celdas")
        self.status_bar.config(text=" | ".join(info))

    def _texto_umbral(self, umbral):
        if umbral < 0.35:
            modo = "Sensible (mas alertas, mas falsos positivos)"
        elif umbral < 0.55:
            modo = "Balanceado"
        else:
            modo = "Conservador (menos alertas, menos falsos positivos)"
        return f"Umbral: {umbral:.2f}  ->  {modo}"

    # =========================================================================
    # Enrutamiento automatico de fuente de datos
    # =========================================================================

    def _resolver_fuente(self, fecha: pd.Timestamp):
        """Decide la fuente segun la fecha.

        Retorna ('nasa', fecha) | ('openmeteo', fecha) | ('error', msg)
        """
        hoy = pd.Timestamp.today().normalize()
        limite_pronostico = hoy + pd.Timedelta(days=11)

        if fecha <= NASA_END_DATE:
            return "nasa", fecha
        elif fecha <= limite_pronostico:
            return "openmeteo", fecha
        else:
            return "error", (
                f"Fecha {fecha.date()} fuera de rango.\n"
                f"El pronostico Open-Meteo cubre hasta {limite_pronostico.date()}."
            )

    # =========================================================================
    # Callbacks
    # =========================================================================

    def _limpiar_cache(self):
        """Elimina todos los archivos de cache de Open-Meteo."""
        from clima_actual import limpiar_cache, CACHE_DIR
        import glob
        n_antes = len(glob.glob(os.path.join(CACHE_DIR, "*.parquet")))
        if n_antes == 0:
            messagebox.showinfo("Cache", "No hay archivos de cache que eliminar.")
            return
        if messagebox.askyesno(
            "Limpiar cache",
            f"Se eliminaran {n_antes} archivo(s) de cache de Open-Meteo.\n"
            "La proxima prediccion en tiempo real descargara datos frescos.\n\n"
            "Continuar?"
        ):
            limpiar_cache()
            self._actualizar_info_carga()

    def _on_umbral_change(self, val):
        self.lbl_umbral_info.config(text=self._texto_umbral(float(val)))

    def _on_algoritmo_change(self):
        """Actualiza el slider al umbral optimo segun algoritmo y tipo de modelo."""
        algoritmo   = ALGORITMO_MAP.get(self.algoritmo_var.get(), "xgb")
        tipo_modelo = TIPO_MODELO_MAP.get(self.tipo_modelo_var.get(), "a")
        umbral      = self.predictor.get_umbral(tipo_modelo, algoritmo)
        self.umbral_var.set(round(umbral, 2))
        self.lbl_umbral_info.config(text=self._texto_umbral(umbral))

    def _on_cambio_provincia(self, event=None):
        prov = self.provincia_var.get()
        # Ajustar tipo_modelo por defecto segun provincia seleccionada
        if prov == "TODA LA REGION PUNO":
            self.tipo_modelo_var.set("Modelo B (solo clima)")
        else:
            self.tipo_modelo_var.set("Modelo A (con altura)")
        self._on_algoritmo_change()
        if prov != "TODA LA REGION PUNO" and self.predictor.df is not None:
            try:
                fecha = pd.Timestamp(self.fecha_var.get().strip())
                if fecha <= NASA_END_DATE:
                    self._graficar_historico_provincia(prov)
            except Exception:
                pass

    def _on_modo_manual_change(self):
        """Muestra u oculta el frame de entrada manual y actualiza el indicador de fuente."""
        if self.modo_manual.get():
            self.manual_frame.pack(fill=tk.X, padx=20, pady=(0, 4),
                                   before=self.result_frame)
            self.lbl_fuente.config(text="Fuente: Manual (datos ingresados)", fg="#A29BFE")
        else:
            self.manual_frame.pack_forget()
            self._on_fecha_change()   # restaurar indicador automatico

    def _on_fecha_change(self, *_):
        """Actualiza el indicador de fuente al escribir la fecha."""
        if self.modo_manual.get():
            self.lbl_fuente.config(text="Fuente: Manual (datos ingresados)", fg="#A29BFE")
            return
        try:
            fecha  = pd.Timestamp(self.fecha_var.get().strip())
            fuente, val = self._resolver_fuente(fecha)
            if fuente == "nasa":
                self.lbl_fuente.config(
                    text="Fuente: NASA POWER (datos historicos locales)", fg="#2ECC71"
                )
            elif fuente == "openmeteo":
                self.lbl_fuente.config(
                    text="Fuente: Open-Meteo (tiempo real / pronostico)", fg=COLOR_LIVE
                )
            else:
                self.lbl_fuente.config(text="Fecha fuera de rango", fg=COLOR_HELADA)
        except Exception:
            self.lbl_fuente.config(text="", fg=COLOR_LIVE)

    # =========================================================================
    # Graficos
    # =========================================================================

    def _graficar_historico_provincia(self, provincia):
        prov = self.predictor.provincias[
            self.predictor.provincias["provincia"] == provincia
        ]
        if len(prov) == 0:
            return
        lat_p, lon_p = prov.iloc[0]["lat"], prov.iloc[0]["lon"]
        from predict import celda_mas_cercana
        celda_lat, celda_lon, _ = celda_mas_cercana(lat_p, lon_p, self.predictor.df)

        datos = self.predictor.df[
            (self.predictor.df["lat"] == celda_lat) &
            (self.predictor.df["lon"] == celda_lon)
        ].sort_values("fecha").tail(90)

        self._limpiar_ax()
        colores = ["#E74C3C" if v <= 0 else "#2ECC71" for v in datos["T2M_MIN"]]
        self.ax.bar(range(len(datos)), datos["T2M_MIN"], color=colores, width=1.0)
        self.ax.axhline(y=0, color="#E74C3C", linestyle="--", linewidth=1, alpha=0.7)
        self.ax.set_title(
            f"T2M_MIN historico (NASA POWER) - {provincia} "
            f"(celda {celda_lat:.2f}, {celda_lon:.2f})"
        )
        self.ax.set_ylabel("Temperatura minima (C)")
        self.ax.set_xlabel("Dias recientes (90 dias)")
        ticks  = range(0, len(datos), 15)
        labels = [
            datos.iloc[i]["fecha"].strftime("%m/%d") if i < len(datos) else ""
            for i in ticks
        ]
        self.ax.set_xticks(ticks)
        self.ax.set_xticklabels(labels, rotation=45, fontsize=7, color=COLOR_TEXTO)
        self.canvas.draw()

    def _graficar_live_provincia(self, df_live: pd.DataFrame, provincia: str):
        self._limpiar_ax()
        colores = ["#E74C3C" if v <= 0 else "#2ECC71" for v in df_live["T2M_MIN"]]
        self.ax.bar(range(len(df_live)), df_live["T2M_MIN"], color=colores, width=0.8)
        self.ax.axhline(y=0, color="#E74C3C", linestyle="--", linewidth=1, alpha=0.7)
        self.ax.set_title(f"T2M_MIN reciente (Open-Meteo) - {provincia}")
        self.ax.set_ylabel("Temperatura minima (C)")
        self.ax.set_xlabel(f"Ultimos {len(df_live)} dias")
        ticks  = range(len(df_live))
        labels = [
            pd.Timestamp(df_live.iloc[i]["fecha"]).strftime("%m/%d") for i in ticks
        ]
        self.ax.set_xticks(ticks)
        self.ax.set_xticklabels(labels, rotation=45, fontsize=7, color=COLOR_TEXTO)
        self.canvas.draw()

    def _graficar_region(self, r):
        self._limpiar_ax()
        celdas = r["detalle_celdas"]
        lats   = [c["lat"]  for c in celdas]
        lons   = [c["lon"]  for c in celdas]
        probs  = [c["probabilidad_helada"] * 100 for c in celdas]

        scatter = self.ax.scatter(
            lons, lats, c=probs, cmap="RdYlGn_r",
            s=200, edgecolors="#555555", linewidth=0.5,
            vmin=0, vmax=100,
        )
        self.ax.set_xlabel("Longitud")
        self.ax.set_ylabel("Latitud")
        fuente = r.get("fuente_datos", "NASA POWER")
        alg    = r.get("algoritmo", "xgb")
        tm     = r.get("tipo_modelo", "b").upper()
        self.ax.set_title(
            f"Probabilidad de helada por celda - {r['fecha_predicha']}  "
            f"[{fuente} | Modelo {tm} | {alg}]"
        )
        if self.cbar is not None:
            self.cbar.remove()
            self.cbar = None
        cbar = self.fig.colorbar(scatter, ax=self.ax, label="Probabilidad de helada (%)")
        cbar.ax.yaxis.label.set_color(COLOR_TEXTO)
        cbar.ax.tick_params(colors=COLOR_TEXTO)
        self.cbar = cbar
        self.canvas.draw()

    def _limpiar_ax(self):
        self.ax.clear()
        self._estilizar_ax()

    # =========================================================================
    # Prediccion
    # =========================================================================

    def _predecir(self):
        if self._en_proceso:
            return

        # Modo Manual: ruta directa sin validar fecha de fuente
        if self.modo_manual.get():
            self._predecir_manual()
            return

        fecha_str = self.fecha_var.get().strip()
        try:
            fecha = pd.Timestamp(fecha_str)
        except Exception:
            messagebox.showerror(
                "Error", f"Fecha invalida: '{fecha_str}'\nUse formato YYYY-MM-DD"
            )
            return

        fuente, val = self._resolver_fuente(fecha)

        if fuente == "error":
            messagebox.showerror("Fecha fuera de rango", val)
            return

        if fuente == "nasa":
            self._predecir_nasa(fecha)
        else:
            self._predecir_openmeteo_async()

    # ── Entrada Manual ────────────────────────────────────────────────────

    def _predecir_manual(self):
        provincia   = self.provincia_var.get()
        algoritmo   = ALGORITMO_MAP.get(self.algoritmo_var.get(), "xgb")
        tipo_modelo = TIPO_MODELO_MAP.get(self.tipo_modelo_var.get(), "a")
        umbral      = round(self.umbral_var.get(), 2)

        if provincia == "TODA LA REGION PUNO":
            messagebox.showwarning(
                "Modo Manual",
                "El modo manual predice para una provincia especifica.\n"
                "Selecciona una provincia del listado."
            )
            return

        # Validar fecha
        fecha_str = self.fecha_var.get().strip()
        try:
            fecha = pd.Timestamp(fecha_str)
        except Exception:
            messagebox.showerror("Error", f"Fecha invalida: '{fecha_str}'\nUse formato YYYY-MM-DD")
            return

        # Leer y validar los 9 campos
        datos = {"fecha": fecha_str}
        _CLAVES = ["T2M", "T2M_MIN", "T2M_MAX", "T2MDEW",
                   "RH2M", "WS2M", "PRECTOTCORR", "PS", "QV2M"]
        errores = []
        for clave in _CLAVES:
            raw = self.manual_entries[clave].get().strip()
            try:
                datos[clave] = float(raw)
            except ValueError:
                errores.append(f"{clave}: '{raw}' no es un numero valido")

        if errores:
            messagebox.showerror(
                "Datos invalidos",
                "Corrige los siguientes campos:\n" + "\n".join(errores)
            )
            return

        resultado = self.predictor.predecir_desde_datos(
            datos, provincia, modelo=algoritmo,
            tipo_modelo=tipo_modelo, umbral=umbral,
        )

        self._mostrar_resultado_provincia(resultado, provincia)
        if "error" not in resultado:
            self._graficar_manual(datos, provincia)

    def _graficar_manual(self, datos: dict, provincia: str):
        """Grafico de barras con las temperaturas ingresadas manualmente."""
        self._limpiar_ax()
        etiquetas = ["T2M_MIN", "T2MDEW", "T2M", "T2M_MAX"]
        valores   = [float(datos[k]) for k in etiquetas]
        colores   = [
            "#E74C3C" if v <= 0 else "#3498DB" if v < 5 else "#F39C12" if v < 10 else "#2ECC71"
            for v in valores
        ]
        bars = self.ax.bar(etiquetas, valores, color=colores, width=0.5, edgecolor="#555555")
        self.ax.axhline(y=0, color="#E74C3C", linestyle="--", linewidth=1, alpha=0.7)
        for bar, val in zip(bars, valores):
            self.ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.3 if val >= 0 else bar.get_height() - 0.8,
                f"{val:.1f} C",
                ha="center", va="bottom", fontsize=9, color=COLOR_TEXTO,
            )
        self.ax.set_title(f"Temperaturas ingresadas manualmente - {provincia}")
        self.ax.set_ylabel("Temperatura (C)")
        self.ax.tick_params(axis="x", colors=COLOR_TEXTO, labelsize=9)
        self.canvas.draw()

    # ── NASA POWER (historico) ─────────────────────────────────────────────

    def _predecir_nasa(self, fecha):
        provincia   = self.provincia_var.get()
        umbral      = round(self.umbral_var.get(), 2)
        algoritmo   = ALGORITMO_MAP.get(self.algoritmo_var.get(), "xgb")
        tipo_modelo = TIPO_MODELO_MAP.get(self.tipo_modelo_var.get(), "a")

        if provincia == "TODA LA REGION PUNO":
            resultado = self.predictor.predecir_region(
                fecha, umbral=umbral, modelo=algoritmo, tipo_modelo=tipo_modelo
            )
            self._mostrar_resultado_region(resultado)
        else:
            resultado = self.predictor.predecir_provincia(
                provincia, fecha, umbral=umbral, modelo=algoritmo,
                tipo_modelo=tipo_modelo
            )
            self._mostrar_resultado_provincia(resultado, provincia)
            if "error" not in resultado:
                self._graficar_historico_provincia(provincia)

    # ── Open-Meteo (tiempo real / pronostico) ─────────────────────────────

    def _predecir_openmeteo_async(self):
        provincia   = self.provincia_var.get()
        umbral      = round(self.umbral_var.get(), 2)
        algoritmo   = ALGORITMO_MAP.get(self.algoritmo_var.get(), "xgb")
        tipo_modelo = TIPO_MODELO_MAP.get(self.tipo_modelo_var.get(), "a")

        self._en_proceso = True
        self.btn_predecir.config(state="disabled", text="Descargando...")
        self.lbl_resultado.config(
            text="Consultando Open-Meteo... esto puede tardar 10-20 segundos.",
            fg=COLOR_LIVE,
        )
        for w in self.detalle_frame.winfo_children():
            w.destroy()

        def run():
            from predecir_hoy import predecir_helada_manana, predecir_region_manana

            if provincia == "TODA LA REGION PUNO":
                resultado = predecir_region_manana(
                    self.predictor, umbral=umbral, modelo=algoritmo,
                    tipo_modelo=tipo_modelo
                )
                self.root.after(
                    0, lambda r=resultado: self._fin_prediccion_region_live(r)
                )
            else:
                resultado = predecir_helada_manana(
                    self.predictor, provincia, umbral=umbral, modelo=algoritmo,
                    tipo_modelo=tipo_modelo
                )
                self.root.after(
                    0,
                    lambda r=resultado, p=provincia: self._fin_prediccion_provincia_live(r, p),
                )

        threading.Thread(target=run, daemon=True).start()

    def _fin_prediccion_provincia_live(self, resultado, provincia):
        self._en_proceso = False
        self.btn_predecir.config(state="normal", text="PREDECIR")
        self._mostrar_resultado_provincia(resultado, provincia)
        if "serie_live" in resultado:
            self._graficar_live_provincia(resultado["serie_live"], provincia)

    def _fin_prediccion_region_live(self, resultado):
        self._en_proceso = False
        self.btn_predecir.config(state="normal", text="PREDECIR")
        self._mostrar_resultado_region(resultado)

    # =========================================================================
    # Visualizacion de resultados
    # =========================================================================

    def _mostrar_resultado_provincia(self, r, provincia):
        for w in self.detalle_frame.winfo_children():
            w.destroy()

        if "error" in r:
            self.lbl_resultado.config(text=f"Error: {r['error']}", fg=COLOR_HELADA)
            return

        proba = r["probabilidad_pct"]
        if proba >= 70:
            color, nivel = COLOR_HELADA, "ALTO"
        elif proba >= 40:
            color, nivel = "#F39C12", "MODERADO"
        elif proba >= 15:
            color, nivel = "#F1C40F", "BAJO"
        else:
            color, nivel = COLOR_NO_HELADA, "MUY BAJO"

        fuente = r.get("fuente_datos", "NASA POWER")
        alg    = r.get("algoritmo", "xgb")
        tm     = r.get("tipo_modelo", "a").upper()
        texto  = (
            f"[{fuente} | Modelo {tm} | {alg}]  Prediccion para {provincia}: {r['fecha_predicha']}\n"
            f"Probabilidad de HELADA: {proba:.1f}%   |   "
            f"Nivel de riesgo: {nivel}   |   Umbral: {r.get('umbral_usado', 0.5):.2f}\n"
            f"T2M_MIN del dia consultado ({r['fecha_consulta']}): "
            f"{r['datos_del_dia']['T2M_MIN']:.1f} C"
        )
        self.lbl_resultado.config(text=texto, fg=color)

        det = r["datos_del_dia"]
        row = 0
        for k, v in det.items():
            tk.Label(
                self.detalle_frame,
                text=f"{k}: {v:.1f}" if isinstance(v, float) else f"{k}: {v}",
                font=("Arial", 8), bg=COLOR_FONDO, fg="#AAAAAA",
            ).grid(row=row // 3, column=row % 3, padx=8, pady=1, sticky="w")
            row += 1

    def _mostrar_resultado_region(self, r):
        for w in self.detalle_frame.winfo_children():
            w.destroy()

        if "error" in r:
            self.lbl_resultado.config(text=f"Error: {r['error']}", fg=COLOR_HELADA)
            return

        nivel = r["nivel_riesgo"]
        color = {
            "ALTO":     COLOR_HELADA,
            "MODERADO": "#F39C12",
            "BAJO":     "#F1C40F",
        }.get(nivel, COLOR_NO_HELADA)

        fuente = r.get("fuente_datos", "NASA POWER")
        alg    = r.get("algoritmo", "xgb")
        tm     = r.get("tipo_modelo", "b").upper()
        texto  = (
            f"[{fuente} | Modelo {tm} | {alg}]  Prediccion regional para: {r['fecha_predicha']}\n"
            f"Celdas con helada: {r['celdas_con_helada']}/{r['celdas_totales']}"
            f" ({r['porcentaje_helada']}%)   |   Nivel de riesgo: {nivel}"
            f"   |   Umbral: {r.get('umbral_usado', 0.5):.2f}\n"
            f"Probabilidad promedio: {r['probabilidad_promedio']}%"
            f"   |   Maxima: {r['probabilidad_maxima']}%"
        )
        self.lbl_resultado.config(text=texto, fg=color)

        tk.Label(
            self.detalle_frame,
            text=f"Fecha consulta: {r['fecha_consulta']}  |  "
                 f"Prediccion para: {r['fecha_predicha']}",
            font=("Arial", 8), bg=COLOR_FONDO, fg="#AAAAAA",
        ).pack()

        self._graficar_region(r)


# =============================================================================
# Punto de entrada
# =============================================================================

def main():
    root = tk.Tk()
    # Actualizar indicador de fuente al escribir en el campo fecha
    app = PredictorApp(root)
    app.fecha_var.trace_add("write", app._on_fecha_change)
    app._on_fecha_change()   # inicializar indicador
    root.mainloop()


if __name__ == "__main__":
    main()
