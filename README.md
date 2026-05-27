# Predictor de Heladas - Region Puno

Sistema de prediccion de heladas a 24 horas para la Region Puno, Peru.
Usa datos NASA POWER (historico hasta 2026-04-30) y Open-Meteo (tiempo real / pronostico +11 dias).

## Algoritmos incluidos

| Modelo | Familia A (37 features) | Familia B (34 features) |
|--------|------------------------|------------------------|
| XGBoost | incluido | incluido |
| LightGBM | incluido | incluido |
| Random Forest | regenerar | regenerar |
| ExtraTrees | regenerar | regenerar |
| Ensemble (promedio) | todos 4 | todos 4 |

Los modelos RF y ET superan 100 MB y no estan en el repositorio.
Para regenerarlos ejecuta el Paso 4 a continuacion.

## Instalacion

```bash
pip install -r requirements.txt
```

Requiere Python 3.10+. Tkinter viene incluido con la instalacion estandar de Python.

## Uso rapido (solo XGBoost / LightGBM)

Si solo quieres usar los modelos XGBoost y LightGBM (ya incluidos):

```bash
# 1. Descargar datos NASA POWER (77 celdas, ~2026-04-30)
python src/download_data.py

# 2. Limpiar y ordenar datos
python src/clean_sort.py

# 3. Preparar dataset con features
python src/prepare_dataset.py

# 4. Lanzar la aplicacion
python app.py
```

## Regenerar todos los modelos (incluye RF y ExtraTrees)

```bash
python src/train_models.py
```

Requiere los datasets generados en el paso 3. Puede tardar varios minutos.

## Estructura del proyecto

```
predictor_heladas_puno/
├── app.py                  # Interfaz grafica Tkinter
├── provincias_puno.csv     # Coordenadas de las 13 provincias
├── requirements.txt
├── src/
│   ├── download_data.py    # Paso 1: descarga NASA POWER
│   ├── clean_sort.py       # Paso 2: limpieza de datos
│   ├── prepare_dataset.py  # Paso 3: ingenieria de features
│   ├── train_models.py     # Paso 4: entrenamiento de los 8 modelos
│   ├── predict.py          # Inferencia (NASA / manual)
│   ├── predecir_hoy.py     # Inferencia en tiempo real (Open-Meteo)
│   ├── clima_actual.py     # Cliente Open-Meteo con cache en disco
│   └── utils.py
├── models/
│   ├── modelo_altura.pkl       # XGBoost Modelo A
│   ├── modelo_altura_lgbm.pkl  # LightGBM Modelo A
│   ├── modelo_regional.pkl     # XGBoost Modelo B
│   ├── modelo_regional_lgbm.pkl# LightGBM Modelo B
│   └── thresholds.json         # Umbrales optimos (10 entradas)
├── data/                   # Generado localmente (no en repo)
└── docs/
    └── reporte_tecnico.tex # Reporte en LaTeX
```

## Fuentes de datos

- **NASA POWER**: datos diarios 2000-01-01 a 2026-04-30, grilla 11x7 celdas sobre Puno
- **Open-Meteo**: datos en tiempo real y pronostico hasta +11 dias
