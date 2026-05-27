"""
PASO 5 (v2): Entrenamiento de modelos de prediccion de heladas
================================================================
Uso: python src/train_models.py

Entrena 4 algoritmos por familia:
  - Familia A (altura): features espaciales (lat, lon, elev) + 34 base  -> 37 features
  - Familia B (regional): solo 34 base features (sin lat/lon/elev)

Algoritmos:
  XGBoost, Random Forest, LightGBM, ExtraTrees

Ensemble: promedio de probabilidades de los 4 modelos del mismo par.
Umbral optimo: determinado por max F1 en curva precision-recall (por modelo + ensemble).

Manejo de desbalance:
  XGBoost/LightGBM  -> scale_pos_weight = ratio neg/pos
  RF / ExtraTrees   -> class_weight = "balanced"

Metricas: Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC
"""

import os
import json
import time
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    confusion_matrix,
)
from xgboost import XGBClassifier
import lightgbm as lgb

BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR  = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# Rutas de los 8 modelos
PATHS = {
    "modelo_a_xgb":  os.path.join(MODEL_DIR, "modelo_altura.pkl"),
    "modelo_a_rf":   os.path.join(MODEL_DIR, "modelo_altura_rf.pkl"),
    "modelo_a_lgbm": os.path.join(MODEL_DIR, "modelo_altura_lgbm.pkl"),
    "modelo_a_et":   os.path.join(MODEL_DIR, "modelo_altura_et.pkl"),
    "modelo_b_xgb":  os.path.join(MODEL_DIR, "modelo_regional.pkl"),
    "modelo_b_rf":   os.path.join(MODEL_DIR, "modelo_regional_rf.pkl"),
    "modelo_b_lgbm": os.path.join(MODEL_DIR, "modelo_regional_lgbm.pkl"),
    "modelo_b_et":   os.path.join(MODEL_DIR, "modelo_regional_et.pkl"),
}
THRESHOLDS_PATH = os.path.join(MODEL_DIR, "thresholds.json")


def cargar_datos():
    """Carga los datasets de train y test para ambos modelos."""
    train_A = pd.read_csv(os.path.join(DATA_DIR, "dataset_modelo_A_train.csv"))
    test_A  = pd.read_csv(os.path.join(DATA_DIR, "dataset_modelo_A_test.csv"))
    train_B = pd.read_csv(os.path.join(DATA_DIR, "dataset_train_train.csv"))
    test_B  = pd.read_csv(os.path.join(DATA_DIR, "dataset_train_test.csv"))

    target = "helada_manana"
    for name, df_tr, df_te in [("Modelo A", train_A, test_A), ("Modelo B", train_B, test_B)]:
        print(f"\n{name}:")
        print(f"  Train: {len(df_tr):,} | Test: {len(df_te):,}")
        print(f"  Heladas train: {df_tr[target].sum():,} ({100*df_tr[target].mean():.1f}%)")
        print(f"  Heladas test:  {df_te[target].sum():,} ({100*df_te[target].mean():.1f}%)")

    return train_A, test_A, train_B, test_B


def umbral_optimo_f1(y_true, y_proba):
    """Umbral que maximiza F1 sobre la curva precision-recall."""
    prec, rec, thresholds = precision_recall_curve(y_true, y_proba)
    with np.errstate(invalid="ignore", divide="ignore"):
        f1_scores = np.where(
            (prec + rec) > 0,
            2 * prec * rec / (prec + rec),
            0.0,
        )
    best_idx = np.argmax(f1_scores[:-1])
    return float(thresholds[best_idx]), float(f1_scores[best_idx])


def entrenar_evaluar(modelo, nombre, X_train, y_train, X_test, y_test):
    """Entrena un modelo, calcula umbral optimo y muestra metricas."""
    t0 = time.time()
    modelo.fit(X_train, y_train)
    t_entreno = time.time() - t0

    y_proba    = modelo.predict_proba(X_test)[:, 1]
    umbral, _  = umbral_optimo_f1(y_test, y_proba)
    y_pred_opt = (y_proba >= umbral).astype(int)
    y_pred_05  = (y_proba >= 0.5).astype(int)

    acc   = accuracy_score(y_test, y_pred_opt)
    prec  = precision_score(y_test, y_pred_opt, zero_division=0)
    rec   = recall_score(y_test, y_pred_opt, zero_division=0)
    f1    = f1_score(y_test, y_pred_opt, zero_division=0)
    roc   = roc_auc_score(y_test, y_proba)
    prauc = average_precision_score(y_test, y_proba)
    cm    = confusion_matrix(y_test, y_pred_opt)

    print(f"\n{'-'*60}")
    print(f"  {nombre}")
    print(f"{'-'*60}")
    print(f"  Entrenamiento:  {t_entreno:.1f}s")
    print(f"  Umbral optimo:  {umbral:.4f}  (max F1 en curva PR)")
    print(f"  Accuracy:       {acc:.4f}")
    print(f"  Precision:      {prec:.4f}")
    print(f"  Recall:         {rec:.4f}")
    print(f"  F1-score:       {f1:.4f}")
    print(f"  ROC-AUC:        {roc:.4f}")
    print(f"  PR-AUC:         {prauc:.4f}")
    print(f"  Matriz confusion (umbral={umbral:.2f}):")
    print(f"    TN={cm[0][0]:6,}  FP={cm[0][1]:6,}")
    print(f"    FN={cm[1][0]:6,}  TP={cm[1][1]:6,}")

    # Referencia umbral 0.5
    f105 = f1_score(y_test, y_pred_05, zero_division=0)
    print(f"  F1 con umbral 0.5 (referencia): {f105:.4f}")

    if hasattr(modelo, "feature_importances_"):
        imp = pd.DataFrame({
            "feature": X_train.columns,
            "importance": modelo.feature_importances_,
        }).sort_values("importance", ascending=False)
        print(f"  Top 5 features:")
        for _, row in imp.head(5).iterrows():
            print(f"    {row['feature']:30s} {row['importance']:.4f}")

    return modelo, y_proba, {
        "accuracy": acc, "precision": prec, "recall": rec,
        "f1": f1, "roc_auc": roc, "pr_auc": prauc, "umbral": umbral,
    }


def evaluar_ensemble(probas_lista, nombre, y_test):
    """Evalua el ensemble promediando probabilidades de varios modelos."""
    y_proba_ens = np.mean(probas_lista, axis=0)
    umbral, _   = umbral_optimo_f1(y_test, y_proba_ens)
    y_pred      = (y_proba_ens >= umbral).astype(int)

    acc   = accuracy_score(y_test, y_pred)
    prec  = precision_score(y_test, y_pred, zero_division=0)
    rec   = recall_score(y_test, y_pred, zero_division=0)
    f1    = f1_score(y_test, y_pred, zero_division=0)
    roc   = roc_auc_score(y_test, y_proba_ens)
    prauc = average_precision_score(y_test, y_proba_ens)
    cm    = confusion_matrix(y_test, y_pred)

    print(f"\n{'-'*60}")
    print(f"  {nombre}  [ENSEMBLE - promedio de 4 modelos]")
    print(f"{'-'*60}")
    print(f"  Umbral optimo:  {umbral:.4f}")
    print(f"  Accuracy:       {acc:.4f}")
    print(f"  Precision:      {prec:.4f}")
    print(f"  Recall:         {rec:.4f}")
    print(f"  F1-score:       {f1:.4f}")
    print(f"  ROC-AUC:        {roc:.4f}")
    print(f"  PR-AUC:         {prauc:.4f}")
    print(f"  Matriz confusion (umbral={umbral:.2f}):")
    print(f"    TN={cm[0][0]:6,}  FP={cm[0][1]:6,}")
    print(f"    FN={cm[1][0]:6,}  TP={cm[1][1]:6,}")

    return {
        "accuracy": acc, "precision": prec, "recall": rec,
        "f1": f1, "roc_auc": roc, "pr_auc": prauc, "umbral": umbral,
    }


def entrenar_modelos():
    """Pipeline principal de entrenamiento de los 8 modelos + 2 ensembles."""
    print("=" * 60)
    print("PASO 5 (v2): Entrenamiento de modelos de heladas")
    print("4 algoritmos x 2 familias = 8 modelos + 2 ensembles")
    print("=" * 60)

    train_A, test_A, train_B, test_B = cargar_datos()

    target    = "helada_manana"
    X_train_A = train_A.drop(columns=[target])
    y_train_A = train_A[target]
    X_test_A  = test_A.drop(columns=[target])
    y_test_A  = test_A[target]

    X_train_B = train_B.drop(columns=[target])
    y_train_B = train_B[target]
    X_test_B  = test_B.drop(columns=[target])
    y_test_B  = test_B[target]

    ratio_A = (y_train_A == 0).sum() / (y_train_A == 1).sum()
    ratio_B = (y_train_B == 0).sum() / (y_train_B == 1).sum()
    print(f"\nRatio neg/pos: A={ratio_A:.2f}, B={ratio_B:.2f}")

    thresholds   = {}
    all_metrics  = {}
    probas_A     = []   # para ensemble A
    probas_B     = []   # para ensemble B

    # ==========================================================================
    # FAMILIA A  (37 features con lat, lon, elev)
    # ==========================================================================
    print("\n" + "=" * 60)
    print("  FAMILIA A — features espaciales (37 features)")
    print("=" * 60)

    # ── XGBoost A ────────────────────────────────────────────────────────────
    xgb_a = XGBClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        scale_pos_weight=ratio_A, eval_metric="aucpr",
        random_state=42, n_jobs=-1, verbosity=0,
    )
    m, proba_a_xgb, met = entrenar_evaluar(
        xgb_a, "Modelo A - XGBoost", X_train_A, y_train_A, X_test_A, y_test_A)
    joblib.dump(m, PATHS["modelo_a_xgb"])
    thresholds["modelo_a_xgb"] = met["umbral"]
    all_metrics["Modelo A XGBoost"] = met
    probas_A.append(proba_a_xgb)

    # ── Random Forest A ───────────────────────────────────────────────────────
    rf_a = RandomForestClassifier(
        n_estimators=300, max_depth=15, class_weight="balanced",
        random_state=42, n_jobs=-1,
    )
    m, proba_a_rf, met = entrenar_evaluar(
        rf_a, "Modelo A - Random Forest", X_train_A, y_train_A, X_test_A, y_test_A)
    joblib.dump(m, PATHS["modelo_a_rf"])
    thresholds["modelo_a_rf"] = met["umbral"]
    all_metrics["Modelo A RF"] = met
    probas_A.append(proba_a_rf)

    # ── LightGBM A ────────────────────────────────────────────────────────────
    lgbm_a = lgb.LGBMClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=20,
        scale_pos_weight=ratio_A,
        random_state=42, n_jobs=-1, verbose=-1,
    )
    m, proba_a_lgbm, met = entrenar_evaluar(
        lgbm_a, "Modelo A - LightGBM", X_train_A, y_train_A, X_test_A, y_test_A)
    joblib.dump(m, PATHS["modelo_a_lgbm"])
    thresholds["modelo_a_lgbm"] = met["umbral"]
    all_metrics["Modelo A LightGBM"] = met
    probas_A.append(proba_a_lgbm)

    # ── ExtraTrees A ──────────────────────────────────────────────────────────
    et_a = ExtraTreesClassifier(
        n_estimators=300, max_depth=15, class_weight="balanced",
        random_state=42, n_jobs=-1,
    )
    m, proba_a_et, met = entrenar_evaluar(
        et_a, "Modelo A - ExtraTrees", X_train_A, y_train_A, X_test_A, y_test_A)
    joblib.dump(m, PATHS["modelo_a_et"])
    thresholds["modelo_a_et"] = met["umbral"]
    all_metrics["Modelo A ExtraTrees"] = met
    probas_A.append(proba_a_et)

    # ── Ensemble A ────────────────────────────────────────────────────────────
    met_ens_a = evaluar_ensemble(probas_A, "Modelo A", y_test_A)
    thresholds["ensemble_a"] = met_ens_a["umbral"]
    all_metrics["Modelo A Ensemble"] = met_ens_a

    # ==========================================================================
    # FAMILIA B  (34 features sin lat/lon/elev)
    # ==========================================================================
    print("\n" + "=" * 60)
    print("  FAMILIA B — features base (34 features)")
    print("=" * 60)

    # ── XGBoost B ────────────────────────────────────────────────────────────
    xgb_b = XGBClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        scale_pos_weight=ratio_B, eval_metric="aucpr",
        random_state=42, n_jobs=-1, verbosity=0,
    )
    m, proba_b_xgb, met = entrenar_evaluar(
        xgb_b, "Modelo B - XGBoost", X_train_B, y_train_B, X_test_B, y_test_B)
    joblib.dump(m, PATHS["modelo_b_xgb"])
    thresholds["modelo_b_xgb"] = met["umbral"]
    all_metrics["Modelo B XGBoost"] = met
    probas_B.append(proba_b_xgb)

    # ── Random Forest B ───────────────────────────────────────────────────────
    rf_b = RandomForestClassifier(
        n_estimators=300, max_depth=15, class_weight="balanced",
        random_state=42, n_jobs=-1,
    )
    m, proba_b_rf, met = entrenar_evaluar(
        rf_b, "Modelo B - Random Forest", X_train_B, y_train_B, X_test_B, y_test_B)
    joblib.dump(m, PATHS["modelo_b_rf"])
    thresholds["modelo_b_rf"] = met["umbral"]
    all_metrics["Modelo B RF"] = met
    probas_B.append(proba_b_rf)

    # ── LightGBM B ────────────────────────────────────────────────────────────
    lgbm_b = lgb.LGBMClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=20,
        scale_pos_weight=ratio_B,
        random_state=42, n_jobs=-1, verbose=-1,
    )
    m, proba_b_lgbm, met = entrenar_evaluar(
        lgbm_b, "Modelo B - LightGBM", X_train_B, y_train_B, X_test_B, y_test_B)
    joblib.dump(m, PATHS["modelo_b_lgbm"])
    thresholds["modelo_b_lgbm"] = met["umbral"]
    all_metrics["Modelo B LightGBM"] = met
    probas_B.append(proba_b_lgbm)

    # ── ExtraTrees B ──────────────────────────────────────────────────────────
    et_b = ExtraTreesClassifier(
        n_estimators=300, max_depth=15, class_weight="balanced",
        random_state=42, n_jobs=-1,
    )
    m, proba_b_et, met = entrenar_evaluar(
        et_b, "Modelo B - ExtraTrees", X_train_B, y_train_B, X_test_B, y_test_B)
    joblib.dump(m, PATHS["modelo_b_et"])
    thresholds["modelo_b_et"] = met["umbral"]
    all_metrics["Modelo B ExtraTrees"] = met
    probas_B.append(proba_b_et)

    # ── Ensemble B ────────────────────────────────────────────────────────────
    met_ens_b = evaluar_ensemble(probas_B, "Modelo B", y_test_B)
    thresholds["ensemble_b"] = met_ens_b["umbral"]
    all_metrics["Modelo B Ensemble"] = met_ens_b

    # ==========================================================================
    # Guardar umbrales
    # ==========================================================================
    with open(THRESHOLDS_PATH, "w") as f:
        json.dump(thresholds, f, indent=2)
    print(f"\nUmbrales guardados en: {THRESHOLDS_PATH}")

    # ==========================================================================
    # Resumen final
    # ==========================================================================
    print("\n" + "=" * 70)
    print("  RESUMEN COMPLETO (umbral optimo por modelo)")
    print("=" * 70)
    header = f"  {'Modelo':<28s} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6} {'ROC':>6} {'PR-AUC':>7} {'Umbral':>7}"
    print(header)
    print("  " + "-" * 66)
    for nombre, m in all_metrics.items():
        tag = " *" if "Ensemble" in nombre else ""
        print(f"  {nombre:<28s} {m['accuracy']:6.4f} {m['precision']:6.4f} "
              f"{m['recall']:6.4f} {m['f1']:6.4f} {m['roc_auc']:6.4f} "
              f"{m['pr_auc']:7.4f} {m['umbral']:7.4f}{tag}")
    print("  (* = ensemble de los 4 modelos)")

    print("\n" + "=" * 60)
    print("PASO 5 COMPLETADO  — modelos guardados:")
    for key, path in PATHS.items():
        if os.path.exists(path):
            mb = os.path.getsize(path) / 1024 / 1024
            print(f"  {os.path.basename(path):40s} {mb:.1f} MB")
    print("=" * 60)


if __name__ == "__main__":
    entrenar_modelos()
