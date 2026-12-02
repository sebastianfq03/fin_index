"""
================================================================================
MÓDULO: src/lookalike_propensity_model.py
ETAPA 4: MODELO LOOK-ALIKE STRICTLY OUT-OF-FOLD (STRATIFIED GROUP K-FOLD)
================================================================================
Correcciones metodológicas implementadas:
1. Validación Cruzada Espacial por Conglomerados: `StratifiedGroupKFold(n_splits=5)`
   agrupando estrictamente por `CONGLOME` para eliminar fuga intra-conglomerado.
2. Imputación MICE Inside-Fold: ajusta `SurveyImputer(config)` únicamente en los
   conglomerados de entrenamiento de cada fold antes de transformar validación/test.
3. Hiperparámetros desde config.yaml y Calibración Isotónica Hold-Out Interna vía
   `FrozenEstimator` (nunca calibra ni evalúa sobre el fold de prueba).
4. Benchmark explícito contra baselines (`DummyClassifier`, `Regresión Logística
   Ponderada`) y scoring Out-of-Fold real de los individuos no bancarizados.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.stats import ks_2samp
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.imputation_engine import SurveyImputer

logger = logging.getLogger(__name__)

LOOKALIKE_BASE_FEATURES = [
    "edad", "educacion_anios", "log_ingreso",
    "tiene_ruc", "tiene_colateral_propiedad", "tiene_plan_datos",
    "ventas_digitales", "nbi_score", "es_urbano", "acceso_digital",
    "es_mujer", "es_jefe_hogar", "informalidad", "empleo_vulnerable",
    "ahorro_juntas", "ahorro_casa", "dominio_macro"
]


def prepare_lookalike_matrices(
    df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None
) -> Tuple[pd.DataFrame, List[str]]:
    """Prepara matriz X codificando dummies one-hot para dominio_macro."""
    cols_to_use = [c for c in LOOKALIKE_BASE_FEATURES if c in df.columns]
    X_raw = df[cols_to_use].copy()

    if "dominio_macro" in X_raw.columns:
        X_encoded = pd.get_dummies(X_raw, columns=["dominio_macro"], drop_first=False, dtype=float)
    else:
        X_encoded = X_raw.astype(float)

    final_cols = X_encoded.columns.tolist()
    if feature_cols is not None:
        for c in feature_cols:
            if c not in X_encoded.columns:
                X_encoded[c] = 0.0
        X_encoded = X_encoded[feature_cols].astype(float)
        final_cols = feature_cols

    return X_encoded, final_cols


def _weighted_ece(y_true: np.ndarray, y_prob: np.ndarray, weights: np.ndarray, n_bins: int = 10) -> float:
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(y_prob, quantiles)
    edges[0] -= 1e-6
    edges[-1] += 1e-6
    total_w = float(np.sum(weights)) + 1e-12
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob > edges[i]) & (y_prob <= edges[i + 1])
        if np.any(mask):
            w_bin = weights[mask]
            acc = float(np.average(y_true[mask], weights=w_bin))
            conf = float(np.average(y_prob[mask], weights=w_bin))
            ece += (float(np.sum(w_bin)) / total_w) * abs(acc - conf)
    return float(ece)


def _compute_decile_lift_table(
    y_true: np.ndarray, y_prob: np.ndarray, weights: np.ndarray
) -> Tuple[pd.DataFrame, float]:
    tmp = pd.DataFrame({"y": y_true, "p": y_prob, "w": weights}).sort_values("p", ascending=False).reset_index(drop=True)
    tmp["cum_w"] = tmp["w"].cumsum()
    total_w = float(tmp["w"].sum()) + 1e-12
    tmp["decil"] = np.clip(np.ceil((tmp["cum_w"] / total_w) * 10.0).astype(int), 1, 10)
    # Re-index so Decil 10 = Highest Propensity Risk/Potential, Decil 1 = Lowest
    tmp["decil_score"] = 11 - tmp["decil"]

    base_rate = float(np.average(y_true, weights=weights)) + 1e-12
    total_pos_w = float(np.sum(weights * y_true)) + 1e-12

    rows = []
    cum_pos = 0.0
    cum_pop = 0.0
    for d in sorted(tmp["decil_score"].unique(), reverse=True):
        sub = tmp[tmp["decil_score"] == d]
        w_d = float(sub["w"].sum())
        pos_d = float((sub["w"] * sub["y"]).sum())
        cum_pos += pos_d
        cum_pop += w_d
        rate_d = pos_d / (w_d + 1e-12)
        rows.append({
            "Decil": int(d),
            "Poblacion_Expandida": int(round(w_d)),
            "Tasa_Bancarizacion_pct": round(rate_d * 100.0, 2),
            "Lift_Decil": round(rate_d / base_rate, 3),
            "Captura_Acum_pct": round((cum_pos / total_pos_w) * 100.0, 2),
            "Pob_Acum_pct": round((cum_pop / total_w) * 100.0, 2),
        })
    dec_df = pd.DataFrame(rows)
    top_lift = float(dec_df.loc[dec_df["Decil"] == 10, "Lift_Decil"].iloc[0])
    return dec_df, top_lift


def _evaluate_model_oof(
    name: str, y_true: np.ndarray, y_prob: np.ndarray, weights: np.ndarray
) -> Dict[str, Any]:
    roc = float(roc_auc_score(y_true, y_prob, sample_weight=weights))
    pr = float(average_precision_score(y_true, y_prob, sample_weight=weights))
    brier = float(brier_score_loss(y_true, y_prob, sample_weight=weights))
    ece = _weighted_ece(y_true, y_prob, weights, n_bins=10)
    ks = float(ks_2samp(y_prob[y_true == 1], y_prob[y_true == 0]).statistic) if len(np.unique(y_prob)) > 1 else 0.0
    _, top_lift = _compute_decile_lift_table(y_true, y_prob, weights)
    return {
        "Modelo": name,
        "ROC_AUC_OOF": round(roc, 4),
        "PR_AUC_OOF": round(pr, 4),
        "KS_pct": round(ks * 100.0, 2),
        "Brier_OOF": round(brier, 4),
        "ECE_OOF": round(ece, 5),
        "Lift_Decil_10": round(top_lift, 2),
    }


def train_and_calibrate_lookalike_model(
    df_total_raw: pd.DataFrame,
    config: Dict[str, Any]
) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any], pd.Series]:
    """
    Ejecuta validación StratifiedGroupKFold(n_splits=5) por CONGLOME con imputación MICE
    y calibración isotónica estrictamente dentro de cada fold, devolviendo:
    - bundle: dict con imputer final, CatBoost final, CalibratedClassifierCV final, LogisticRegression, features
    - comparison_df: benchmark vs Dummy y LogisticRegression en predicciones Out-of-Fold
    - calibration_df: curva de confiabilidad crudo vs calibrado OOF
    - decile_lift_df: tabla de deciles y captura acumulada OOF
    - summary_metrics: dict con métricas clave para PDF/HTML
    - oof_calibrated_series: propensiones estrictamente OOF indexadas igual que df_total_raw
    """
    logger.info("=== MODELO LOOK-ALIKE: STRATIFIED GROUP K-FOLD (CONGLOME) + BASELINES + FROZEN CALIBRATION ===")
    seed = int(config["project"]["seed"])
    weight_col = config["data_specs"]["weight_col"]
    target_col = config["lookalike_model"]["target_col"]
    cb_cfg = config["lookalike_model"]

    n_estimators = int(cb_cfg.get("n_estimators", 350))
    learning_rate = float(cb_cfg.get("learning_rate", 0.05))
    max_depth = int(cb_cfg.get("max_depth", 6))
    early_stopping = int(cb_cfg.get("early_stopping_rounds", 30))

    df_work = df_total_raw.reset_index(drop=True).copy()
    y = df_work[target_col].values.astype(int)
    w = df_work[weight_col].values.astype(float)
    groups = df_work["CONGLOME"].values

    sgkf = StratifiedGroupKFold(n_splits=5)
    oof_dummy = np.zeros(len(df_work), dtype=float)
    oof_logit = np.zeros(len(df_work), dtype=float)
    oof_cb_raw = np.zeros(len(df_work), dtype=float)
    oof_cb_cal = np.zeros(len(df_work), dtype=float)

    # Descubrir universo de columnas codificadas tras una pasada limpia
    probe_df = SurveyImputer(config).fit_transform(df_work.head(500))
    _, canonical_Probe_cols = prepare_lookalike_matrices(probe_df)
    dom_dummies = [f"dominio_macro_{v}" for v in sorted(df_work["dominio_macro"].dropna().unique())] if "dominio_macro" in df_work.columns else []
    base_non_dom = [c for c in LOOKALIKE_BASE_FEATURES if c != "dominio_macro" and c in probe_df.columns]
    canonical_features = base_non_dom + dom_dummies

    for fold_idx, (tr_idx, te_idx) in enumerate(sgkf.split(df_work, y, groups=groups), start=1):
        tr_conglomes = set(groups[tr_idx])
        te_conglomes = set(groups[te_idx])
        assert tr_conglomes.isdisjoint(te_conglomes), f"Leakage detectado en fold {fold_idx}: CONGLOME traslapado."

        df_tr_raw = df_work.iloc[tr_idx]
        df_te_raw = df_work.iloc[te_idx]

        # 1. Imputación MICE estrictamente Train -> Test
        fold_imputer = SurveyImputer(config).fit(df_tr_raw)
        df_tr_imp = fold_imputer.transform(df_tr_raw)
        df_te_imp = fold_imputer.transform(df_te_raw)

        X_tr_all, _ = prepare_lookalike_matrices(df_tr_imp, feature_cols=canonical_features)
        X_te_all, _ = prepare_lookalike_matrices(df_te_imp, feature_cols=canonical_features)
        y_tr_all = y[tr_idx]
        w_tr_all = w[tr_idx]

        # Inner hold-out split agrupado por CONGLOME para early stopping + calibración isotónica
        gss = GroupShuffleSplit(n_splits=1, test_size=0.18, random_state=seed + fold_idx)
        inner_tr_sub, inner_cal_sub = next(gss.split(X_tr_all, y_tr_all, groups=groups[tr_idx]))

        X_fit, y_fit, w_fit = X_tr_all.iloc[inner_tr_sub], y_tr_all[inner_tr_sub], w_tr_all[inner_tr_sub]
        X_cal, y_cal, w_cal = X_tr_all.iloc[inner_cal_sub], y_tr_all[inner_cal_sub], w_tr_all[inner_cal_sub]

        # Baseline 1: Dummy Prior
        dummy = DummyClassifier(strategy="prior").fit(X_tr_all, y_tr_all)
        oof_dummy[te_idx] = dummy.predict_proba(X_te_all)[:, 1]

        # Baseline 2: Regresión Logística Ponderada
        logit = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=seed)),
        ])
        logit.fit(X_tr_all, y_tr_all, clf__sample_weight=w_tr_all)
        oof_logit[te_idx] = logit.predict_proba(X_te_all)[:, 1]

        # CatBoost con hiperparámetros de config.yaml + calibración hold-out FrozenEstimator
        cb = CatBoostClassifier(
            iterations=n_estimators,
            learning_rate=learning_rate,
            depth=max_depth,
            l2_leaf_reg=3.0,
            random_seed=seed + fold_idx,
            verbose=0
        )
        cb.fit(X_fit, y_fit, sample_weight=w_fit, eval_set=(X_cal, y_cal), early_stopping_rounds=early_stopping)
        oof_cb_raw[te_idx] = cb.predict_proba(X_te_all)[:, 1]

        iso_cal = CalibratedClassifierCV(estimator=FrozenEstimator(cb), method="isotonic")
        iso_cal.fit(X_cal, y_cal, sample_weight=w_cal)
        oof_cb_cal[te_idx] = iso_cal.predict_proba(X_te_all)[:, 1]

        fold_auc = roc_auc_score(y[te_idx], oof_cb_cal[te_idx], sample_weight=w[te_idx])
        logger.info(f"  Fold {fold_idx}/5 (cero traslape CONGLOME) -> Test ROC-AUC = {fold_auc:.4f}")

    comp_rows = [
        _evaluate_model_oof("Dummy Baseline (Prior)", y, oof_dummy, w),
        _evaluate_model_oof("Regresión Logística Ponderada (Baseline)", y, oof_logit, w),
        _evaluate_model_oof("CatBoost Look-Alike (Crudo OOF)", y, oof_cb_raw, w),
        _evaluate_model_oof("CatBoost + Isotónica OOF (FrozenEstimator)", y, oof_cb_cal, w),
    ]
    comparison_df = pd.DataFrame(comp_rows)
    logger.info("Benchmark Out-of-Fold vs Baselines:\n" + comparison_df.to_string(index=False))

    # Curvas de confiabilidad Crudo vs Calibrado + Lift OOF
    raw_true, raw_pred = calibration_curve(y, oof_cb_raw, n_bins=10, strategy="quantile")
    cal_true, cal_pred = calibration_curve(y, oof_cb_cal, n_bins=10, strategy="quantile")
    calibration_df = pd.DataFrame({
        "Cuantil_Bin": np.arange(1, len(cal_true) + 1),
        "Crudo_Prob_Pred": np.round(raw_pred, 4),
        "Crudo_Freq_Real": np.round(raw_true, 4),
        "Calibrado_Prob_Pred": np.round(cal_pred, 4),
        "Calibrado_Freq_Real": np.round(cal_true, 4),
    })

    decile_lift_df, top_lift = _compute_decile_lift_table(y, oof_cb_cal, w)

    # Ajustar artefacto final de producción sobre Train/Calib agrupado (para SHAP y persistencia)
    final_gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    f_tr, f_cal = next(final_gss.split(df_work, y, groups=groups))
    final_imputer = SurveyImputer(config).fit(df_work.iloc[f_tr])
    df_ftr_imp = final_imputer.transform(df_work.iloc[f_tr])
    df_fcal_imp = final_imputer.transform(df_work.iloc[f_cal])

    X_ftr, _ = prepare_lookalike_matrices(df_ftr_imp, feature_cols=canonical_features)
    X_fcal, _ = prepare_lookalike_matrices(df_fcal_imp, feature_cols=canonical_features)

    final_cb = CatBoostClassifier(
        iterations=n_estimators,
        learning_rate=learning_rate,
        depth=max_depth,
        l2_leaf_reg=3.0,
        random_seed=seed,
        verbose=0
    )
    final_cb.fit(X_ftr, y[f_tr], sample_weight=w[f_tr], eval_set=(X_fcal, y[f_cal]), early_stopping_rounds=early_stopping)

    final_cal = CalibratedClassifierCV(estimator=FrozenEstimator(final_cb), method="isotonic")
    final_cal.fit(X_fcal, y[f_cal], sample_weight=w[f_cal])

    final_logit = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=seed)),
    ])
    final_logit.fit(X_ftr, y[f_tr], clf__sample_weight=w[f_tr])

    scaler_obj = final_logit.named_steps["scaler"]
    clf_obj = final_logit.named_steps["clf"]
    logit_params = {
        "features": canonical_features,
        "means": [round(float(m), 6) for m in scaler_obj.mean_],
        "scales": [round(float(s), 6) for s in scaler_obj.scale_],
        "coefs": [round(float(c), 6) for c in clf_obj.coef_[0]],
        "intercept": round(float(clf_obj.intercept_[0]), 6),
    }

    champ_row = comp_rows[-1]
    summary_metrics = {
        "ROC_AUC": champ_row["ROC_AUC_OOF"],
        "PR_AUC": champ_row["PR_AUC_OOF"],
        "KS_Statistic": champ_row["KS_pct"],
        "Brier_Score": champ_row["Brier_OOF"],
        "ECE": champ_row["ECE_OOF"],
        "Top_Decile_Lift": champ_row["Lift_Decil_10"],
        "N_Total_OOF": int(len(df_work)),
        "N_Folds": 5,
    }

    bundle = {
        "imputer": final_imputer,
        "calibrated_model": final_cal,
        "base_cb": final_cb,
        "logit_baseline": final_logit,
        "logit_params": logit_params,
        "features": canonical_features,
    }
    oof_series = pd.Series(oof_cb_cal, index=df_total_raw.index, name="oof_propensity")
    return bundle, comparison_df, calibration_df, decile_lift_df, summary_metrics, oof_series


def score_unbanked_population(
    df_total_raw: pd.DataFrame,
    df_unbanked_ivf: pd.DataFrame,
    oof_propensity: pd.Series,
    id_cols: List[str] = ["CONGLOME", "VIVIENDA", "HOGAR", "CODPERSO"]
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Asigna a cada individuo no bancarizado su probabilidad calibrada ESTRICTAMENTE Out-of-Fold
    (ningún conglomerado se autoevalúa).
    """
    logger.info("Asignando Scores de Propensión Look-Alike estrictamente Out-of-Fold...")
    oof_lookup = df_total_raw[id_cols].copy()
    oof_lookup["_oof_p"] = np.clip(oof_propensity.values, 0.0, 1.0)
    oof_lookup = oof_lookup.drop_duplicates(subset=id_cols)

    df_out = df_unbanked_ivf.merge(oof_lookup, on=id_cols, how="left")
    prop = np.clip(df_out["_oof_p"].fillna(oof_propensity.mean()).values, 0.0, 1.0)
    df_out = df_out.drop(columns=["_oof_p"])

    df_out["propensity_score"] = np.round(prop, 4)
    df_out["propensity_pct"] = np.round(prop * 100.0, 2)
    logger.info(
        f"Scoring OOF finalizado. Propensión Media: {np.mean(prop)*100:.2f}% | "
        f"Quick-Wins >= 65%: {(prop >= 0.65).mean()*100:.2f}% de los no bancarizados."
    )
    return df_out, prop
