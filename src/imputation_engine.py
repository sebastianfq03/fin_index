"""
================================================================================
MÓDULO: src/imputation_engine.py
ETAPA 2: AUDITORÍA DE CENTINELAS E IMPUTACIÓN MULTIVARIADA STATEFUL (MICE)
================================================================================
Fundamentación Metodológica:
1. Limpieza de Centinelas Protegida: reemplaza códigos ENAHO [999999, 99999, 9999, 999]
   únicamente en covariables analíticas, protegiendo estrictamente llaves muestrales
   (CONGLOME, VIVIENDA, HOGAR, CODPERSO), factores de expansión (FAC500A) y targets.
2. Preservación del Cero Estructural (TFNR): Trabajadores Familiares No Remunerados
   (P507 == 5) conservan log_ingreso = 0.0 e ingreso_mensual = S/ 0.00 sin imputación.
3. Imputador Stateful (SurveyImputer.fit / .transform): ajusta modas ponderadas,
   medianas y especificación MICE (mice_iterations desde config.yaml) estrictamente
   sobre el fold de entrenamiento para evitar fuga de datos hacia Validación / Test.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.ensemble import ExtraTreesRegressor

logger = logging.getLogger(__name__)

PROTECTED_COLUMNS = {
    "CONGLOME", "VIVIENDA", "HOGAR", "CODPERSO", "UBIGEO", "DOMINIO", "ESTRATO",
    "FAC500A", "IS_BANCARIZADO", "no_bancarizado_flag", "bancarizado",
}


def clean_sentinels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convierte códigos centinela de no respuesta ENAHO en variables numéricas analíticas
    a np.nan, excluyendo llaves muestrales, pesos y variables objetivo.
    """
    df = df.copy()

    for inc_col in ["ingreso_dependiente", "ganancia_independiente"]:
        if inc_col in df.columns:
            df.loc[df[inc_col] >= 999990, inc_col] = np.nan
            df.loc[df[inc_col] < 0, inc_col] = np.nan

    sentinels = [999999, 99999, 9999, 999]
    for col in df.columns:
        if col in PROTECTED_COLUMNS:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            for s in sentinels:
                df.loc[df[col] == s, col] = np.nan

    return df


def weighted_mode(series: pd.Series, weights: pd.Series) -> Any:
    """Calcula la moda ponderada poblacional mediante factor Horvitz-Thompson."""
    valid_mask = series.notna() & weights.notna()
    if not valid_mask.any():
        non_na = series.dropna()
        return non_na.iloc[0] if len(non_na) > 0 else 0

    s_valid = series[valid_mask]
    w_valid = weights[valid_mask]
    weighted_counts = w_valid.groupby(s_valid).sum()
    return weighted_counts.idxmax()


def _prepare_raw_income_and_tfnr(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    out = df.copy()
    is_tfnr = (out["categoria_ocupacional"] == 5) if "categoria_ocupacional" in out.columns else pd.Series(False, index=out.index)

    raw_income = pd.Series(np.nan, index=out.index, dtype=float)
    if "categoria_ocupacional" in out.columns and "ingreso_dependiente" in out.columns:
        dep_mask = out["categoria_ocupacional"].isin([3, 4, 6]) & out["ingreso_dependiente"].notna()
        raw_income.loc[dep_mask] = out.loc[dep_mask, "ingreso_dependiente"]

    if "categoria_ocupacional" in out.columns and "ganancia_independiente" in out.columns:
        indep_mask = out["categoria_ocupacional"].isin([1, 2]) & out["ganancia_independiente"].notna()
        raw_income.loc[indep_mask] = out.loc[indep_mask, "ganancia_independiente"]

    if "ingreso_dependiente" in out.columns:
        raw_income = raw_income.combine_first(out["ingreso_dependiente"])
    if "ganancia_independiente" in out.columns:
        raw_income = raw_income.combine_first(out["ganancia_independiente"])

    raw_income.loc[is_tfnr] = 0.0
    out["log_ingreso"] = np.log1p(raw_income.clip(lower=0.0))
    return out, is_tfnr


class SurveyImputer:
    """
    Imputador stateful (fit en Train -> transform en Val/Test) para microdatos ENAHO.
    Nunca ajusta parámetros estadísticos con filas de prueba y preserva TFNR == 0.0.
    """

    NOMINAL_VARS = ["estado_civil", "es_lengua_originaria", "tipo_contrato"]
    ORDINAL_VARS = ["educacion_anios", "nbi_score", "acceso_digital"]
    FEATURE_COLS = [
        "edad", "es_mujer", "es_jefe_hogar",
        "educacion_anios", "es_lengua_originaria",
        "acceso_digital", "tiene_colateral_propiedad", "nbi_score",
        "es_urbano", "tiene_ruc", "informalidad", "empleo_vulnerable",
        "ahorro_juntas", "recibe_subsidio_estatal", "acude_olla_comedor"
    ]
    MICE_TARGET_COLS = ["categoria_ocupacional", "tamano_empresa", "log_ingreso"]

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.weight_col = config["data_specs"]["weight_col"]
        self.seed = int(config["project"]["seed"])
        self.mice_iterations = int(config["imputation"].get("mice_iterations", 5))
        self.threshold = float(config["imputation"].get("missing_threshold_univariate", 0.05))

        self.nominal_modes_: Dict[str, Any] = {}
        self.ordinal_medians_: Dict[str, float] = {}
        self.fallback_medians_: Dict[str, float] = {}
        self.impute_matrix_cols_: List[str] = []
        self.mice_imputer_: IterativeImputer | None = None
        self.is_fitted_: bool = False

    def fit(self, df_train: pd.DataFrame) -> "SurveyImputer":
        df = clean_sentinels(df_train)
        weights = df[self.weight_col] if self.weight_col in df.columns else pd.Series(1.0, index=df.index)

        self.nominal_modes_ = {}
        for col in self.NOMINAL_VARS:
            if col in df.columns:
                self.nominal_modes_[col] = weighted_mode(df[col], weights)
                df[col] = df[col].fillna(self.nominal_modes_[col])

        self.ordinal_medians_ = {}
        for col in self.ORDINAL_VARS:
            if col in df.columns:
                med = float(df[col].median()) if df[col].notna().any() else 0.0
                self.ordinal_medians_[col] = med
                df[col] = df[col].fillna(med)

        df, _ = _prepare_raw_income_and_tfnr(df)

        avail_feats = [c for c in self.FEATURE_COLS if c in df.columns]
        avail_targets = [c for c in self.MICE_TARGET_COLS if c in df.columns]
        self.impute_matrix_cols_ = avail_feats + avail_targets

        self.fallback_medians_ = {
            c: (float(df[c].median()) if df[c].notna().any() else 0.0)
            for c in self.impute_matrix_cols_
        }

        X_mice = df[self.impute_matrix_cols_].copy()
        self.mice_imputer_ = IterativeImputer(
            estimator=ExtraTreesRegressor(
                n_estimators=15, max_depth=10, random_state=self.seed, n_jobs=-1
            ),
            max_iter=self.mice_iterations,
            random_state=self.seed,
            initial_strategy="median",
        )
        self.mice_imputer_.fit(X_mice)
        self.is_fitted_ = True
        return self

    def transform(self, df_input: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted_ or self.mice_imputer_ is None:
            raise RuntimeError("SurveyImputer debe ajustarse con fit() antes de transform().")

        df = clean_sentinels(df_input)
        for col, mode_val in self.nominal_modes_.items():
            if col in df.columns:
                df[col] = df[col].fillna(mode_val)

        for col, med_val in self.ordinal_medians_.items():
            if col in df.columns:
                df[col] = df[col].fillna(med_val)

        df, is_tfnr = _prepare_raw_income_and_tfnr(df)

        X_mice = df[self.impute_matrix_cols_].copy()
        imputed_arr = self.mice_imputer_.transform(X_mice)
        X_imp = pd.DataFrame(imputed_arr, columns=self.impute_matrix_cols_, index=df.index)

        for col in self.MICE_TARGET_COLS:
            if col in X_imp.columns:
                df[col] = X_imp[col]

        # Re-inserción estricta de cero estructural para TFNR
        df.loc[is_tfnr, "log_ingreso"] = 0.0
        df["ingreso_mensual"] = np.expm1(df["log_ingreso"].clip(lower=0.0)).clip(lower=0.0).round(2)
        return df

    def fit_transform(self, df_train: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df_train).transform(df_train)


def run_full_imputation_pipeline(
    df: pd.DataFrame,
    config: Dict[str, Any]
) -> pd.DataFrame:
    """
    Orquesta limpieza, imputación univariada y MICE para análisis poblacional no supervisado
    respetando config['imputation']['mice_iterations'] y protegiendo llaves y TFNR=0.
    """
    logger.info("Iniciando pipeline integral de imputación (mice_iterations=%s).", config["imputation"].get("mice_iterations", 5))
    imputer = SurveyImputer(config=config)
    df_out = imputer.fit_transform(df)

    cols_to_check = [
        c for c in df_out.columns
        if pd.api.types.is_numeric_dtype(df_out[c]) and c not in PROTECTED_COLUMNS
    ]
    zero_var_cols = [c for c in cols_to_check if df_out[c].std() == 0]
    if zero_var_cols:
        logger.warning(f"Eliminando columnas con varianza cero: {zero_var_cols}")
        df_out = df_out.drop(columns=zero_var_cols)

    if imputer.weight_col in df_out.columns:
        mean_inc = np.average(df_out["ingreso_mensual"], weights=df_out[imputer.weight_col])
        n_tfnr = int((df_out.get("categoria_ocupacional", 0) == 5).sum())
        logger.info(f"Ingreso medio ponderado: S/. {mean_inc:.2f} | TFNR en S/. 0.00: {n_tfnr:,}")

    return df_out
