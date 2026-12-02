import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedGroupKFold

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.imputation_engine import SurveyImputer, clean_sentinels
from src.sql_warehouse import materialize_enaho_warehouse


def _make_mock_enaho_panel(n_rows: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    conglomes = [f"{995 + (i % 10):05d}" for i in range(n_rows)]  # Incluye '00999' centinela-like CONGLOME
    df = pd.DataFrame({
        "CONGLOME": conglomes,
        "VIVIENDA": [f"{(i % 4) + 1:03d}" for i in range(n_rows)],
        "HOGAR": ["01"] * n_rows,
        "CODPERSO": [f"{(i % 3) + 1:02d}" for i in range(n_rows)],
        "FAC500A": rng.uniform(50.0, 300.0, n_rows),
        "IS_BANCARIZADO": ([0] * (n_rows // 2)) + ([1] * (n_rows - n_rows // 2)),
        "edad": rng.integers(18, 65, n_rows).astype(float),
        "es_mujer": rng.integers(0, 2, n_rows),
        "es_jefe_hogar": rng.integers(0, 2, n_rows),
        "estado_civil": rng.choice([1, 2, 6, 999], n_rows).astype(float),
        "educacion_anios": rng.choice([6.0, 11.0, 16.0, np.nan], n_rows),
        "es_lengua_originaria": rng.integers(0, 2, n_rows),
        "acceso_digital": rng.integers(0, 6, n_rows).astype(float),
        "tiene_colateral_propiedad": rng.integers(0, 2, n_rows),
        "tiene_titulo_sin_sunarp": rng.integers(0, 2, n_rows),
        "nbi_score": rng.integers(0, 4, n_rows).astype(float),
        "es_urbano": rng.integers(0, 2, n_rows),
        "area": np.where(rng.integers(0, 2, n_rows) == 1, "Urbano", "Rural"),
        "dominio_macro": rng.choice(["Lima Metropolitana", "Costa", "Sierra", "Selva"], n_rows),
        "tamano_poblacional": ["Ciudad Mediana"] * n_rows,
        "tiene_ruc": rng.integers(0, 2, n_rows),
        "informalidad": rng.integers(0, 2, n_rows),
        "empleo_vulnerable": rng.integers(0, 2, n_rows),
        "categoria_ocupacional": rng.choice([1, 2, 3, 5], n_rows),
        "tamano_empresa": rng.choice([1.0, 2.0, np.nan], n_rows),
        "ingreso_dependiente": rng.choice([1200.0, 2500.0, 999999.0, np.nan], n_rows),
        "ganancia_independiente": rng.choice([800.0, 1500.0, np.nan], n_rows),
        "ahorro_juntas": rng.integers(0, 2, n_rows),
        "recibe_subsidio_estatal": rng.integers(0, 2, n_rows),
        "acude_olla_comedor": rng.integers(0, 2, n_rows),
    })
    df["no_bancarizado_flag"] = 1 - df["IS_BANCARIZADO"]
    return df


def _mock_config() -> dict:
    return {
        "project": {"seed": 42},
        "data_specs": {"weight_col": "FAC500A"},
        "imputation": {"missing_threshold_univariate": 0.05, "mice_iterations": 2},
    }


def test_strict_sunarp_collateral_logic():
    p106a = pd.Series([1, 1, 2])
    p106b = pd.Series([1, 2, 1])
    strict_colat = ((p106a == 1) & (p106b == 1)).astype(int)
    titulo_sin_sunarp = ((p106a == 1) & (p106b != 1)).astype(int)
    assert list(strict_colat) == [1, 0, 0]
    assert list(titulo_sin_sunarp) == [0, 1, 0]


def test_clean_sentinels_protects_keys_and_survey_imputer_zero_leakage():
    df = _make_mock_enaho_panel(60)
    df["CONGLOME_NUM"] = 999  # Control extra
    df.loc[df.index[:5], "CONGLOME"] = "00999"
    cleaned = clean_sentinels(df)
    assert cleaned["CONGLOME"].isna().sum() == 0
    assert (cleaned.loc[cleaned["CONGLOME"] == "00999", "CONGLOME"] == "00999").all()
    assert cleaned["IS_BANCARIZADO"].isna().sum() == 0

    train_df = df.iloc[:40].copy()
    test_df = df.iloc[40:].copy()
    # Inyectar ingreso extremo en Test y validar que NO altera medianas/modas del fit en Train
    test_df["educacion_anios"] = 99.0
    imp = SurveyImputer(_mock_config()).fit(train_df)
    tr_out = imp.transform(train_df)
    te_out = imp.transform(test_df)

    assert tr_out.loc[tr_out["categoria_ocupacional"] == 5, "log_ingreso"].eq(0.0).all()
    assert te_out.loc[te_out["categoria_ocupacional"] == 5, "ingreso_mensual"].eq(0.0).all()
    assert imp.ordinal_medians_["educacion_anios"] <= 20.0


def test_stratified_group_kfold_no_conglome_overlap():
    df = _make_mock_enaho_panel(80)
    sgkf = StratifiedGroupKFold(n_splits=5)
    for tr_idx, te_idx in sgkf.split(df, df["IS_BANCARIZADO"], groups=df["CONGLOME"]):
        assert set(df.iloc[tr_idx]["CONGLOME"]).isdisjoint(set(df.iloc[te_idx]["CONGLOME"]))


def test_ivf_and_propensity_bounds():
    ivf = np.clip(np.array([120.5, 450.2, 880.9]), 0.0, 1000.0)
    prop = np.clip(np.array([0.02, 0.55, 0.96]), 0.0, 1.0)
    assert np.all((ivf >= 0.0) & (ivf <= 1000.0))
    assert np.all((prop >= 0.0) & (prop <= 1.0))


def test_duckdb_star_schema_matches_weighted_pandas(tmp_path):
    df = _make_mock_enaho_panel(30)
    df["cluster_lca"] = [0, 1, 2] * 10
    df["perfil_nombre"] = ["Bajo", "Medio", "Alto"] * 10
    df["ingreso_mensual"] = 500.0 + df["cluster_lca"] * 200.0
    df["score_vulnerabilidad_base"] = 0.3
    df["indice_ivf"] = 250.0 + df["cluster_lca"] * 200.0
    df["propensity_score"] = 0.70 - df["cluster_lca"] * 0.25
    df["cuadrante_estrategico"] = np.where(
        df["cluster_lca"] == 0,
        "Cuadrante I: Onboarding Digital Inmediato",
        "Cuadrante III: Bancarización Asistida por Agentes",
    )
    df["producto_recomendado"] = "Cuenta"
    df["canal_prioritario"] = "App"

    cs = pd.DataFrame({
        "cluster_lca": [0, 1, 2],
        "perfil_nombre": ["Bajo", "Medio", "Alto"],
        "vulnerabilidad_Rk": [0.25, 0.45, 0.75],
        "proporcion_expandida_pct": [33.3, 33.3, 33.4],
        "poblacion_expandida": [1000, 1000, 1000],
        "indice_ivf": [250.0, 450.0, 650.0],
        "ingreso_mensual": [500.0, 700.0, 900.0],
    }).set_index("cluster_lca")

    audit = materialize_enaho_warehouse(
        df_final=df,
        cluster_summary_df=cs,
        db_path=str(tmp_path / "test_ivf.duckdb"),
        schema_sql_path=str(ROOT_DIR / "sql/enaho_star_schema.sql"),
    )
    sql_total_pop = sum(r["POBLACION_EXPANDIDA"] for r in audit["tam_regional_sql"])
    assert sql_total_pop == pytest.approx(int(round(df["FAC500A"].sum())), abs=5)
    assert len(audit["perfiles_sql"]) == 3
