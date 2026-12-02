"""
================================================================================
MÓDULO: src/sql_warehouse.py
ALMACÉN DIMENSIONAL DUCKDB PARA ENAHO 2025 (IVF + LOOK-ALIKE + TAM/SAM)
================================================================================
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

import duckdb
import pandas as pd

logger = logging.getLogger(__name__)


def materialize_enaho_warehouse(
    df_final: pd.DataFrame,
    cluster_summary_df: pd.DataFrame,
    db_path: str = "reports/data/enaho_ivf_dw.duckdb",
    schema_sql_path: str = "sql/enaho_star_schema.sql",
) -> Dict[str, Any]:
    """
    Materializa dimensiones (Hogar/Ubigeo, Perfil Vulnerabilidad) y hechos
    (IVF + Propensión Look-Alike + Cuadrantes) en DuckDB y verifica vistas SQL.
    """
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)

    df_work = df_final.copy()
    sk_hogar = (
        df_work["CONGLOME"].astype(str) + "-"
        + df_work["VIVIENDA"].astype(str) + "-"
        + df_work["HOGAR"].astype(str)
    )
    sk_persona = sk_hogar + "-" + df_work["CODPERSO"].astype(str)

    dim_hogar = pd.DataFrame({
        "SK_HOGAR": sk_hogar,
        "CONGLOME": df_work["CONGLOME"].astype(str),
        "VIVIENDA": df_work["VIVIENDA"].astype(str),
        "HOGAR": df_work["HOGAR"].astype(str),
        "DOMINIO_MACRO": df_work["dominio_macro"].astype(str),
        "AREA": df_work["area"].astype(str),
        "TAMANO_POBLACIONAL": df_work.get("tamano_poblacional", pd.Series("N/D", index=df_work.index)).astype(str),
        "TIENE_COLATERAL_PROPIEDAD": df_work["tiene_colateral_propiedad"].astype(int),
        "TIENE_TITULO_SIN_SUNARP": df_work.get("tiene_titulo_sin_sunarp", pd.Series(0, index=df_work.index)).astype(int),
        "NBI_SCORE": df_work["nbi_score"].astype(int),
    }).drop_duplicates(subset=["SK_HOGAR"])

    cs_reset = cluster_summary_df.reset_index()
    dim_perfil = pd.DataFrame({
        "CLUSTER_LCA": cs_reset["cluster_lca"].astype(int),
        "PERFIL_NOMBRE": cs_reset["perfil_nombre"].astype(str),
        "VULNERABILIDAD_RK": cs_reset["vulnerabilidad_Rk"].astype(float),
        "MASA_POBLACIONAL_PCT": cs_reset["proporcion_expandida_pct"].astype(float),
        "POBLACION_EXPANDIDA": cs_reset["poblacion_expandida"].astype(int),
        "IVF_MEDIO": cs_reset["indice_ivf"].astype(float),
        "INGRESO_MEDIO": cs_reset["ingreso_mensual"].astype(float),
    })

    fact_ivf = pd.DataFrame({
        "SK_PERSONA": sk_persona,
        "SK_HOGAR": sk_hogar,
        "CONGLOME": df_work["CONGLOME"].astype(str),
        "CODPERSO": df_work["CODPERSO"].astype(str),
        "CLUSTER_LCA": df_work["cluster_lca"].astype(int),
        "FAC500A": df_work["FAC500A"].astype(float),
        "INGRESO_MENSUAL": df_work["ingreso_mensual"].astype(float),
        "SCORE_VULNERABILIDAD_BASE": df_work["score_vulnerabilidad_base"].astype(float),
        "INDICE_IVF": df_work["indice_ivf"].astype(float),
        "PROPENSITY_SCORE": df_work["propensity_score"].astype(float),
        "CUADRANTE_ESTRATEGICO": df_work["cuadrante_estrategico"].astype(str),
        "PRODUCTO_RECOMENDADO": df_work["producto_recomendado"].astype(str),
        "CANAL_PRIORITARIO": df_work["canal_prioritario"].astype(str),
    }).drop_duplicates(subset=["SK_PERSONA"])

    con = duckdb.connect(str(db_file))
    try:
        con.register("_tmp_dim_hogar", dim_hogar)
        con.register("_tmp_dim_perfil", dim_perfil)
        con.register("_tmp_fact_ivf", fact_ivf)

        schema_file = Path(schema_sql_path)
        if schema_file.exists():
            con.execute(schema_file.read_text(encoding="utf-8"))

        con.execute("DELETE FROM DIM_HOGAR_UBIGEO; INSERT INTO DIM_HOGAR_UBIGEO SELECT * FROM _tmp_dim_hogar;")
        con.execute("DELETE FROM DIM_PERFIL_VULNERABILIDAD; INSERT INTO DIM_PERFIL_VULNERABILIDAD SELECT * FROM _tmp_dim_perfil;")
        con.execute("DELETE FROM FACT_IVF_INCLUSION_ENAHO; INSERT INTO FACT_IVF_INCLUSION_ENAHO SELECT * FROM _tmp_fact_ivf;")

        tam_df = con.execute("SELECT * FROM VW_TAM_SAM_SOM_REGIONAL").df()
        perfiles_df = con.execute("SELECT * FROM VW_PERFILES_VULNERABILIDAD").df()
        counts = {
            "dim_hogar_ubigeo": int(con.execute("SELECT COUNT(*) FROM DIM_HOGAR_UBIGEO").fetchone()[0]),
            "dim_perfil_vulnerabilidad": int(con.execute("SELECT COUNT(*) FROM DIM_PERFIL_VULNERABILIDAD").fetchone()[0]),
            "fact_ivf_inclusion_enaho": int(con.execute("SELECT COUNT(*) FROM FACT_IVF_INCLUSION_ENAHO").fetchone()[0]),
        }
    finally:
        con.close()

    logger.info(f"DuckDB ENAHO Warehouse materializado en {db_file} | Conteos: {counts}")
    return {
        "db_path": str(db_file),
        "table_counts": counts,
        "tam_regional_sql": tam_df.to_dict(orient="records"),
        "perfiles_sql": perfiles_df.to_dict(orient="records"),
    }
