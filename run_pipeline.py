"""
================================================================================
SCRIPT MAESTRO: run_pipeline.py
PROYECTO: ÍNDICE DE VULNERABILIDAD FINANCIERA (IVF) & MODELADO LOOK-ALIKE (ENAHO 2025)
================================================================================
Ejecuta de principio a fin el pipeline analítico y microeconométrico sin fugas:
1. Etapa 1: Integración relacional de 7 módulos ENAHO 2025 + colateral SUNARP estricto.
2. Etapa 2: Depuración de centinelas (con llaves protegidas) e imputación MICE (TFNR=0.0).
3. Etapa 3: StepMix Mixto (Bernoulli + Ordinal + Gaussiana) + Selección K* + Shannon IVF + Baseline MCA+GMM.
4. Etapa 4: Look-Alike StratifiedGroupKFold (CONGLOME) + SurveyImputer Inside-Fold + Isotónica FrozenEstimator + Baselines.
5. Etapa 5: Bootstrap complejo por conglomerados, TreeSHAP agrupado, DuckDB Star Schema, Dashboard HTML y PDF PC3.
"""

from __future__ import annotations

import logging
import os
import sys
import time
import joblib
import numpy as np
import yaml

from src.bootstrap_validation import run_complex_cluster_bootstrap
from src.enaho_2025_loader import integrate_enaho_2025_datasets
from src.explainability_and_strategy import (
    assign_strategic_quadrants,
    compute_shap_explanations,
    generate_research_figures,
)
from src.html_dashboard_generator import generate_interactive_bi_dashboard
from src.imputation_engine import run_full_imputation_pipeline
from src.lca_vulnerability_model import (
    build_continuous_ivf,
    compute_shannon_weights_and_base_score,
    evaluate_lca_k_grid,
    evaluate_mca_gmm_baseline,
    prepare_lca_feature_matrices,
)
from src.lookalike_propensity_model import (
    score_unbanked_population,
    train_and_calibrate_lookalike_model,
)
from src.pdf_research_generator import build_research_pdf_report
from src.sql_warehouse import materialize_enaho_warehouse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("pipeline_execution.log", mode="w", encoding="utf-8"),
    ],
)
logger = logging.getLogger("IVF_Pipeline")


def main():
    t_start = time.time()
    logger.info("================================================================================")
    logger.info("   INICIANDO PIPELINE MAESTRO: IVF Y MODELADO LOOK-ALIKE (ENAHO 2025)           ")
    logger.info("================================================================================")

    config_path = "config/config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    models_dir = config["paths"].get("models_dir", "models")
    processed_dir = config["paths"]["processed_dir"]
    os.makedirs(config["paths"]["reports_dir"], exist_ok=True)
    os.makedirs(config["paths"]["figures_dir"], exist_ok=True)
    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    # --------------------------------------------------------------------------
    # ETAPA 1: INGENIERÍA DE DATOS E INTEGRACIÓN ENAHO 2025
    # --------------------------------------------------------------------------
    logger.info(">>> [ETAPA 1/5] Carga e Integración Relacional Multi-Nivel de ENAHO 2025...")
    df_total_raw, df_unbanked_raw = integrate_enaho_2025_datasets(config)
    logger.info(f"Panel Adulto Total (18-65 años): {len(df_total_raw):,} registros.")
    logger.info(f"Población Objetivo No Bancarizada: {len(df_unbanked_raw):,} registros.")

    # --------------------------------------------------------------------------
    # ETAPA 2: IMPUTACIÓN DE NO BANCARIZADOS PARA SEGMENTACIÓN NO SUPERVISADA
    # (Nota: df_total_raw se mantiene sin imputar para evitar fuga entre folds)
    # --------------------------------------------------------------------------
    logger.info(">>> [ETAPA 2/5] Limpieza de Centinelas e Imputación Econométrica MICE (No Bancarizados)...")
    df_unbanked_clean = run_full_imputation_pipeline(df_unbanked_raw, config)

    # --------------------------------------------------------------------------
    # ETAPA 3: MODELO 1 — STEPMIX MIXTO, K* ÓPTIMO, SHANNON IVF Y BASELINE MCA+GMM
    # --------------------------------------------------------------------------
    logger.info(">>> [ETAPA 3/5] Estimación StepMix Mixta, Selección K* y Baseline MCA+GMM...")
    seed = int(config["project"]["seed"])
    X_all, cat_cols, cont_cols, weights, measurement_structure, cont_stats = prepare_lca_feature_matrices(
        df_unbanked_clean, seed=seed
    )
    best_model, k_star, metrics_grid_df, _ = evaluate_lca_k_grid(
        X_all, cat_cols, cont_cols, weights, measurement_structure, config
    )

    logger.info("Calculando Ponderación de Shannon y Score Base Vi...")
    V_i, shannon_w, _, weights_comp_df = compute_shannon_weights_and_base_score(df_unbanked_clean)

    logger.info("Construyendo Índice de Vulnerabilidad Financiera (IVF Continuo 0-1000)...")
    df_unbanked_ivf, cluster_summary_df, profile_names, sorted_cluster_order = build_continuous_ivf(
        df_unbanked_clean, best_model, X_all, V_i, config
    )

    mca_comp_df = evaluate_mca_gmm_baseline(
        df_unbanked_clean, df_unbanked_ivf["cluster_lca"].values, k_star, config
    )

    # --------------------------------------------------------------------------
    # ETAPA 4: MODELO 2 — LOOK-ALIKE STRICTLY OUT-OF-FOLD POR CONGLOMERADOS
    # --------------------------------------------------------------------------
    logger.info(">>> [ETAPA 4/5] Entrenamiento OOF Look-Alike (StratifiedGroupKFold + Isotónica)...")
    (
        lookalike_bundle,
        lookalike_comp_df,
        calibration_df,
        decile_lift_df,
        lookalike_metrics,
        oof_propensity,
    ) = train_and_calibrate_lookalike_model(df_total_raw, config)

    df_unbanked_scored, _ = score_unbanked_population(
        df_total_raw, df_unbanked_ivf, oof_propensity
    )

    # --------------------------------------------------------------------------
    # ETAPA 5: BOOTSTRAP POR CONGLOMERADOS, CUADRANTES, SHAP Y FIGURAS
    # --------------------------------------------------------------------------
    logger.info(">>> [ETAPA 5/5] Bootstrap Complejo por Conglomerados + SHAP Agrupado + Matriz 2D...")
    n_boot = int(config["bootstrap"]["n_replicates"])
    bootstrap_summary_df, bootstrap_data = run_complex_cluster_bootstrap(
        df_unbanked_scored,
        best_model,
        k_star,
        cat_cols,
        cont_cols,
        config,
        n_replicates=n_boot,
        sorted_cluster_order=sorted_cluster_order,
        cont_stats=cont_stats,
    )

    df_final = assign_strategic_quadrants(df_unbanked_scored, config)

    logger.info("Calculando Valores de Shapley (TreeSHAP con dominio agrupado pre-absoluto)...")
    df_total_imputed = lookalike_bundle["imputer"].transform(df_total_raw)
    _, shap_importance_df = compute_shap_explanations(
        lookalike_bundle["base_cb"], df_total_imputed, lookalike_bundle["features"]
    )

    logger.info("Generando Figuras de Investigación (7 láminas a 300 DPI)...")
    figure_paths = generate_research_figures(
        df_final,
        metrics_grid_df,
        shap_importance_df,
        bootstrap_data,
        cluster_summary_df,
        config["paths"]["figures_dir"],
        lookalike_comp_df=lookalike_comp_df,
        calibration_df=calibration_df,
        decile_lift_df=decile_lift_df,
        mca_comp_df=mca_comp_df,
    )

    # --------------------------------------------------------------------------
    # PERSISTENCIA DE MODELOS, CSVs Y ALMACÉN DIMENSIONAL DUCKDB
    # --------------------------------------------------------------------------
    bundle_path = os.path.join(models_dir, "ivf_lookalike_bundle.joblib")
    joblib.dump(
        {
            "lca_model": best_model,
            "k_star": k_star,
            "sorted_cluster_order": sorted_cluster_order,
            "cont_stats": cont_stats,
            "shannon_w": shannon_w,
            "profile_names": profile_names,
            "lookalike_bundle": lookalike_bundle,
        },
        bundle_path,
    )

    logger.info(f"Exportando resultados tabulares (10 CSVs) a {processed_dir}...")
    df_final.to_csv(os.path.join(processed_dir, "enaho_2025_no_bancarizados_ivf_scored.csv"), index=False, sep=";", encoding="latin1")
    cluster_summary_df.to_csv(os.path.join(processed_dir, "resumen_perfiles_k_star.csv"), sep=";", encoding="latin1")
    metrics_grid_df.to_csv(os.path.join(processed_dir, "grilla_evaluacion_k.csv"), index=False, sep=";", encoding="latin1")
    bootstrap_summary_df.to_csv(os.path.join(processed_dir, "validacion_bootstrap_resumen.csv"), index=False, sep=";", encoding="latin1")
    shap_importance_df.to_csv(os.path.join(processed_dir, "importancia_variables_shap.csv"), index=False, sep=";", encoding="latin1")
    weights_comp_df.to_csv(os.path.join(processed_dir, "comparacion_pesos_dimensiones.csv"), index=False, sep=";", encoding="latin1")
    lookalike_comp_df.to_csv(os.path.join(processed_dir, "lookalike_model_comparison.csv"), index=False, sep=";", encoding="latin1")
    calibration_df.to_csv(os.path.join(processed_dir, "lookalike_calibration_curve.csv"), index=False, sep=";", encoding="latin1")
    decile_lift_df.to_csv(os.path.join(processed_dir, "lookalike_decile_lift.csv"), index=False, sep=";", encoding="latin1")
    mca_comp_df.to_csv(os.path.join(processed_dir, "lca_vs_mca_gmm_baseline.csv"), index=False, sep=";", encoding="latin1")

    sql_audit = materialize_enaho_warehouse(
        df_final=df_final,
        cluster_summary_df=cluster_summary_df,
        db_path=config["paths"].get("duckdb_path", "reports/data/enaho_ivf_dw.duckdb"),
        schema_sql_path="sql/enaho_star_schema.sql",
    )

    # --------------------------------------------------------------------------
    # COMPILACIÓN DE ENTREGABLES (HTML + PDF PC3)
    # --------------------------------------------------------------------------
    logger.info(">>> Compilando Dashboard Interactivo Autónomo (Plotly HTML)...")
    html_path = generate_interactive_bi_dashboard(
        df_unbanked=df_final,
        df_total=df_total_raw,
        metrics_grid_df=metrics_grid_df,
        cluster_summary_df=cluster_summary_df,
        shap_importance_df=shap_importance_df,
        bootstrap_summary_df=bootstrap_summary_df,
        profile_names=profile_names,
        k_star=k_star,
        output_html_path=config["paths"]["dashboard_html"],
        lookalike_comp_df=lookalike_comp_df,
        calibration_df=calibration_df,
        decile_lift_df=decile_lift_df,
        mca_comp_df=mca_comp_df,
        shannon_w=shannon_w,
        logit_params=lookalike_bundle["logit_params"],
        alpha_ivf=float(config["lca_model"]["alpha_ivf"]),
    )

    logger.info(">>> Compilando Informe Técnico Editorial PC3 (Chrome Headless PDF)...")
    pdf_path = build_research_pdf_report(
        df_unbanked=df_final,
        df_total=df_total_raw,
        metrics_grid_df=metrics_grid_df,
        cluster_summary_df=cluster_summary_df,
        shap_importance_df=shap_importance_df,
        bootstrap_summary_df=bootstrap_summary_df,
        weights_comparison_df=weights_comp_df,
        lookalike_comp_df=lookalike_comp_df,
        mca_comp_df=mca_comp_df,
        decile_lift_df=decile_lift_df,
        sql_audit=sql_audit,
        figure_paths=figure_paths,
        k_star=k_star,
        output_pdf_path=config["paths"]["report_pdf"],
    )

    t_elapsed = time.time() - t_start
    logger.info("================================================================================")
    logger.info(f"   PIPELINE COMPLETADO CON ÉXITO EN {t_elapsed / 60:.2f} MINUTOS ({t_elapsed:.1f} SEGUNDOS)")
    logger.info("================================================================================")
    logger.info(f"1. K* Óptimo Seleccionado Algorítmicamente: K* = {k_star}")
    logger.info(f"2. Población No Bancarizada Expandida: {int(round(df_final['FAC500A'].sum())):,} personas")
    logger.info(f"3. IVF Medio Ponderado: {np.average(df_final['indice_ivf'], weights=df_final['FAC500A']):.2f} puntos")
    logger.info(
        f"4. Desempeño Look-Alike OOF Calibrado: PR-AUC = {lookalike_metrics['PR_AUC']:.4f} | "
        f"ROC-AUC = {lookalike_metrics['ROC_AUC']:.4f} | ECE = {lookalike_metrics['ECE']:.5f} | "
        f"KS = {lookalike_metrics['KS_Statistic']:.2f}%"
    )
    logger.info(f"5. Bundle Persistido: {bundle_path} ({os.path.getsize(bundle_path):,} bytes)")
    logger.info(f"6. DuckDB DW: {sql_audit['db_path']} | Tablas: {sql_audit['table_counts']}")
    logger.info(f"7. Dashboard HTML Autónomo: {html_path} ({os.path.getsize(html_path):,} bytes)")
    logger.info(f"8. Informe Técnico PDF (PC3): {pdf_path} ({os.path.getsize(pdf_path):,} bytes)")
    logger.info("================================================================================")


if __name__ == "__main__":
    main()
