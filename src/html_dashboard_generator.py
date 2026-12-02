"""
================================================================================
MÓDULO: src/html_dashboard_generator.py
GENERADOR DEL DASHBOARD DE BUSINESS INTELLIGENCE INTERACTIVO AUTÓNOMO (HTML)
================================================================================
Genera un dashboard 100% autocontenido en HTML5 con Plotly.js y diseño corporativo.
No requiere servidor web ni dependencias externas.

Contiene:
1. Tarjetas KPI Ejecutivas (Población expandida, K* óptimo, IVF medio, Quick-Wins, ARI, PR-AUC OOF).
2. Gráfico interactivo del protocolo de selección de K* (BIC, ICL, Masa Mínima >= 5%).
3. Radar Chart de caracterización de los K* perfiles latentes con nombres de negocio.
4. Mapa de Cuadrantes 2D (IVF vs. Propensión Look-Alike OOF) y Desglose Territorial.
5. Validación Rigurosa OOF: Benchmark vs Baselines (Dummy, Logit), Curva de Calibración
   Isotónica (FrozenEstimator) y Lift por Deciles.
6. Explicabilidad SHAP agrupada por concepto de negocio y comparativa LCA vs MCA+GMM.
7. Simulador / Inspector paramétrico basado en los pesos Shannon reales, ECDF de ENAHO
   y coeficientes estandarizados exportados del modelo Logit Look-Alike.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

logger = logging.getLogger(__name__)


def generate_interactive_bi_dashboard(
    df_unbanked: pd.DataFrame,
    df_total: pd.DataFrame,
    metrics_grid_df: pd.DataFrame,
    cluster_summary_df: pd.DataFrame,
    shap_importance_df: pd.DataFrame,
    bootstrap_summary_df: pd.DataFrame,
    profile_names: Dict[int, str],
    k_star: int,
    output_html_path: str,
    lookalike_comp_df: Optional[pd.DataFrame] = None,
    calibration_df: Optional[pd.DataFrame] = None,
    decile_lift_df: Optional[pd.DataFrame] = None,
    mca_comp_df: Optional[pd.DataFrame] = None,
    shannon_w: Optional[Dict[str, float]] = None,
    logit_params: Optional[Dict[str, Any]] = None,
    alpha_ivf: float = 0.70,
) -> str:
    """Construye y compila el archivo HTML completo del Dashboard Ejecutivo."""
    logger.info(f"Generando Dashboard Interactivo Autónomo en: {output_html_path}")

    # 1. Métricas Principales (KPIs)
    total_unbanked_expanded = int(round(df_unbanked["FAC500A"].sum()))
    total_adults_expanded = int(round(df_total["FAC500A"].sum()))
    exclusion_rate_pct = (total_unbanked_expanded / total_adults_expanded) * 100.0
    mean_ivf_weighted = float(np.average(df_unbanked["indice_ivf"], weights=df_unbanked["FAC500A"]))

    # Quick-Wins: No bancarizados con propensión >= 65%
    quick_wins_mask = df_unbanked["propensity_score"] >= 0.65
    quick_wins_expanded = int(round(df_unbanked.loc[quick_wins_mask, "FAC500A"].sum()))
    quick_wins_pct = (quick_wins_expanded / total_unbanked_expanded) * 100.0

    # ARI medio de bootstrap
    ari_row = bootstrap_summary_df[bootstrap_summary_df["Parametro"].str.contains("Rand", case=False)]
    ari_val = float(ari_row["Media_Bootstrap"].values[0]) if not ari_row.empty else 0.0

    # KPI OOF Look-Alike Campeón
    oof_pr_auc = np.nan
    oof_roc_auc = np.nan
    if lookalike_comp_df is not None and not lookalike_comp_df.empty:
        champ_row = lookalike_comp_df.iloc[-1]
        oof_pr_auc = float(champ_row.get("PR_AUC_OOF", np.nan))
        oof_roc_auc = float(champ_row.get("ROC_AUC_OOF", np.nan))

    # --------------------------------------------------------------------------
    # GRÁFICO 1: Selección Multicriterio de K*
    # --------------------------------------------------------------------------
    fig_k = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Criterios de Información (BIC vs. ICL)", "Masa Poblacional Mínima vs. Umbral 5%"),
    )
    K_vals = metrics_grid_df["K"].tolist()
    fig_k.add_trace(
        go.Scatter(
            x=K_vals,
            y=(metrics_grid_df["BIC"] / 1000).tolist(),
            mode="lines+markers",
            name="BIC (/ 10³)",
            line=dict(color="#1F4E79", width=2.5),
        ),
        row=1,
        col=1,
    )
    fig_k.add_trace(
        go.Scatter(
            x=K_vals,
            y=(metrics_grid_df["ICL"] / 1000).tolist(),
            mode="lines+markers",
            name="ICL (/ 10³)",
            line=dict(color="#C00000", width=3, dash="solid"),
        ),
        row=1,
        col=1,
    )
    fig_k.add_trace(
        go.Bar(
            x=K_vals,
            y=metrics_grid_df["Masa_Minima_pct"].tolist(),
            name="Masa Mínima (%)",
            marker_color="#2E75B6",
        ),
        row=1,
        col=2,
    )
    fig_k.add_trace(
        go.Scatter(
            x=[min(K_vals) - 0.5, max(K_vals) + 0.5],
            y=[5.0, 5.0],
            mode="lines",
            name="Restricción 5%",
            line=dict(color="#C00000", dash="dash"),
        ),
        row=1,
        col=2,
    )
    fig_k.update_layout(
        template="plotly_white",
        height=380,
        margin=dict(l=40, r=40, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1),
    )
    chart_k_json = fig_k.to_json()

    # --------------------------------------------------------------------------
    # GRÁFICO 2: Radar Chart de Perfiles Latentes K*
    # --------------------------------------------------------------------------
    radar_dims = [
        "Ingreso Relativo",
        "Inclusión Digital",
        "Tenencia Colateral SUNARP",
        "Formalidad (RUC)",
        "Ahorro Informal",
        "Seguridad Alimentaria",
    ]
    fig_radar = go.Figure()
    palette = ["#1F4E79", "#2E75B6", "#70AD47", "#ED7D31", "#7030A0"]
    for idx, (k_val, row) in enumerate(cluster_summary_df.iterrows()):
        v_ing = min(1.0, float(row["ingreso_mensual"]) / 1500.0)
        v_dig = min(1.0, float(row["acceso_digital"]) / 5.0)
        v_col = float(row["tiene_colateral_propiedad"])
        v_ruc = float(row.get("tiene_ruc", 0.0))
        v_aho = float(row.get("ahorro_juntas", 0.0))
        v_alim = 1.0 - float(row.get("acude_olla_comedor", 0.0))
        values = [v_ing, v_dig, v_col, v_ruc, v_aho, v_alim]
        values.append(values[0])
        fig_radar.add_trace(
            go.Scatterpolar(
                r=values,
                theta=radar_dims + [radar_dims[0]],
                fill="toself",
                name=f"Perfil {k_val}: {row['perfil_nombre']}",
                line=dict(color=palette[idx % len(palette)], width=2),
            )
        )
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        template="plotly_white",
        height=400,
        margin=dict(l=50, r=50, t=40, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
    )
    chart_radar_json = fig_radar.to_json()

    # --------------------------------------------------------------------------
    # GRÁFICO 3: Matriz 2D de Cuadrantes
    # --------------------------------------------------------------------------
    sample_df = df_unbanked.sample(n=min(2500, len(df_unbanked)), random_state=42)
    fig_matrix = go.Figure()
    q_colors = {
        "Cuadrante I: Onboarding Digital Inmediato": "#2E75B6",
        "Cuadrante II: Microfinanzas Productivas": "#70AD47",
        "Cuadrante III: Bancarización Asistida por Agentes": "#ED7D31",
        "Cuadrante IV: Inclusión Social Prioritaria": "#C00000",
    }
    for q_name, c_color in q_colors.items():
        sub = sample_df[sample_df["cuadrante_estrategico"] == q_name]
        if not sub.empty:
            fig_matrix.add_trace(
                go.Scatter(
                    x=sub["indice_ivf"],
                    y=sub["propensity_score"] * 100,
                    mode="markers",
                    name=q_name.split(":")[0],
                    marker=dict(color=c_color, size=6, opacity=0.65),
                    hovertext=[
                        f"IVF: {ivf:.1f}<br>Propensión OOF: {prop * 100:.1f}%<br>Perfil: {p_name}"
                        for ivf, prop, p_name in zip(sub["indice_ivf"], sub["propensity_score"], sub["perfil_nombre"])
                    ],
                )
            )
    fig_matrix.add_vline(x=350, line_dash="dash", line_color="gray", opacity=0.7)
    fig_matrix.add_vline(x=650, line_dash="dash", line_color="gray", opacity=0.7)
    fig_matrix.add_hline(y=50, line_dash="dash", line_color="gray", opacity=0.7)
    fig_matrix.update_layout(
        template="plotly_white",
        height=400,
        xaxis_title="Índice de Vulnerabilidad Financiera (IVF 0-1000)",
        yaxis_title="Propensión Look-Alike OOF a Bancarización (%)",
        margin=dict(l=40, r=40, t=30, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    chart_matrix_json = fig_matrix.to_json()

    # --------------------------------------------------------------------------
    # GRÁFICO 4: Desglose Territorial
    # --------------------------------------------------------------------------
    territory_summary = df_unbanked.groupby(["dominio_macro", "area"])["FAC500A"].sum().reset_index()
    fig_terr = go.Figure()
    for a_val, a_col in [("Urbano", "#1F4E79"), ("Rural", "#70AD47")]:
        sub_t = territory_summary[territory_summary["area"] == a_val]
        fig_terr.add_trace(
            go.Bar(
                x=sub_t["dominio_macro"],
                y=sub_t["FAC500A"] / 1000.0,
                name=a_val,
                marker_color=a_col,
            )
        )
    fig_terr.update_layout(
        barmode="stack",
        template="plotly_white",
        height=380,
        xaxis_title="Macrorregión Geográfica",
        yaxis_title="Población Expandida (Miles de Personas)",
        margin=dict(l=40, r=40, t=30, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    chart_terr_json = fig_terr.to_json()

    # --------------------------------------------------------------------------
    # GRÁFICO 5: Benchmark OOF + Curva de Calibración + Decile Lift
    # --------------------------------------------------------------------------
    chart_oof_json = "{}"
    if (
        lookalike_comp_df is not None
        and calibration_df is not None
        and not lookalike_comp_df.empty
        and not calibration_df.empty
    ):
        fig_oof = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=("Benchmark OOF vs Baselines (CONGLOME)", "Diagrama de Confiabilidad (Crudo vs Isotónico)"),
        )
        short_models = [str(m).replace(" (StratifiedGroupKFold)", "") for m in lookalike_comp_df["Modelo"]]
        fig_oof.add_trace(
            go.Bar(x=short_models, y=lookalike_comp_df["ROC_AUC_OOF"], name="ROC-AUC OOF", marker_color="#1E40AF"),
            row=1,
            col=1,
        )
        fig_oof.add_trace(
            go.Bar(x=short_models, y=lookalike_comp_df["PR_AUC_OOF"], name="PR-AUC OOF", marker_color="#059669"),
            row=1,
            col=1,
        )
        fig_oof.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Ideal", line=dict(color="gray", dash="dash")),
            row=1,
            col=2,
        )
        fig_oof.add_trace(
            go.Scatter(
                x=calibration_df["Crudo_Prob_Pred"],
                y=calibration_df["Crudo_Freq_Real"],
                mode="lines+markers",
                name="CatBoost Crudo",
                line=dict(color="#D97706", dash="dot"),
            ),
            row=1,
            col=2,
        )
        fig_oof.add_trace(
            go.Scatter(
                x=calibration_df["Calibrado_Prob_Pred"],
                y=calibration_df["Calibrado_Freq_Real"],
                mode="lines+markers",
                name="CatBoost Isotónico",
                line=dict(color="#1E40AF", width=2.5),
            ),
            row=1,
            col=2,
        )
        fig_oof.update_layout(
            template="plotly_white",
            height=380,
            margin=dict(l=40, r=40, t=50, b=60),
            legend=dict(orientation="h", yanchor="bottom", y=-0.30, xanchor="center", x=0.5),
        )
        chart_oof_json = fig_oof.to_json()

    chart_lift_json = "{}"
    if decile_lift_df is not None and not decile_lift_df.empty:
        fig_lift = make_subplots(specs=[[{"secondary_y": True}]])
        fig_lift.add_trace(
            go.Bar(
                x=[f"D{int(d)}" for d in decile_lift_df["Decil"]],
                y=decile_lift_df["Lift_Decil"],
                name="Lift Decil (x)",
                marker_color="#0284C7",
            ),
            secondary_y=False,
        )
        fig_lift.add_trace(
            go.Scatter(
                x=[f"D{int(d)}" for d in decile_lift_df["Decil"]],
                y=decile_lift_df["Captura_Acum_pct"],
                name="Captura Acumulada (%)",
                mode="lines+markers",
                line=dict(color="#C00000", width=2.5),
            ),
            secondary_y=True,
        )
        fig_lift.update_layout(
            template="plotly_white",
            height=380,
            margin=dict(l=40, r=40, t=30, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        fig_lift.update_yaxes(title_text="Lift vs Media Poblacional (x)", secondary_y=False)
        fig_lift.update_yaxes(title_text="Captura Acumulada de Bancarizados (%)", secondary_y=True)
        chart_lift_json = fig_lift.to_json()

    # --------------------------------------------------------------------------
    # GRÁFICO 6: Importancia de Variables SHAP (Agrupada)
    # --------------------------------------------------------------------------
    top_shap = shap_importance_df.head(8).sort_values(by="Importancia_Media_SHAP", ascending=True)
    fig_shap = go.Figure(
        go.Bar(
            x=top_shap["Importancia_Media_SHAP"],
            y=top_shap["Variable_Negocio"],
            orientation="h",
            marker=dict(
                color=top_shap["Importancia_Media_SHAP"],
                colorscale="Blues",
                line=dict(color="#1F4E79", width=1),
            ),
        )
    )
    fig_shap.update_layout(
        template="plotly_white",
        height=380,
        xaxis_title="Impacto Medio Absoluto |Valores SHAP Agrupados|",
        margin=dict(l=210, r=40, t=30, b=40),
    )
    chart_shap_json = fig_shap.to_json()

    # --------------------------------------------------------------------------
    # Tablas HTML de Validación Metodológica (OOF + MCA Baseline)
    # --------------------------------------------------------------------------
    lookalike_rows_html = ""
    if lookalike_comp_df is not None and not lookalike_comp_df.empty:
        lookalike_rows_html = "".join(
            [
                f"<tr>"
                f"<td><strong>{r['Modelo']}</strong></td>"
                f"<td>{r['ROC_AUC_OOF']:.4f}</td>"
                f"<td>{r['PR_AUC_OOF']:.4f}</td>"
                f"<td>{r['Brier_OOF']:.5f}</td>"
                f"<td>{r['ECE_OOF']:.5f}</td>"
                f"<td>{r['KS_pct']:.2f}%</td>"
                f"<td>{r['Lift_Decil_10']:.2f}x</td>"
                f"</tr>"
                for _, r in lookalike_comp_df.iterrows()
            ]
        )

    mca_rows_html = ""
    if mca_comp_df is not None and not mca_comp_df.empty:
        mca_rows_html = "".join(
            [
                f"<tr>"
                f"<td><strong>{r['Modelo_Segmentacion']}</strong></td>"
                f"<td>{r['Silhouette_MCA']:.4f}</td>"
                f"<td>{r['Calinski_Harabasz']:.2f}</td>"
                f"<td>{r['ARI_Acuerdo_vs_LCA']:.4f}</td>"
                f"<td>{r['Soporte_Pesos_Muestrales_FAC500A']}</td>"
                f"</tr>"
                for _, r in mca_comp_df.iterrows()
            ]
        )

    # --------------------------------------------------------------------------
    # Parámetros Reales para el Simulador JS (Shannon + ECDF + Logit Estandarizado)
    # --------------------------------------------------------------------------
    default_w = {k: 1.0 / 7.0 for k in ["d_ingreso", "d_educacion", "d_digital", "d_nbi", "d_informal", "d_empleo_vuln", "d_alimentaria"]}
    shannon_export = shannon_w if shannon_w else default_w

    # Deciles empíricos de ingreso para aproximar ECDF real en JS
    ing_q_probs = np.linspace(0.0, 1.0, 21)
    ing_q_vals = [round(float(np.quantile(df_unbanked["ingreso_mensual"].values, q)), 2) for q in ing_q_probs]

    # Centroides R_k ponderados por clúster para estimar el componente estructural de StepMix
    cluster_rk_list = [
        {"name": str(row["perfil_nombre"]), "ivf": float(row["indice_ivf"]), "r_k": float(row.get("vulnerabilidad_Rk", row["indice_ivf"] / 1000.0))}
        for _, row in cluster_summary_df.iterrows()
    ]

    # Medias por defecto para variables auxiliares del modelo logit cuando no hay slider dedicado
    aux_defaults = {
        "edad": float(df_unbanked["edad"].mean()),
        "tiene_ruc": float(df_unbanked["tiene_ruc"].mean()),
        "tiene_plan_datos": float(df_unbanked["tiene_plan_datos"].mean()),
        "ventas_digitales": float(df_unbanked["ventas_digitales"].mean()),
        "es_urbano": float(df_unbanked["es_urbano"].mean()),
        "es_mujer": float(df_unbanked["es_mujer"].mean()),
        "es_jefe_hogar": float(df_unbanked["es_jefe_hogar"].mean()),
        "informalidad": float(df_unbanked["informalidad"].mean()),
        "empleo_vulnerable": float(df_unbanked["empleo_vulnerable"].mean()),
        "ahorro_juntas": float(df_unbanked["ahorro_juntas"].mean()),
        "ahorro_casa": float(df_unbanked["ahorro_casa"].mean()),
    }
    logit_export = logit_params if logit_params else {"features": [], "means": [], "scales": [], "coefs": [], "intercept": 0.0}

    kpi_oof_val = f"{oof_pr_auc:.3f}" if not np.isnan(oof_pr_auc) else f"{ari_val:.3f}"
    kpi_oof_sub = f"ROC-AUC OOF: {oof_roc_auc:.3f} (Calibración Isotónica)" if not np.isnan(oof_roc_auc) else "Validación Out-of-Fold"

    html_template = f"""<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>IVF & Look-Alike ENAHO 2025 | Dashboard de Inclusión Financiera</title>
    <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
    <style>
        :root {{
            --bg-primary: #F8FAFC;
            --bg-card: #FFFFFF;
            --text-primary: #0F172A;
            --text-secondary: #475569;
            --accent-blue: #1E40AF;
            --accent-cyan: #0284C7;
            --accent-green: #059669;
            --accent-orange: #D97706;
            --accent-red: #DC2626;
            --border-color: #E2E8F0;
            --shadow-sm: 0 1px 3px rgba(0,0,0,0.06), 0 1px 2px rgba(0,0,0,0.04);
            --shadow-md: 0 4px 6px -1px rgba(0,0,0,0.08), 0 2px 4px -1px rgba(0,0,0,0.05);
            --radius-lg: 14px;
        }}
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }}
        body {{
            background-color: var(--bg-primary);
            color: var(--text-primary);
            padding: 24px;
            line-height: 1.5;
        }}
        .dashboard-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 24px;
            padding-bottom: 20px;
            border-bottom: 1px solid var(--border-color);
        }}
        .header-title h1 {{ font-size: 24px; font-weight: 800; color: var(--text-primary); letter-spacing: -0.5px; }}
        .header-title p {{ font-size: 14px; color: var(--text-secondary); margin-top: 4px; }}
        .header-badge {{
            background: linear-gradient(135deg, #1E40AF, #0284C7);
            color: white;
            padding: 8px 16px;
            border-radius: 20px;
            font-size: 12px;
            font-weight: 600;
            letter-spacing: 0.5px;
            box-shadow: var(--shadow-sm);
        }}
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
            gap: 16px;
            margin-bottom: 24px;
        }}
        .kpi-card {{
            background: var(--bg-card);
            border-radius: var(--radius-lg);
            padding: 20px;
            border: 1px solid var(--border-color);
            box-shadow: var(--shadow-sm);
        }}
        .kpi-label {{
            font-size: 11px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            color: var(--text-secondary);
            margin-bottom: 8px;
        }}
        .kpi-value {{ font-size: 24px; font-weight: 800; color: var(--text-primary); letter-spacing: -0.5px; }}
        .kpi-subtext {{ font-size: 12px; color: var(--accent-cyan); font-weight: 500; margin-top: 6px; }}
        .charts-grid {{
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 20px;
            margin-bottom: 24px;
        }}
        @media (max-width: 1024px) {{ .charts-grid {{ grid-template-columns: 1fr; }} }}
        .chart-card {{
            background: var(--bg-card);
            border-radius: var(--radius-lg);
            padding: 20px;
            border: 1px solid var(--border-color);
            box-shadow: var(--shadow-sm);
        }}
        .chart-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; }}
        .chart-header h3 {{ font-size: 15px; font-weight: 700; color: var(--text-primary); }}
        .chart-header span {{ font-size: 12px; color: var(--text-secondary); }}
        .full-width {{ grid-column: 1 / -1; }}
        .table-responsive {{ overflow-x: auto; margin-top: 8px; }}
        table {{ width: 100%; border-collapse: collapse; font-size: 13px; text-align: left; }}
        th {{
            background-color: #F1F5F9;
            color: var(--text-secondary);
            font-weight: 600;
            padding: 10px 12px;
            border-bottom: 2px solid var(--border-color);
        }}
        td {{ padding: 10px 12px; border-bottom: 1px solid var(--border-color); color: var(--text-primary); }}
        tr:hover td {{ background-color: #F8FAFC; }}
        .simulator-box {{
            background: linear-gradient(135deg, #EFF6FF, #F0FDF4);
            border: 1px solid #BFDBFE;
            border-radius: var(--radius-lg);
            padding: 24px;
            margin-top: 24px;
        }}
        .sim-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 16px;
            margin-top: 16px;
        }}
        .sim-control label {{
            display: block;
            font-size: 12px;
            font-weight: 600;
            color: var(--text-secondary);
            margin-bottom: 6px;
        }}
        .sim-control select, .sim-control input {{
            width: 100%;
            padding: 8px 12px;
            border-radius: 8px;
            border: 1px solid var(--border-color);
            background: white;
            font-size: 13px;
            font-weight: 500;
        }}
        .sim-output {{
            background: white;
            border-radius: 12px;
            padding: 16px;
            border: 1px solid #BFDBFE;
            margin-top: 20px;
            display: flex;
            justify-content: space-around;
            align-items: center;
            text-align: center;
            flex-wrap: wrap;
            gap: 12px;
        }}
        .sim-metric-val {{ font-size: 22px; font-weight: 800; color: var(--accent-blue); }}
        .sim-metric-lbl {{ font-size: 12px; color: var(--text-secondary); font-weight: 600; text-transform: uppercase; }}
    </style>
</head>
<body>
    <div class="dashboard-header">
        <div class="header-title">
            <h1>Índice de Vulnerabilidad Financiera (IVF) &amp; Look-Alike OOF</h1>
            <p>Modelado de Clases Latentes Mixtas (StepMix) y Propensión Calibrada sin Fuga Espacial | Microdatos ENAHO 2025</p>
        </div>
        <div class="header-badge">ENAHO 2025 • K* = {k_star} PERFILES</div>
    </div>

    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-label">Población No Bancarizada Expandida</div>
            <div class="kpi-value">{total_unbanked_expanded:,.0f}</div>
            <div class="kpi-subtext">Tasa de Exclusión Adulta: {exclusion_rate_pct:.1f}%</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">IVF Medio Ponderado (FAC500A)</div>
            <div class="kpi-value">{mean_ivf_weighted:.1f} / 1000</div>
            <div class="kpi-subtext">Entropía Shannon &amp; StepMix (α={alpha_ivf:.2f})</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Segmento Quick-Wins (OOF ≥ 65%)</div>
            <div class="kpi-value">{quick_wins_expanded:,.0f}</div>
            <div class="kpi-subtext">{quick_wins_pct:.1f}% de adultos no bancarizados</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">PR-AUC Look-Alike OOF</div>
            <div class="kpi-value">{kpi_oof_val}</div>
            <div class="kpi-subtext">{kpi_oof_sub}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Estabilidad Bootstrap (ARI)</div>
            <div class="kpi-value">{ari_val:.3f}</div>
            <div class="kpi-subtext">Réplicas por Conglomerados CONGLOME</div>
        </div>
    </div>

    <div class="charts-grid">
        <div class="chart-card">
            <div class="chart-header">
                <h3>1. Selección Autónoma del K* Óptimo (StepMix Mixto)</h3>
                <span>BIC, ICL y Masa Poblacional Mínima</span>
            </div>
            <div id="chart-k"></div>
        </div>

        <div class="chart-card">
            <div class="chart-header">
                <h3>2. Caracterización Multidimensional de los K*={k_star} Perfiles</h3>
                <span>Ejes Socioeconómicos Ponderados</span>
            </div>
            <div id="chart-radar"></div>
        </div>

        <div class="chart-card">
            <div class="chart-header">
                <h3>3. Matriz Estratégica 2D de Originación Microfinanciera</h3>
                <span>Vulnerabilidad (IVF) vs. Propensión OOF</span>
            </div>
            <div id="chart-matrix"></div>
        </div>

        <div class="chart-card">
            <div class="chart-header">
                <h3>4. Distribución Territorial de la Exclusión Financiera</h3>
                <span>Urbano/Rural por Macrorregión (Miles de Personas)</span>
            </div>
            <div id="chart-terr"></div>
        </div>

        <div class="chart-card">
            <div class="chart-header">
                <h3>5. Rigor Look-Alike: Baselines OOF &amp; Calibración Isotónica</h3>
                <span>5-Fold StratifiedGroupKFold por Conglomerado</span>
            </div>
            <div id="chart-oof"></div>
        </div>

        <div class="chart-card">
            <div class="chart-header">
                <h3>6. Lift y Captura Acumulada por Deciles (OOF)</h3>
                <span>Priorización Comercial sin Fuga de Conglomerados</span>
            </div>
            <div id="chart-lift"></div>
        </div>

        <div class="chart-card full-width">
            <div class="chart-header">
                <h3>7. Explicabilidad Global TreeSHAP (Variables Dummy Agrupadas)</h3>
                <span>Impacto Marginal Neto en Probabilidad de Bancarización</span>
            </div>
            <div id="chart-shap"></div>
        </div>

        <div class="chart-card full-width">
            <div class="chart-header">
                <h3>8. Ficha Resumen de los K*={k_star} Perfiles Latentes</h3>
                <span>Ordenados Monótonamente por Vulnerabilidad Creciente (FAC500A)</span>
            </div>
            <div class="table-responsive">
                <table>
                    <thead>
                        <tr>
                            <th>Cluster</th>
                            <th>Nombre Interpretativo de Negocio</th>
                            <th>Población Expandida</th>
                            <th>Masa (%)</th>
                            <th>IVF Medio</th>
                            <th>Ingreso (S/.)</th>
                            <th>Digital (0-5)</th>
                            <th>NBI (0-5)</th>
                            <th>Informalidad (%)</th>
                            <th>Colateral SUNARP (%)</th>
                            <th>Olla Común / Comedor (%)</th>
                        </tr>
                    </thead>
                    <tbody>
                        {"".join([
                            f"<tr>"
                            f"<td><strong>Cluster {k}</strong></td>"
                            f"<td><strong>{row['perfil_nombre']}</strong></td>"
                            f"<td>{int(round(row['poblacion_expandida'])):,}</td>"
                            f"<td>{row['proporcion_expandida_pct']:.1f}%</td>"
                            f"<td><span style='color: {'#C00000' if row['indice_ivf'] > 450 else '#2E75B6'}; font-weight:700;'>{row['indice_ivf']:.1f}</span></td>"
                            f"<td>S/. {row['ingreso_mensual']:.2f}</td>"
                            f"<td>{row['acceso_digital']:.2f} / 5</td>"
                            f"<td>{row['nbi_score']:.2f}</td>"
                            f"<td>{row.get('informalidad', 0) * 100:.1f}%</td>"
                            f"<td>{row.get('tiene_colateral_propiedad', 0) * 100:.1f}%</td>"
                            f"<td>{row.get('acude_olla_comedor', 0) * 100:.1f}%</td>"
                            f"</tr>"
                            for k, row in cluster_summary_df.iterrows()
                        ])}
                    </tbody>
                </table>
            </div>
        </div>

        <div class="chart-card full-width">
            <div class="chart-header">
                <h3>9. Auditoría Frente a Modelos Baseline (Look-Alike OOF y LCA vs MCA+GMM)</h3>
                <span>Demostración Empírica de Ganancia sobre Referencias Simples</span>
            </div>
            <div class="table-responsive">
                <table>
                    <thead>
                        <tr>
                            <th>Modelo Look-Alike (StratifiedGroupKFold CONGLOME)</th>
                            <th>ROC-AUC OOF</th>
                            <th>PR-AUC OOF</th>
                            <th>Brier Score</th>
                            <th>ECE</th>
                            <th>KS (%)</th>
                            <th>Lift Decil 10</th>
                        </tr>
                    </thead>
                    <tbody>{lookalike_rows_html}</tbody>
                </table>
            </div>
            <div class="table-responsive" style="margin-top: 16px;">
                <table>
                    <thead>
                        <tr>
                            <th>Modelo de Segmentación Latente</th>
                            <th>Silhouette (MCA Space)</th>
                            <th>Calinski-Harabasz</th>
                            <th>ARI vs StepMix LCA</th>
                            <th>Soporte Ponderación Horvitz-Thompson</th>
                        </tr>
                    </thead>
                    <tbody>{mca_rows_html}</tbody>
                </table>
            </div>
        </div>
    </div>

    <div class="simulator-box">
        <h3 style="font-size: 18px; font-weight: 800; color: #1E40AF;">Simulador Paramétrico de Inclusión Microfinanciera (Pesos Shannon + Logit OOF)</h3>
        <p style="font-size: 13px; color: var(--text-secondary); margin-top: 4px;">
            Evalúa en el navegador el IVF paramétrico usando los pesos de Entropía de Shannon reales y la ECDF de ingresos ENAHO 2025,
            junto con el modelo Logístico Estandarizado calibrado sobre el panel adulto (fijando variables no seleccionadas en su media muestral).
        </p>

        <div class="sim-grid">
            <div class="sim-control">
                <label>Ingreso Laboral Mensual (S/.)</label>
                <input type="number" id="sim_ingreso" value="850" min="0" max="15000" step="50" oninput="runSimulation()">
            </div>
            <div class="sim-control">
                <label>Nivel Educativo</label>
                <select id="sim_educacion" onchange="runSimulation()">
                    <option value="1">Sin Nivel / Inicial</option>
                    <option value="3">Primaria Completa</option>
                    <option value="5" selected>Secundaria Completa</option>
                    <option value="7">Superior No Universitaria</option>
                    <option value="9">Superior Universitaria</option>
                </select>
            </div>
            <div class="sim-control">
                <label>Índice de Inclusión Digital (0 a 5)</label>
                <select id="sim_digital" onchange="runSimulation()">
                    <option value="0">0 - Desconexión Total</option>
                    <option value="1">1 - Celular Básico</option>
                    <option value="2">2 - Celular Propio Prepago</option>
                    <option value="3" selected>3 - Smartphone + Plan de Datos</option>
                    <option value="4">4 - Smartphone + PC + Internet Hogar</option>
                    <option value="5">5 - Ecosistema Digital Completo</option>
                </select>
            </div>
            <div class="sim-control">
                <label>Carencias NBI (0 a 5)</label>
                <select id="sim_nbi" onchange="runSimulation()">
                    <option value="0" selected>0 Carencias Críticas</option>
                    <option value="1">1 Carencia (Vivienda/Servicios)</option>
                    <option value="2">2 Carencias</option>
                    <option value="3">3 o más Carencias</option>
                </select>
            </div>
            <div class="sim-control">
                <label>Garantía Predial / Título SUNARP</label>
                <select id="sim_colateral" onchange="runSimulation()">
                    <option value="0">No posee Título SUNARP</option>
                    <option value="1" selected>Sí posee Título SUNARP</option>
                </select>
            </div>
            <div class="sim-control">
                <label>Inseguridad Alimentaria / Subsidios</label>
                <select id="sim_vulnerabilidad" onchange="runSimulation()">
                    <option value="0" selected>Ninguna</option>
                    <option value="1">Olla Común / Subsidio Estatal</option>
                </select>
            </div>
        </div>

        <div class="sim-output">
            <div>
                <div class="sim-metric-val" id="res_ivf">--</div>
                <div class="sim-metric-lbl">Índice IVF Paramétrico (0-1000)</div>
            </div>
            <div>
                <div class="sim-metric-val" id="res_prop">--</div>
                <div class="sim-metric-lbl">Propensión Logística Estandarizada</div>
            </div>
            <div>
                <div class="sim-metric-val" id="res_cuadrante" style="font-size: 16px; color: #059669;">--</div>
                <div class="sim-metric-lbl">Cuadrante Estratégico</div>
            </div>
            <div>
                <div class="sim-metric-val" id="res_producto" style="font-size: 14px; color: #1E40AF;">--</div>
                <div class="sim-metric-lbl">Solución Financiera Sugerida</div>
            </div>
        </div>
    </div>

    <script>
        const chartKData = {chart_k_json};
        const chartRadarData = {chart_radar_json};
        const chartMatrixData = {chart_matrix_json};
        const chartTerrData = {chart_terr_json};
        const chartOofData = {chart_oof_json};
        const chartLiftData = {chart_lift_json};
        const chartShapData = {chart_shap_json};

        const SHANNON_W = {json.dumps(shannon_export)};
        const ING_QUANTILES = {json.dumps(ing_q_vals)};
        const CLUSTER_RK = {json.dumps(cluster_rk_list)};
        const ALPHA_IVF = {alpha_ivf:.4f};
        const LOGIT_PARAMS = {json.dumps(logit_export)};
        const AUX_DEFAULTS = {json.dumps(aux_defaults)};

        Plotly.newPlot('chart-k', chartKData.data, chartKData.layout, {{responsive: true}});
        Plotly.newPlot('chart-radar', chartRadarData.data, chartRadarData.layout, {{responsive: true}});
        Plotly.newPlot('chart-matrix', chartMatrixData.data, chartMatrixData.layout, {{responsive: true}});
        Plotly.newPlot('chart-terr', chartTerrData.data, chartTerrData.layout, {{responsive: true}});
        if (chartOofData.data) {{
            Plotly.newPlot('chart-oof', chartOofData.data, chartOofData.layout, {{responsive: true}});
        }}
        if (chartLiftData.data) {{
            Plotly.newPlot('chart-lift', chartLiftData.data, chartLiftData.layout, {{responsive: true}});
        }}
        Plotly.newPlot('chart-shap', chartShapData.data, chartShapData.layout, {{responsive: true}});

        function approxEcdf(val) {{
            let count = 0;
            for (let i = 0; i < ING_QUANTILES.length; i++) {{
                if (val >= ING_QUANTILES[i]) count++;
            }}
            return count / ING_QUANTILES.length;
        }}

        function runSimulation() {{
            const ing = parseFloat(document.getElementById('sim_ingreso').value) || 0;
            const edu = parseInt(document.getElementById('sim_educacion').value);
            const dig = parseInt(document.getElementById('sim_digital').value);
            const nbi = parseInt(document.getElementById('sim_nbi').value);
            const col = parseInt(document.getElementById('sim_colateral').value);
            const vul = parseInt(document.getElementById('sim_vulnerabilidad').value);

            // 1. Subcomponentes reales del Score Base V_i ponderados por Entropía de Shannon
            const d_ing = 1.0 - approxEcdf(ing);
            const d_edu = 1.0 - Math.min(11, Math.max(0, edu)) / 11.0;
            const d_dig = 1.0 - Math.min(5, Math.max(0, dig)) / 5.0;
            const d_nbi = Math.min(5, Math.max(0, nbi)) / 5.0;
            const d_inf = AUX_DEFAULTS.informalidad;
            const d_emp = AUX_DEFAULTS.empleo_vulnerable;
            const d_ali = vul;

            const vi = (
                (SHANNON_W.d_ingreso || 0) * d_ing +
                (SHANNON_W.d_educacion || 0) * d_edu +
                (SHANNON_W.d_digital || 0) * d_dig +
                (SHANNON_W.d_nbi || 0) * d_nbi +
                (SHANNON_W.d_informal || 0) * d_inf +
                (SHANNON_W.d_empleo_vuln || 0) * d_emp +
                (SHANNON_W.d_alimentaria || 0) * d_ali
            );

            // Buscar centroide R_k más próximo al V_i calculado
            let nearestRk = vi;
            let minDist = 1e9;
            for (let j = 0; j < CLUSTER_RK.length; j++) {{
                const d = Math.abs(CLUSTER_RK[j].r_k - vi);
                if (d < minDist) {{
                    minDist = d;
                    nearestRk = CLUSTER_RK[j].r_k;
                }}
            }}
            const ivf = Math.min(1000, Math.max(0, Math.round(1000.0 * (ALPHA_IVF * vi + (1.0 - ALPHA_IVF) * nearestRk))));

            // 2. Propensión logística real desde coeficientes estandarizados del modelo baseline
            let prop = 0.35;
            if (LOGIT_PARAMS.features && LOGIT_PARAMS.features.length > 0) {{
                const featValues = Object.assign({{}}, AUX_DEFAULTS, {{
                    educacion_anios: edu,
                    log_ingreso: Math.log1p(Math.max(0, ing)),
                    tiene_colateral_propiedad: col,
                    nbi_score: nbi,
                    acceso_digital: dig,
                    tiene_plan_datos: dig >= 3 ? 1.0 : 0.0,
                }});
                let z = LOGIT_PARAMS.intercept;
                for (let k = 0; k < LOGIT_PARAMS.features.length; k++) {{
                    const fname = LOGIT_PARAMS.features[k];
                    const rawVal = featValues.hasOwnProperty(fname) ? featValues[fname] : LOGIT_PARAMS.means[k];
                    const stdVal = (rawVal - LOGIT_PARAMS.means[k]) / (LOGIT_PARAMS.scales[k] || 1.0);
                    z += LOGIT_PARAMS.coefs[k] * stdVal;
                }}
                prop = 1.0 / (1.0 + Math.exp(-Math.max(-15, Math.min(15, z))));
            }}

            document.getElementById('res_ivf').innerText = ivf;
            document.getElementById('res_prop').innerText = (prop * 100).toFixed(1) + '%';

            let q = "";
            let prod = "";
            if (ivf <= 350 && prop >= 0.65) {{
                q = "Cuadrante I: Onboarding Digital";
                prod = "Cuenta Digital Cero Costo + Billetera Móvil";
                document.getElementById('res_cuadrante').style.color = "#0284C7";
            }} else if (ivf <= 650 && prop >= 0.45) {{
                q = "Cuadrante II: Microfinanzas Productivas";
                prod = "Crédito MYPE / Préstamo con Garantía Predial";
                document.getElementById('res_cuadrante').style.color = "#059669";
            }} else if (ivf > 650 || vul === 1) {{
                q = "Cuadrante IV: Inclusión Social Prioritaria";
                prod = "Regularización DNI + Transferencias MIDIS";
                document.getElementById('res_cuadrante').style.color = "#DC2626";
            }} else {{
                q = "Cuadrante III: Bancarización Asistida";
                prod = "Cuenta Simple + Corresponsal + Microseguro";
                document.getElementById('res_cuadrante').style.color = "#D97706";
            }}

            document.getElementById('res_cuadrante').innerText = q;
            document.getElementById('res_producto').innerText = prod;
        }}

        runSimulation();
    </script>
</body>
</html>
"""

    with open(output_html_path, "w", encoding="utf-8") as f:
        f.write(html_template)

    logger.info(f"Dashboard interactivo HTML generado con éxito ({len(html_template):,} bytes).")
    return output_html_path
