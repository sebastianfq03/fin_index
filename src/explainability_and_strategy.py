"""
================================================================================
MÓDULO: src/explainability_and_strategy.py
ETAPA 6: EXPLICABILIDAD TREESHAP AGRUPADA (POST-SUMA) + MATRIZ 2D + FIGURAS 300 DPI
================================================================================
Correcciones implementadas:
1. Suma algebraica previa por filas de las columnas one-hot `dominio_macro_*`
   ANTES de calcular `np.mean(np.abs(...))` para garantizar valores de Shapley
   agrupados exactos.
2. Generación de 7 figuras a 300 DPI incluyendo Calibración & Decil Lift del
   modelo Look-Alike y Comparativa frente a Baselines (Dummy, Logit, MCA+GMM).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap

from src.utils_labels import get_business_label

logger = logging.getLogger(__name__)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["figure.dpi"] = 300
plt.rcParams["axes.titlesize"] = 11
plt.rcParams["axes.labelsize"] = 9.5
plt.rcParams["xtick.labelsize"] = 8.5
plt.rcParams["ytick.labelsize"] = 8.5


def assign_strategic_quadrants(
    df_unbanked: pd.DataFrame,
    config: Dict[str, Any]
) -> pd.DataFrame:
    """Clasifica a los no bancarizados en 4 cuadrantes estratégicos 2D."""
    logger.info("Asignando Cuadrantes de Inclusión Microfinanciera 2D...")
    df = df_unbanked.copy()

    ivf_low = config["strategic_matrix"]["ivf_thresholds"]["low"]
    ivf_high = config["strategic_matrix"]["ivf_thresholds"]["high"]
    prop_low = config["strategic_matrix"]["propensity_thresholds"]["low"]
    prop_high = config["strategic_matrix"]["propensity_thresholds"]["high"]

    ivf = df["indice_ivf"].values
    prop = df["propensity_score"].values

    cuadrantes, estrategias, productos, canales = [], [], [], []
    for i in range(len(df)):
        ivf_i = ivf[i]
        prop_i = prop[i]
        if ivf_i <= ivf_high and prop_i >= prop_low:
            if prop_i >= prop_high and ivf_i <= ivf_low:
                q = "Cuadrante I: Onboarding Digital Inmediato"
                e = "Inclusión Financiera Digital Autogestionada (Quick-Wins)"
                p = "Cuenta Digital Cero Costo + Billetera Móvil + Tarjeta Virtual"
                c = "App Móvil / Billetera Digital (Yape/Plin/Banca Móvil)"
            else:
                q = "Cuadrante II: Microfinanzas Productivas"
                e = "Financiamiento MYPE y Bancarización con Garantía"
                p = "Crédito Capital de Trabajo MYPE / Préstamo con Garantía Predial"
                c = "Agencia Express / Oficial de Microfinanzas en Terreno"
        elif ivf_i > ivf_high and prop_i < prop_high:
            if ivf_i >= 550 or df.iloc[i].get("acude_olla_comedor", 0) == 1 or df.iloc[i].get("sin_dni_barrera", 0) == 1:
                q = "Cuadrante IV: Inclusión Social Prioritaria"
                e = "Protección Social, Identidad KYC y Subsidios de Alivio"
                p = "Regularización de DNI + Canalización de Transferencias (JUNTOS/Pensión 65)"
                c = "Módulos Itinerantes MIDIS/RENIEC / Banco de la Nación"
            else:
                q = "Cuadrante III: Bancarización Asistida por Agentes"
                e = "Educación Financiera Básica y Acompañamiento Físico"
                p = "Cuenta Básica de Ahorros + Microseguro de Salud + Microahorro Programado"
                c = "Agentes Corresponsales No Bancarios (Bodegas / Farmacias)"
        else:
            if prop_i >= 0.50:
                q = "Cuadrante II: Microfinanzas Productivas"
                e = "Fortalecimiento Productivo y Digitalización de Flujos"
                p = "Línea de Crédito Productivo + Cobro con QR"
                c = "Oficial de Crédito MYPE / Corresponsal"
            else:
                q = "Cuadrante III: Bancarización Asistida por Agentes"
                e = "Acceso Gradual con Microahorro Protegido"
                p = "Cuenta Simple + Microseguro Familiar"
                c = "Agente Corresponsal / Ventanilla"

        cuadrantes.append(q)
        estrategias.append(e)
        productos.append(p)
        canales.append(c)

    df["cuadrante_estrategico"] = cuadrantes
    df["estrategia_recomendada"] = estrategias
    df["producto_recomendado"] = productos
    df["canal_prioritario"] = canales

    weight_col = config["data_specs"]["weight_col"]
    weights = df[weight_col].values
    total_w = weights.sum()
    for q_name in sorted(df["cuadrante_estrategico"].unique()):
        mask = (df["cuadrante_estrategico"] == q_name)
        w_sub = weights[mask].sum()
        ivf_m = np.average(df.loc[mask, "indice_ivf"], weights=weights[mask])
        prop_m = np.average(df.loc[mask, "propensity_score"], weights=weights[mask])
        logger.info(f"{q_name} | Pob: {int(w_sub):,} ({(w_sub/total_w)*100:.1f}%) | IVF: {ivf_m:.1f} | Prop: {prop_m*100:.1f}%")

    return df


def compute_shap_explanations(
    base_model: Any,
    df_sample: pd.DataFrame,
    features: List[str]
) -> Tuple[np.ndarray, pd.DataFrame]:
    """
    Calcula TreeSHAP sobre CatBoost sumando algebraicamente columnas one-hot
    (`dominio_macro_*`) ANTES de promediar valores absolutos.
    """
    if all(col in df_sample.columns for col in features):
        X_sample = df_sample[features].copy()
    else:
        from src.lookalike_propensity_model import prepare_lookalike_matrices
        X_sample, _ = prepare_lookalike_matrices(df_sample, feature_cols=features)

    if len(X_sample) > 2500:
        X_sample = X_sample.sample(n=2500, random_state=42)

    explainer = shap.TreeExplainer(base_model)
    shap_values = explainer.shap_values(X_sample)
    if isinstance(shap_values, list):
        shap_mat = np.asarray(shap_values[1], dtype=float)
    elif np.ndim(shap_values) == 3:
        shap_mat = np.asarray(shap_values[:, :, 1], dtype=float)
    else:
        shap_mat = np.asarray(shap_values, dtype=float)

    # Agrupación algebraica correcta de dummies de macrorregión antes del |.|
    dom_indices = [i for i, f in enumerate(features) if f.startswith("dominio_macro_")]
    records = []
    for i, feat in enumerate(features):
        if i in dom_indices:
            continue
        records.append({
            "Variable_Original": feat,
            "Variable_Negocio": get_business_label(feat),
            "Importancia_Media_SHAP": float(np.mean(np.abs(shap_mat[:, i]))),
        })

    if dom_indices:
        dom_sum_per_row = shap_mat[:, dom_indices].sum(axis=1)
        records.append({
            "Variable_Original": "dominio_macro",
            "Variable_Negocio": get_business_label("dominio_macro"),
            "Importancia_Media_SHAP": float(np.mean(np.abs(dom_sum_per_row))),
        })

    shap_importance_df = pd.DataFrame(records).sort_values(
        by="Importancia_Media_SHAP", ascending=False
    ).reset_index(drop=True)
    shap_importance_df["Impacto_Relativo_pct"] = (
        (shap_importance_df["Importancia_Media_SHAP"] / shap_importance_df["Importancia_Media_SHAP"].sum()) * 100.0
    ).round(2)

    return shap_mat, shap_importance_df


def generate_research_figures(
    df_unbanked: pd.DataFrame,
    metrics_grid_df: pd.DataFrame,
    shap_importance_df: pd.DataFrame,
    bootstrap_data: Dict[str, Any],
    cluster_summary_df: pd.DataFrame,
    figures_dir: str,
    lookalike_comp_df: Optional[pd.DataFrame] = None,
    calibration_df: Optional[pd.DataFrame] = None,
    decile_lift_df: Optional[pd.DataFrame] = None,
    mca_comp_df: Optional[pd.DataFrame] = None,
) -> Dict[str, str]:
    """Genera 7 figuras editoriales a 300 DPI en reports/figures/."""
    os.makedirs(figures_dir, exist_ok=True)
    generated_paths: Dict[str, str] = {}

    # FIGURA 1: K* BIC vs ICL + Masa Mínima
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    K_vals = metrics_grid_df["K"]
    ax1.plot(K_vals, metrics_grid_df["BIC"] / 1000, "o--", color="#2B5B84", label="BIC (/ 10³)", linewidth=1.8)
    ax1.plot(K_vals, metrics_grid_df["ICL"] / 1000, "s-", color="#7A121D", label="ICL (/ 10³)", linewidth=2.2)
    ax1.set_xlabel("Número de Clases Latentes (K)", fontweight="bold")
    ax1.set_ylabel("Criterio de Información (× 1,000)", fontweight="bold")
    ax1.set_title("Protocolo Multicriterio: BIC vs. ICL (StepMix)", fontsize=10.5, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(frameon=True)

    ax2.plot(K_vals, metrics_grid_df["Masa_Minima_pct"], "d-", color="#2B5B84", label="Masa Poblacional Mínima (%)", linewidth=2.0)
    ax2.axhline(5.0, color="#7A121D", linestyle="--", linewidth=1.5, label="Umbral Mínimo (5%)")
    ax2.set_xlabel("Número de Clases Latentes (K)", fontweight="bold")
    ax2.set_ylabel("Masa Poblacional Mínima (%)", fontweight="bold")
    ax2.set_title("Restricción de Masa Mínima Expandida (FAC500A)", fontsize=10.5, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(frameon=True)
    plt.tight_layout()
    p1 = os.path.join(figures_dir, "fig_k_selection.png")
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    generated_paths["k_selection"] = p1

    # FIGURA 2: Distribución IVF por Perfil
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    palette = ["#2B5B84", "#B45309", "#15803D", "#7A121D", "#6D28D9"]
    for idx, (k_val, row) in enumerate(cluster_summary_df.iterrows()):
        sub_df = df_unbanked[df_unbanked["cluster_lca"] == k_val]
        if len(sub_df) > 10:
            sns.kdeplot(
                sub_df["indice_ivf"], ax=ax, color=palette[idx % len(palette)],
                fill=True, alpha=0.22, linewidth=2.0,
                label=f"Perfil {k_val}: {row['perfil_nombre']} (IVF={row['indice_ivf']:.0f})"
            )
    ax.set_title("Distribución Continua del Índice de Vulnerabilidad Financiera (IVF 0–1000)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Índice de Vulnerabilidad Financiera (IVF)", fontweight="bold")
    ax.set_ylabel("Densidad Empírica", fontweight="bold")
    ax.set_xlim(0, 1000)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(frameon=True, loc="upper left", fontsize=8)
    plt.tight_layout()
    p2 = os.path.join(figures_dir, "fig_ivf_distribution.png")
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    generated_paths["ivf_distribution"] = p2

    # FIGURA 3: Matriz Estratégica 2D
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    sample_vis = df_unbanked.sample(n=min(3000, len(df_unbanked)), random_state=42)
    q_colors = {
        "Cuadrante I: Onboarding Digital Inmediato": "#2B5B84",
        "Cuadrante II: Microfinanzas Productivas": "#15803D",
        "Cuadrante III: Bancarización Asistida por Agentes": "#B45309",
        "Cuadrante IV: Inclusión Social Prioritaria": "#7A121D"
    }
    for q_name, c_color in q_colors.items():
        q_sub = sample_vis[sample_vis["cuadrante_estrategico"] == q_name]
        if not q_sub.empty:
            ax.scatter(
                q_sub["indice_ivf"], q_sub["propensity_score"] * 100,
                color=c_color, alpha=0.58, s=18, label=q_name
            )
    ax.axvline(350, color="gray", linestyle="--", linewidth=1.1, alpha=0.7)
    ax.axvline(650, color="gray", linestyle="--", linewidth=1.1, alpha=0.7)
    ax.axhline(50, color="gray", linestyle="--", linewidth=1.1, alpha=0.7)
    ax.set_xlabel("Índice de Vulnerabilidad Financiera (IVF 0–1000)", fontweight="bold")
    ax.set_ylabel("Propensión Look-Alike OOF (%)", fontweight="bold")
    ax.set_title("Matriz de Originación Microfinanciera 2D (Vulnerabilidad vs. Propensión)", fontsize=10.5, fontweight="bold")
    ax.set_xlim(100, 900)
    ax.set_ylim(0, 100)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(frameon=True, loc="upper right", fontsize=8)
    plt.tight_layout()
    p3 = os.path.join(figures_dir, "fig_strategic_matrix_2d.png")
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    generated_paths["strategic_matrix"] = p3

    # FIGURA 4: SHAP Agrupado
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    top_shap = shap_importance_df.head(10).sort_values(by="Importancia_Media_SHAP", ascending=True)
    bars = ax.barh(top_shap["Variable_Negocio"], top_shap["Importancia_Media_SHAP"], color="#2B5B84", height=0.65)
    ax.set_xlabel("Impacto Medio Absoluto |TreeSHAP| (Dominio Agrupado Pre-Abs)", fontweight="bold")
    ax.set_title("Top 10 Determinantes de Bancarización (Valores Shapley Agrupados)", fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6, axis="x")
    max_s = float(top_shap["Importancia_Media_SHAP"].max()) if not top_shap.empty else 1.0
    ax.set_xlim(0, max_s * 1.18)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + max_s * 0.015, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=8.5, fontweight="bold")
    plt.tight_layout()
    p4 = os.path.join(figures_dir, "fig_shap_importance.png")
    fig.savefig(p4, dpi=300)
    plt.close(fig)
    generated_paths["shap_importance"] = p4

    # FIGURA 5: Bootstrap por Conglomerados
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))
    sns.histplot(bootstrap_data["b_mean_ivf"], kde=True, ax=ax1, color="#2B5B84", bins=18)
    ax1.set_title("Distribución Bootstrap del IVF Medio (CONGLOME)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("IVF Medio Poblacional Ponderado", fontweight="bold")
    ax1.set_ylabel("Frecuencia Réplicas", fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.6)

    sns.histplot(bootstrap_data["b_ari_scores"], kde=True, ax=ax2, color="#15803D", bins=18)
    ax2.set_title("Estabilidad de Perfiles (Adjusted Rand Index)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Índice de Rand Ajustado (ARI)", fontweight="bold")
    ax2.set_ylabel("Frecuencia Réplicas", fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    p5 = os.path.join(figures_dir, "fig_bootstrap_validation.png")
    fig.savefig(p5, dpi=300)
    plt.close(fig)
    generated_paths["bootstrap_validation"] = p5

    # FIGURA 6: Calibración Isotónica OOF y Lift por Deciles
    if calibration_df is not None and decile_lift_df is not None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.3))
        ax1.plot([0, 1], [0, 1], "k--", lw=1.2, label="Calibración perfecta (y = x)")
        ax1.plot(calibration_df["Crudo_Prob_Pred"], calibration_df["Crudo_Freq_Real"], "o--", color="#6B7280", label="CatBoost Crudo (OOF)")
        ax1.plot(calibration_df["Calibrado_Prob_Pred"], calibration_df["Calibrado_Freq_Real"], "s-", color="#7A121D", lw=2.2, label="Isotónica FrozenEstimator (OOF)")
        ax1.set_xlabel("Probabilidad Media Predicha (Cuantiles OOF)", fontweight="bold")
        ax1.set_ylabel("Frecuencia Observada Ponderada", fontweight="bold")
        ax1.set_title("Diagrama de Confiabilidad Out-of-Fold (CONGLOME)", fontsize=10.5, fontweight="bold")
        ax1.legend(fontsize=8)

        dec_sorted = decile_lift_df.sort_values("Decil", ascending=True)
        ax2.bar([f"D{int(d)}" for d in dec_sorted["Decil"]], dec_sorted["Tasa_Bancarizacion_pct"], color="#2B5B84", width=0.62)
        ax2.set_ylabel("Tasa Real Bancarización (%)", fontweight="bold", color="#2B5B84")
        ax2b = ax2.twinx()
        ax2b.plot([f"D{int(d)}" for d in dec_sorted["Decil"]], dec_sorted["Lift_Decil"], "o-", color="#7A121D", lw=2.0, label="Lift Decil")
        ax2b.axhline(1.0, color="#7A121D", ls="--", lw=1.0)
        ax2b.set_ylabel("Lift vs. Media Nacional (x)", fontweight="bold", color="#7A121D")
        ax2.set_title("Poder Discriminante y Lift por Decil OOF", fontsize=10.5, fontweight="bold")
        plt.tight_layout()
        p6 = os.path.join(figures_dir, "fig_lookalike_calibration_lift.png")
        fig.savefig(p6, dpi=300)
        plt.close(fig)
        generated_paths["calibration_lift"] = p6

    # FIGURA 7: Benchmark Supervisado vs Baselines & Segmentación MCA+GMM
    if lookalike_comp_df is not None and mca_comp_df is not None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
        y_p = np.arange(len(lookalike_comp_df))
        h = 0.36
        ax1.barh(y_p - h / 2, lookalike_comp_df["PR_AUC_OOF"], height=h, color="#7A121D", label="PR-AUC (OOF)")
        ax1.barh(y_p + h / 2, lookalike_comp_df["ROC_AUC_OOF"], height=h, color="#2B5B84", label="ROC-AUC (OOF)")
        ax1.set_yticks(y_p)
        ax1.set_yticklabels(lookalike_comp_df["Modelo"], fontsize=8)
        ax1.invert_yaxis()
        ax1.set_xlim(0, 1.05)
        for i, (pr_v, roc_v) in enumerate(zip(lookalike_comp_df["PR_AUC_OOF"], lookalike_comp_df["ROC_AUC_OOF"])):
            ax1.text(pr_v + 0.01, i - h / 2, f"{pr_v:.3f}", va="center", fontsize=7.8)
            ax1.text(roc_v + 0.01, i + h / 2, f"{roc_v:.3f}", va="center", fontsize=7.8)
        ax1.set_title("Benchmark Supervisado Look-Alike vs Baselines", fontsize=10.2, fontweight="bold")
        ax1.legend(fontsize=8, loc="lower right")

        m_names = [s.split(":")[0] + "\n" + s.split(":")[1].strip().split("(")[0].strip() for s in mca_comp_df["Modelo_Segmentacion"]]
        b_sil = ax2.bar(m_names, mca_comp_df["Silhouette_MCA"], color=["#6B7280", "#7A121D"], width=0.45)
        for b, ch_v in zip(b_sil, mca_comp_df["Calinski_Harabasz"]):
            val = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, val + 0.01, f"Sil={val:.3f}\nCH={ch_v:.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax2.set_ylim(0, max(float(mca_comp_df["Silhouette_MCA"].max()) * 1.45, 0.45))
        ax2.set_ylabel("Índice Silhouette (Subespacio MCA)", fontweight="bold")
        ax2.set_title("Baseline Clásico (MCA+GMM) vs StepMix LCA", fontsize=10.2, fontweight="bold")
        plt.tight_layout()
        p7 = os.path.join(figures_dir, "fig_lca_vs_mca_baseline.png")
        fig.savefig(p7, dpi=300)
        plt.close(fig)
        generated_paths["baselines_comparison"] = p7

    logger.info(f"{len(generated_paths)} Figuras de investigación generadas a 300 DPI en {figures_dir}.")
    return generated_paths
