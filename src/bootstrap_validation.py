"""
================================================================================
MÓDULO: src/bootstrap_validation.py
ETAPA 5: BOOTSTRAP COMPLEJO POR CONGLOMERADOS Y ALINEACIÓN HÚNGARA
================================================================================
Usa exactamente el mismo constructor mixto StepMix y el mismo orden canónico de
perfiles latentes (`sorted_cluster_order`, de menor a mayor IVF) que el modelo
principal para garantizar 100% de coherencia entre resumen_perfiles_k_star.csv y
validacion_bootstrap_resumen.csv.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score
from stepmix.stepmix import StepMix

from src.lca_vulnerability_model import prepare_lca_feature_matrices

logger = logging.getLogger(__name__)


def run_complex_cluster_bootstrap(
    df_unbanked: pd.DataFrame,
    best_model: StepMix,
    k_star: int,
    cat_cols: List[str],
    cont_cols: List[str],
    config: Dict[str, Any],
    n_replicates: int = 200,
    sorted_cluster_order: Optional[np.ndarray] = None,
    cont_stats: Optional[Tuple[float, float]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Ejecuta Bootstrap por Conglomerados (CONGLOME) alineado con orden ascendente R_k
    y Algoritmo Húngaro de Kuhn (1955).
    """
    logger.info(f"=== BOOTSTRAP COMPLEJO POR CONGLOMERADOS (B = {n_replicates}) ===")
    seed = int(config["project"]["seed"])
    cluster_col = config["bootstrap"]["cluster_col"]
    weight_col = config["data_specs"]["weight_col"]
    alpha = float(config["lca_model"]["alpha_ivf"])
    ci_level = float(config["bootstrap"]["confidence_level"])

    rng = np.random.default_rng(seed)

    # Reutilizar exactamente el mismo diseño mixto StepMix del modelo campeón
    X_all, _, _, weights, measurement_structure, _ = prepare_lca_feature_matrices(
        df_unbanked, cont_stats=cont_stats, seed=seed
    )
    V_i = df_unbanked["score_vulnerabilidad_base"].values.astype(float)

    conglomes = df_unbanked[cluster_col].values
    unique_clusters = np.unique(conglomes)
    n_clusters = len(unique_clusters)
    # Mapeo seguro a posiciones enteras 0..N-1
    df_pos = df_unbanked.reset_index(drop=True)
    cluster_to_pos = df_pos.groupby(cluster_col).indices

    # Alinear probabilidades originales en orden ascendente R_k (igual que build_continuous_ivf)
    orig_probs_raw = best_model.predict_proba(X_all)
    if sorted_cluster_order is None:
        r_k = np.array([
            np.sum(weights * orig_probs_raw[:, k] * V_i) / (np.sum(weights * orig_probs_raw[:, k]) + 1e-12)
            for k in range(k_star)
        ])
        sorted_cluster_order = np.argsort(r_k)
    orig_probs_sorted = orig_probs_raw[:, sorted_cluster_order]
    orig_labels = np.argmax(orig_probs_sorted, axis=1)

    b_mean_ivf: List[float] = []
    b_ari_scores: List[float] = []
    b_rk: List[np.ndarray] = []
    b_masses: List[np.ndarray] = []

    for b in range(n_replicates):
        sampled_clusters = rng.choice(unique_clusters, size=n_clusters, replace=True)
        b_idx = np.concatenate([cluster_to_pos[c] for c in sampled_clusters])

        X_b = X_all[b_idx]
        w_b = weights[b_idx]
        V_b = V_i[b_idx]

        b_model = StepMix(
            n_components=k_star,
            measurement=measurement_structure,
            random_state=seed + b + 1,
            verbose=0,
            progress_bar=0,
            max_iter=100,
            n_init=1
        )
        try:
            b_model.fit(X_b, sample_weight=w_b)
        except Exception:
            continue

        gamma_b = b_model.predict_proba(X_b)
        gamma_b_on_orig = b_model.predict_proba(X_all)
        labels_b_on_orig = np.argmax(gamma_b_on_orig, axis=1)

        cost_matrix = np.zeros((k_star, k_star))
        for i in range(k_star):
            for j in range(k_star):
                cost_matrix[i, j] = -np.sum((orig_labels == i) & (labels_b_on_orig == j))

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        gamma_b_aligned = np.zeros_like(gamma_b)
        labels_b_orig_aligned = np.zeros_like(labels_b_on_orig)
        for orig_k, boot_k in zip(row_ind, col_ind):
            gamma_b_aligned[:, orig_k] = gamma_b[:, boot_k]
            labels_b_orig_aligned[labels_b_on_orig == boot_k] = orig_k

        b_ari_scores.append(float(adjusted_rand_score(orig_labels, labels_b_orig_aligned)))

        R_k_b = np.array([
            np.sum(w_b * gamma_b_aligned[:, k] * V_b) / (np.sum(w_b * gamma_b_aligned[:, k]) + 1e-12)
            for k in range(k_star)
        ])
        b_rk.append(R_k_b)

        mass_b = np.sum(gamma_b_aligned * w_b[:, None], axis=0) / np.sum(w_b)
        b_masses.append(mass_b)

        ivf_b = 1000.0 * (alpha * np.dot(gamma_b_aligned, R_k_b) + (1.0 - alpha) * V_b)
        b_mean_ivf.append(float(np.average(ivf_b, weights=w_b)))

    lower_pct = ((1.0 - ci_level) / 2.0) * 100.0
    upper_pct = (1.0 - (1.0 - ci_level) / 2.0) * 100.0

    res_rows = [
        {
            "Parametro": "IVF Medio Poblacional",
            "Media_Bootstrap": round(float(np.mean(b_mean_ivf)), 2),
            "Error_Estandar": round(float(np.std(b_mean_ivf)), 2),
            "IC_95_Inferior": round(float(np.percentile(b_mean_ivf, lower_pct)), 2),
            "IC_95_Superior": round(float(np.percentile(b_mean_ivf, upper_pct)), 2),
        },
        {
            "Parametro": "Índice de Rand Ajustado (ARI)",
            "Media_Bootstrap": round(float(np.mean(b_ari_scores)), 4),
            "Error_Estandar": round(float(np.std(b_ari_scores)), 4),
            "IC_95_Inferior": round(float(np.percentile(b_ari_scores, lower_pct)), 4),
            "IC_95_Superior": round(float(np.percentile(b_ari_scores, upper_pct)), 4),
        },
    ]

    b_rk_mat = np.array(b_rk)
    b_mass_mat = np.array(b_masses) * 100.0
    for k in range(k_star):
        res_rows.append({
            "Parametro": f"Vulnerabilidad Base Perfil R_{k}",
            "Media_Bootstrap": round(float(np.mean(b_rk_mat[:, k])), 4),
            "Error_Estandar": round(float(np.std(b_rk_mat[:, k])), 4),
            "IC_95_Inferior": round(float(np.percentile(b_rk_mat[:, k], lower_pct)), 4),
            "IC_95_Superior": round(float(np.percentile(b_rk_mat[:, k], upper_pct)), 4),
        })
        res_rows.append({
            "Parametro": f"Masa Poblacional Perfil {k} (%)",
            "Media_Bootstrap": round(float(np.mean(b_mass_mat[:, k])), 2),
            "Error_Estandar": round(float(np.std(b_mass_mat[:, k])), 2),
            "IC_95_Inferior": round(float(np.percentile(b_mass_mat[:, k], lower_pct)), 2),
            "IC_95_Superior": round(float(np.percentile(b_mass_mat[:, k], upper_pct)), 2),
        })

    bootstrap_summary_df = pd.DataFrame(res_rows)
    logger.info("Validación Bootstrap por Conglomerados:\n" + bootstrap_summary_df.to_string(index=False))

    return bootstrap_summary_df, {
        "b_mean_ivf": b_mean_ivf,
        "b_ari_scores": b_ari_scores,
        "b_rk": b_rk_mat,
        "b_masses": b_mass_mat,
    }
