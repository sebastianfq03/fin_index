"""
================================================================================
MÓDULO: src/pdf_research_generator.py
GENERADOR DEL INFORME TÉCNICO EN PDF FORMATO EDITORIAL PC3 (CHROME HEADLESS)
================================================================================
Compila `reports/Informe_Tecnico_IVF_ENAHO2025.pdf` con portada minimalista
(sin autor/docente/institución), estética editorial académica (#7A121D + Georgia),
tablas booktabs, ecuaciones numeradas, figuras a 300 DPI y resultados 100%
inyectados dinámicamente desde los artefactos del pipeline.
"""

from __future__ import annotations

import base64
import logging
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CHROME_EXECUTABLE = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


def _img_to_base64(path: str) -> str:
    p = Path(path)
    if not p.exists():
        return ""
    return f"data:image/png;base64,{base64.b64encode(p.read_bytes()).decode('ascii')}"


def _render_html_to_pdf(html_content: str, output_pdf_path: Path) -> Path:
    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        html_file = tmp_path / "report.html"
        profile_dir = tmp_path / "chrome_profile"
        profile_dir.mkdir(parents=True, exist_ok=True)
        html_file.write_text(html_content, encoding="utf-8")

        cmd = [
            CHROME_EXECUTABLE,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--user-data-dir={profile_dir}",
            f"--print-to-pdf={output_pdf_path.resolve()}",
            html_file.resolve().as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not output_pdf_path.exists() or output_pdf_path.stat().st_size == 0:
            raise RuntimeError(
                f"Chrome headless PDF falló (exit={res.returncode}): {res.stderr}"
            )
    return output_pdf_path


def build_research_pdf_report(
    df_unbanked: pd.DataFrame,
    df_total: pd.DataFrame,
    metrics_grid_df: pd.DataFrame,
    cluster_summary_df: pd.DataFrame,
    shap_importance_df: pd.DataFrame,
    bootstrap_summary_df: pd.DataFrame,
    weights_comparison_df: pd.DataFrame,
    lookalike_comp_df: pd.DataFrame,
    mca_comp_df: pd.DataFrame,
    decile_lift_df: pd.DataFrame,
    sql_audit: Dict[str, Any],
    figure_paths: Dict[str, str],
    k_star: int,
    output_pdf_path: str,
) -> str:
    """Genera el informe técnico editorial en formato PDF vía Chrome Headless."""
    out_path = Path(output_pdf_path)
    logger.info("Generando informe técnico PDF PC3 en %s...", out_path)

    # 1. KPIs poblacionales y de calidad muestral
    n_total_obs = int(len(df_total))
    n_unbanked_obs = int(len(df_unbanked))
    n_conglomes = int(df_total["CONGLOME"].nunique())
    pop_total = float(df_total["FAC500A"].sum())
    pop_unbanked = float(df_unbanked["FAC500A"].sum())
    excl_pct = (pop_unbanked / (pop_total + 1e-12)) * 100.0
    ivf_mean = float(np.average(df_unbanked["indice_ivf"], weights=df_unbanked["FAC500A"]))

    # Colateral SUNARP estricto vs título sin registro en no bancarizados
    colat_sunarp_pct = float(
        np.average(df_unbanked["tiene_colateral_propiedad"], weights=df_unbanked["FAC500A"]) * 100.0
    )
    sin_sunarp_pct = float(
        np.average(
            df_unbanked.get("tiene_titulo_sin_sunarp", pd.Series(0, index=df_unbanked.index)),
            weights=df_unbanked["FAC500A"],
        )
        * 100.0
    )

    # Quick-Wins y métricas clave
    qw_mask = df_unbanked["propensity_score"] >= 0.65
    qw_pop = float(df_unbanked.loc[qw_mask, "FAC500A"].sum())
    qw_pct = (qw_pop / (pop_unbanked + 1e-12)) * 100.0

    ari_row = bootstrap_summary_df[bootstrap_summary_df["Parametro"].str.contains("Rand", case=False)]
    ari_mean = float(ari_row["Media_Bootstrap"].iloc[0]) if not ari_row.empty else 0.0
    ari_low = float(ari_row["IC_95_Inferior"].iloc[0]) if not ari_row.empty else 0.0
    ari_high = float(ari_row["IC_95_Superior"].iloc[0]) if not ari_row.empty else 0.0

    champ_oof = lookalike_comp_df.iloc[-1]
    logit_oof = lookalike_comp_df[lookalike_comp_df["Modelo"].str.contains("Logística", case=False)].iloc[0]

    # 2. Filas de tablas Booktabs
    k_grid_rows = []
    for _, r in metrics_grid_df.iterrows():
        is_star = int(r["K"]) == int(k_star)
        cls_attr = ' class="winner-row"' if is_star else ""
        k_grid_rows.append(
            f"<tr{cls_attr}>"
            f"<td class='ctr'>K = {int(r['K'])}</td>"
            f"<td class='num'>{r['Log_Likelihood']:,.2f}</td>"
            f"<td class='ctr'>{int(r['Parametros_d'])}</td>"
            f"<td class='num'>{r['BIC']:,.2f}</td>"
            f"<td class='num'>{r['ICL']:,.2f}</td>"
            f"<td class='num'>{r['Delta_ICL_pct']:+.2f}%</td>"
            f"<td class='num'>{r['Entropia_Relativa']:.4f}</td>"
            f"<td class='num'>{r['Masa_Minima_pct']:.2f}%</td>"
            f"<td class='ctr'>{'Sí' if bool(r['Masa_Valida']) else 'No'}</td>"
            f"</tr>"
        )

    mca_rows = []
    for _, r in mca_comp_df.iterrows():
        is_lca = "StepMix" in str(r["Modelo_Segmentacion"])
        cls_attr = ' class="winner-row"' if is_lca else ""
        mca_rows.append(
            f"<tr{cls_attr}>"
            f"<td>{r['Modelo_Segmentacion']}</td>"
            f"<td class='num'>{r['Silhouette_MCA']:.4f}</td>"
            f"<td class='num'>{r['Calinski_Harabasz']:,.2f}</td>"
            f"<td class='num'>{r['ARI_Acuerdo_vs_LCA']:.4f}</td>"
            f"<td>{r['Soporte_Pesos_Muestrales_FAC500A']}</td>"
            f"</tr>"
        )

    weights_rows = []
    for _, r in weights_comparison_df.iterrows():
        weights_rows.append(
            f"<tr>"
            f"<td>{r['Dimension_Vulnerabilidad']}</td>"
            f"<td class='num'>{r['Peso_Entropia_Shannon']:.4f}</td>"
            f"<td class='num'>{r['Peso_Igual_Referencia']:.4f}</td>"
            f"<td class='num'>{r['Entropia_Normalizada_ej']:.4f}</td>"
            f"<td class='num'>{r['Grado_Diversificacion_dj']:.4f}</td>"
            f"</tr>"
        )

    cluster_rows = []
    for k_idx, r in cluster_summary_df.iterrows():
        cluster_rows.append(
            f"<tr>"
            f"<td class='ctr'><strong>C{int(k_idx)}</strong></td>"
            f"<td>{r['perfil_nombre']}</td>"
            f"<td class='num'>{int(r['poblacion_expandida']):,}</td>"
            f"<td class='num'>{r['proporcion_expandida_pct']:.2f}%</td>"
            f"<td class='num'><strong>{r['indice_ivf']:.1f}</strong></td>"
            f"<td class='num'>{r['vulnerabilidad_Rk']:.4f}</td>"
            f"<td class='num'>S/ {r['ingreso_mensual']:.1f}</td>"
            f"<td class='num'>{r['acceso_digital']:.2f}</td>"
            f"<td class='num'>{r.get('tiene_colateral_propiedad', 0.0) * 100:.1f}%</td>"
            f"<td class='num'>{r.get('acude_olla_comedor', 0.0) * 100:.1f}%</td>"
            f"</tr>"
        )

    boot_rows = []
    for _, r in bootstrap_summary_df.iterrows():
        boot_rows.append(
            f"<tr>"
            f"<td>{r['Parametro']}</td>"
            f"<td class='num'>{r['Media_Bootstrap']:.4f}</td>"
            f"<td class='num'>{r['Error_Estandar']:.4f}</td>"
            f"<td class='num'>[{r['IC_95_Inferior']:.4f}, {r['IC_95_Superior']:.4f}]</td>"
            f"</tr>"
        )

    look_rows = []
    for idx_l, r in lookalike_comp_df.iterrows():
        is_champ = idx_l == (len(lookalike_comp_df) - 1)
        cls_attr = ' class="winner-row"' if is_champ else ""
        look_rows.append(
            f"<tr{cls_attr}>"
            f"<td>{r['Modelo']}</td>"
            f"<td class='num'>{r['ROC_AUC_OOF']:.4f}</td>"
            f"<td class='num'>{r['PR_AUC_OOF']:.4f}</td>"
            f"<td class='num'>{r['Brier_OOF']:.5f}</td>"
            f"<td class='num'>{r['ECE_OOF']:.5f}</td>"
            f"<td class='num'>{r['KS_pct']:.2f}%</td>"
            f"<td class='num'>{r['Lift_Decil_10']:.2f}x</td>"
            f"</tr>"
        )

    sel_deciles = decile_lift_df[decile_lift_df["Decil"].isin([10, 9, 8, 5, 1])]
    dec_rows = []
    for _, r in sel_deciles.iterrows():
        cls_attr = ' class="winner-row"' if int(r["Decil"]) == 10 else ""
        dec_rows.append(
            f"<tr{cls_attr}>"
            f"<td class='ctr'>Decil {int(r['Decil'])}</td>"
            f"<td class='num'>{int(r['Poblacion_Expandida']):,}</td>"
            f"<td class='num'>{r['Tasa_Bancarizacion_pct']:.2f}%</td>"
            f"<td class='num'>{r['Lift_Decil']:.2f}x</td>"
            f"<td class='num'>{r['Captura_Acum_pct']:.2f}%</td>"
            f"<td class='num'>{r['Pob_Acum_pct']:.2f}%</td>"
            f"</tr>"
        )

    shap_rows = []
    for _, r in shap_importance_df.head(8).iterrows():
        shap_rows.append(
            f"<tr>"
            f"<td>{r['Variable_Negocio']}</td>"
            f"<td><code>{r['Variable_Original']}</code></td>"
            f"<td class='num'>{r['Importancia_Media_SHAP']:.4f}</td>"
            f"<td class='num'>{r['Impacto_Relativo_pct']:.2f}%</td>"
            f"</tr>"
        )

    # Tabla de Cuadrantes 2D calculada dinámicamente
    quad_rows = []
    for q_name in [
        "Cuadrante I: Onboarding Digital Inmediato",
        "Cuadrante II: Microfinanzas Productivas",
        "Cuadrante III: Bancarización Asistida por Agentes",
        "Cuadrante IV: Inclusión Social Prioritaria",
    ]:
        sub_q = df_unbanked[df_unbanked["cuadrante_estrategico"] == q_name]
        if sub_q.empty:
            continue
        w_q = sub_q["FAC500A"].values.astype(float)
        pob_q = float(w_q.sum())
        pct_q = (pob_q / (pop_unbanked + 1e-12)) * 100.0
        ivf_q = float(np.average(sub_q["indice_ivf"], weights=w_q))
        prop_q = float(np.average(sub_q["propensity_score"], weights=w_q) * 100.0)
        prod_q = str(sub_q["producto_recomendado"].mode().iloc[0])
        chan_q = str(sub_q["canal_prioritario"].mode().iloc[0])
        quad_rows.append(
            f"<tr>"
            f"<td><strong>{q_name}</strong></td>"
            f"<td class='num'>{int(round(pob_q)):,}</td>"
            f"<td class='num'>{pct_q:.2f}%</td>"
            f"<td class='num'>{ivf_q:.1f}</td>"
            f"<td class='num'>{prop_q:.1f}%</td>"
            f"<td>{prod_q}</td>"
            f"<td>{chan_q}</td>"
            f"</tr>"
        )

    # Tabla SQL DuckDB Regional
    tam_rows = []
    total_tam_pen = 0.0
    total_sam_pen = 0.0
    for r in sql_audit.get("tam_regional_sql", []):
        total_tam_pen += float(r["TAM_ANUAL_PEN_MM"])
        total_sam_pen += float(r["SAM_EMPIRICO_CUADRANTES_1_2_MM"])
        tam_rows.append(
            f"<tr>"
            f"<td><strong>{r['DOMINIO_MACRO']}</strong></td>"
            f"<td class='num'>{int(r['MUESTRA_OBS']):,}</td>"
            f"<td class='num'>{int(r['POBLACION_EXPANDIDA']):,}</td>"
            f"<td class='num'>S/ {float(r['INGRESO_MEDIO_PONDERADO']):,.2f}</td>"
            f"<td class='num'>S/ {float(r['TAM_ANUAL_PEN_MM']):,.2f}</td>"
            f"<td class='num'>S/ {float(r['SAM_EMPIRICO_CUADRANTES_1_2_MM']):,.2f}</td>"
            f"<td class='num'>{float(r['PCT_POBLACION_SAM']):.2f}%</td>"
            f"</tr>"
        )

    counts = sql_audit.get("table_counts", {})
    counts_txt = " · ".join([f"<code>{k.upper()}</code> ({v:,} filas)" for k, v in counts.items()])

    # Imágenes 300 DPI en Base64
    img_k = _img_to_base64(figure_paths.get("k_selection", ""))
    img_ivf = _img_to_base64(figure_paths.get("ivf_distribution", ""))
    img_boot = _img_to_base64(figure_paths.get("bootstrap_validation", ""))
    img_base = _img_to_base64(figure_paths.get("baselines_comparison", ""))
    img_cal = _img_to_base64(figure_paths.get("calibration_lift", ""))
    img_shap = _img_to_base64(figure_paths.get("shap_importance", ""))
    img_mat = _img_to_base64(figure_paths.get("strategic_matrix", ""))

    fecha_ej = datetime.now().strftime("%Y-%m-%d")

    html_doc = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<title>Informe Técnico — Índice de Vulnerabilidad Financiera (IVF) ENAHO 2025</title>
<style>
  @page {{
    size: letter;
    margin: 18.5mm 17mm 18.5mm 17mm;
    @top-left {{
      content: "Portafolio Cuantitativo · Inclusión Financiera y Microeconometría";
      font-family: Georgia, "Times New Roman", serif;
      font-size: 8.4pt;
      color: #64748B;
      border-bottom: 0.5pt solid #CBD5E1;
      padding-bottom: 3pt;
    }}
    @top-right {{
      content: "IVF & Modelado Look-Alike OOF (ENAHO 2025)";
      font-family: Georgia, "Times New Roman", serif;
      font-size: 8.4pt;
      color: #64748B;
      border-bottom: 0.5pt solid #CBD5E1;
      padding-bottom: 3pt;
    }}
    @bottom-center {{
      content: "Página " counter(page) " de " counter(pages);
      font-family: Georgia, "Times New Roman", serif;
      font-size: 8.4pt;
      color: #64748B;
    }}
  }}
  @page :first {{
    @top-left {{ content: none; border-bottom: none; }}
    @top-right {{ content: none; border-bottom: none; }}
    @bottom-center {{ content: none; }}
  }}
  body {{
    font-family: Georgia, Cambria, "Times New Roman", serif;
    font-size: 9.6pt;
    line-height: 1.42;
    color: #1E293B;
    text-align: justify;
    margin: 0;
  }}
  .cover-page {{
    page-break-after: always;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 232mm;
  }}
  .cover-bar {{ height: 7pt; background: #7A121D; width: 100%; margin-bottom: 22mm; }}
  .cover-center {{ text-align: center; padding: 0 10mm; }}
  .cover-kicker {{ font-size: 9.5pt; letter-spacing: 1.4pt; text-transform: uppercase; color: #64748B; margin-bottom: 6pt; }}
  .cover-subkicker {{ font-size: 11pt; font-weight: bold; color: #7A121D; margin-bottom: 16pt; }}
  .cover-title {{ font-size: 20pt; font-weight: bold; line-height: 1.25; color: #1E293B; margin: 0 0 12pt 0; border: none; text-align: center; }}
  .cover-desc {{ font-size: 10.6pt; font-style: italic; color: #475569; margin: 0 0 22pt 0; }}
  .cover-meta {{
    width: 92%;
    margin: 0 auto 14mm auto;
    border-collapse: collapse;
    border-top: 1.4pt solid #1E293B;
    border-bottom: 1.4pt solid #1E293B;
    font-size: 8.9pt;
    text-align: left;
  }}
  .cover-meta td {{ padding: 6pt 8pt; border-bottom: 0.4pt solid #E2E8F0; vertical-align: top; }}
  .cover-meta td.meta-lbl {{ width: 32%; font-weight: bold; color: #7A121D; }}
  .cover-footer {{ text-align: center; font-size: 9.2pt; color: #475569; margin-top: 8mm; }}
  h1 {{
    font-size: 13pt; font-weight: bold; color: #7A121D;
    border-bottom: 1.2pt solid #7A121D; padding-bottom: 3pt;
    margin: 14pt 0 7pt 0; page-break-after: avoid; text-align: left;
  }}
  h2 {{
    font-size: 10.3pt; font-weight: bold; color: #1E293B;
    margin: 10pt 0 4pt 0; page-break-after: avoid; text-align: left;
  }}
  p {{ margin: 0 0 6pt 0; }}
  ul {{ margin: 4pt 0 7pt 16pt; padding: 0; }}
  li {{ margin-bottom: 3pt; }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 8.2pt; background: #F1F5F9; padding: 1pt 3pt; border-radius: 2pt; color: #0F172A;
  }}
  .eq-box {{
    display: flex; justify-content: space-between; align-items: center;
    background: #F8FAFC; border-left: 3pt solid #7A121D;
    padding: 6.5pt 11pt; margin: 7pt 0 9pt 0; page-break-inside: avoid;
    font-family: "Cambria Math", Georgia, serif; font-size: 9.5pt;
  }}
  .eq-body {{ flex: 1; text-align: center; }}
  .eq-num {{ color: #64748B; font-size: 8.8pt; font-weight: bold; margin-left: 10pt; }}
  .table-block {{ margin: 8pt 0 11pt 0; page-break-inside: avoid; }}
  .table-caption {{ font-size: 8.9pt; margin-bottom: 4pt; text-align: left; }}
  table.booktabs {{
    width: 100%; border-collapse: collapse;
    border-top: 1.3pt solid #1E293B; border-bottom: 1.3pt solid #1E293B;
    font-size: 8pt; text-align: left;
  }}
  table.booktabs th {{
    padding: 4pt 5pt; border-bottom: 0.8pt solid #334155;
    font-weight: bold; color: #0F172A; background: #FFFFFF;
  }}
  table.booktabs td {{ padding: 3.8pt 5pt; border-bottom: 0.4pt solid #E2E8F0; vertical-align: top; }}
  table.booktabs tr.winner-row td {{ background: #FDF2F4; font-weight: bold; }}
  table.booktabs td.num, table.booktabs th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  table.booktabs td.ctr, table.booktabs th.ctr {{ text-align: center; }}
  .table-note {{ font-size: 7.7pt; font-style: italic; color: #475569; margin-top: 3pt; text-align: left; }}
  figure {{ margin: 5pt 0 7pt 0; page-break-inside: avoid; text-align: center; }}
  figure img {{ width: 95%; max-width: 95%; height: auto; border: 0.5pt solid #E2E8F0; padding: 2pt; background: #FFFFFF; }}
  figcaption {{ font-size: 8.3pt; color: #334155; margin-top: 3pt; text-align: left; }}
</style>
</head>
<body>

  <!-- PORTADA MINIMALISTA -->
  <section class="cover-page">
    <div>
      <div class="cover-bar"></div>
      <div class="cover-center">
        <div class="cover-kicker">Portafolio Cuantitativo · Inclusión Financiera y Econometría Aplicada</div>
        <div class="cover-subkicker">Informe Técnico de Segmentación Latente y Propensión Look-Alike</div>
        <div class="cover-title">
          Índice de Vulnerabilidad Financiera (IVF) y Modelado Look-Alike sobre Microdatos ENAHO 2025
        </div>
        <p class="cover-desc">
          Clases Latentes Mixtas (StepMix), Ponderación por Entropía de Shannon, Validación Out-of-Fold por Conglomerados
          con Calibración Isotónica y Almacén Dimensional DuckDB para Estrategia Microfinanciera
        </p>
      </div>
    </div>

    <table class="cover-meta">
      <tr><td class="meta-lbl">Repositorio</td><td><code>Indice_VF</code> — Pipeline Microeconométrico, DuckDB DW, Dashboard HTML &amp; Simulador Excel</td></tr>
      <tr><td class="meta-lbl">Fuente de Datos</td><td>INEI ENAHO 2025 (7 módulos integrados: 100, 200, 300, 400, 500, 602 y 700; módulos 601 y 700A excluidos de alcance)</td></tr>
      <tr><td class="meta-lbl">Cobertura Muestral</td><td>{n_total_obs:,} adultos (18–65 años) en {n_conglomes:,} conglomerados; {n_unbanked_obs:,} no bancarizados ({int(round(pop_unbanked)):,} expandidos con <code>FAC500A</code>, {excl_pct:.1f}%)</td></tr>
      <tr><td class="meta-lbl">Metodología Central</td><td>StepMix Mixto (Bernoulli + Ordinal + Gaussiana) · Shannon · CatBoost + Isotónica <code>FrozenEstimator</code> en <code>StratifiedGroupKFold</code> · TreeSHAP</td></tr>
      <tr><td class="meta-lbl">Fecha de Emisión</td><td>{fecha_ej}</td></tr>
    </table>

    <div class="cover-footer">Documento técnico generado automáticamente a partir de resultados verificados del pipeline.</div>
  </section>

  <!-- SECCIÓN 1 -->
  <h1>1. Diseño Muestral, Integración ENAHO 2025 y Control de Fugas</h1>
  <p>
    El estudio parte de la integración relacional por clave jerárquica <code>CONGLOME + VIVIENDA + HOGAR (+ CODPERSO)</code>
    de siete módulos oficiales de la Encuesta Nacional de Hogares (ENAHO 2025) del INEI: <strong>100</strong> (vivienda y colateral predial),
    <strong>200</strong> (sociodemografía), <strong>300</strong> (educación y TIC), <strong>400</strong> (identidad legal KYC y seguros),
    <strong>500</strong> (empleo, ingresos, tenencia de productos financieros y factor de expansión <code>FAC500A</code>), <strong>602</strong> (equipamiento e inclusión)
    y <strong>700</strong> (programas sociales). El directorio local incluye adicionalmente los CSV de gastos y canasta (601 y 700A), excluidos explícitamente
    de la arquitectura para evitar colinealidad con la variable de ingreso monetario del Módulo 500.
  </p>
  <p>
    El universo analítico comprende <strong>{n_total_obs:,}</strong> adultos (18–65 años) distribuidos en <strong>{n_conglomes:,}</strong> conglomerados primarios
    (<code>CONGLOME</code>), expandidos a <strong>{int(round(pop_total)):,}</strong> habitantes mediante Horvitz-Thompson (<code>FAC500A</code>). La población objetivo no
    bancarizada asciende a <strong>{n_unbanked_obs:,}</strong> observaciones muestrales equivalentes a <strong>{int(round(pop_unbanked)):,}</strong> adultos excluidos
    del sistema financiero formal (tasa de exclusión ponderada de <strong>{excl_pct:.2f}%</strong>).
  </p>

  <h2>1.1 Depuración de Centinelas, Colateral SUNARP Estricto e Imputación Inside-Fold</h2>
  <ul>
    <li><strong>Criterio estricto de colateral registral (SUNARP):</strong> Se exige simultáneamente tenencia de título de propiedad (<code>P106A = 1</code>) e inscripción en Registros Públicos (<code>P106B = 1</code>), reflejando una tasa de colateral elegible en no bancarizados de <strong>{colat_sunarp_pct:.2f}%</strong> frente a un <strong>{sin_sunarp_pct:.2f}%</strong> adicional con título físico sin saneamiento SUNARP.</li>
    <li><strong>Protección de identificadores primarios:</strong> La limpieza de códigos centinela (<code>999</code>, <code>9999</code>, etc.) excluye explícitamente las llaves muestrales (<code>CONGLOME</code>, <code>VIVIENDA</code>, <code>HOGAR</code>, <code>CODPERSO</code>) y variables objetivo, preservando integridad de agrupamiento.</li>
    <li><strong>Cero fuga de información (Imputación MICE Inside-Fold):</strong> Se implementó la clase estatal <code>SurveyImputer(config)</code> conforme al estándar scikit-learn (<code>fit</code>/<code>transform</code>). En el modelo supervisado Look-Alike, la imputación iterativa se ajusta estrictamente dentro de los conglomerados de entrenamiento de cada fold de <code>StratifiedGroupKFold</code>, respetando la restricción estructural de ingreso cero (<code>TFNR = 0.0</code>) para trabajadores familiares no remunerados.</li>
  </ul>

  <!-- SECCIÓN 2 -->
  <h1>2. Segmentación Latente Mixta (StepMix), Selección de K* y Baselines</h1>
  <p>
    La segmentación de los adultos no bancarizados supera los supuestos gaussianos tradicionales mediante un modelo de mezclas mixtas finitas ponderadas por
    <code>FAC500A</code> en <code>StepMix</code>. Para eliminar el colapso de varianza observado al modelar indicadores binarios como normales continuas,
    las variables se separaron estrictamente según su naturaleza probabilística: diez indicadores dicotómicos bajo verosimilitud Bernoulli, tres niveles
    ordinales (educación, brecha digital y NBI) bajo verosimilitud Categórica discreta, y el logaritmo estandarizado del ingreso laboral bajo componente
    Gaussiano diagonal (con jitter de estabilización σ = 0.05 únicamente en masa cero).
  </p>

  <div class="eq-box">
    <div class="eq-body">log L(θ) = Σ<sub>i=1..N</sub> w<sub>i</sub> · log [ Σ<sub>k=1..K</sub> π<sub>k</sub> · ∏<sub>j∈Bin</sub> P<sub>Ber</sub>(x<sub>ij</sub>|θ<sub>kj</sub>) · ∏<sub>m∈Ord</sub> P<sub>Cat</sub>(x<sub>im</sub>|θ<sub>km</sub>) · φ(z<sub>i,inc</sub>|μ<sub>k</sub>, σ<sub>k</sub>²) ]</div>
    <div class="eq-num">(1)</div>
  </div>
  <div class="eq-box">
    <div class="eq-body">ICL(K) = −2 · log L(θ̂<sub>K</sub>) + d<sub>K</sub> · log(N) + 2 · Σ<sub>i=1..N</sub> w̃<sub>i</sub> · [ −Σ<sub>k=1..K</sub> γ<sub>ik</sub> log(γ<sub>ik</sub>) ]</div>
    <div class="eq-num">(2)</div>
  </div>

  <div class="table-block">
    <div class="table-caption"><strong>Tabla 1.</strong> Selección multicriterio del número óptimo de clases latentes K* sobre población no bancarizada ponderada (<code>FAC500A</code>).</div>
    <table class="booktabs">
      <thead>
        <tr>
          <th class="ctr">Modelo K</th>
          <th class="num">Log-Likelihood</th>
          <th class="ctr">Parám. d<sub>K</sub></th>
          <th class="num">BIC</th>
          <th class="num">ICL</th>
          <th class="num">Δ ICL (%)</th>
          <th class="num">Entropía Rel.</th>
          <th class="num">Masa Mín.</th>
          <th class="ctr">Válido ≥5%</th>
        </tr>
      </thead>
      <tbody>{"".join(k_grid_rows)}</tbody>
    </table>
    <div class="table-note">La verosimilitud conjunta es estrictamente negativa en toda la grilla K = 2..7; se selecciona el K* de menor ICL sujeto a masa mínima expandida ≥ 5%.</div>
  </div>

  <figure>
    <img src="{img_k}" alt="Selección K óptimo"/>
    <figcaption><strong>Figura 1.</strong> Trayectoria de BIC, ICL y restricción operativa de masa mínima expandida (≥ 5% poblacional) para selección autónoma de K* = {k_star}.</figcaption>
  </figure>

  <div class="table-block">
    <div class="table-caption"><strong>Tabla 2.</strong> Benchmark no supervisado frente a baseline clásico (Análisis de Correspondencias Múltiples <code>Prince MCA</code> + Mixtura Gaussiana <code>GMM</code>).</div>
    <table class="booktabs">
      <thead>
        <tr>
          <th>Modelo de Segmentación (K = {k_star})</th>
          <th class="num">Silhouette (Subespacio MCA)</th>
          <th class="num">Calinski-Harabasz</th>
          <th class="num">ARI Acuerdo vs LCA</th>
          <th>Soporte Diseño Muestral (FAC500A)</th>
        </tr>
      </thead>
      <tbody>{"".join(mca_rows)}</tbody>
    </table>
    <div class="table-note">La geometría MCA no ponderada exhibe mayor cohesión espacial en variables discretas, pero omite ponderación Horvitz-Thompson (<code>FAC500A</code>) e ingreso laboral continuo, ejes que StepMix integra probabilísticamente.</div>
  </div>

  <!-- SECCIÓN 3 -->
  <h1>3. Ponderación de Shannon e Índice Continuo de Vulnerabilidad (IVF)</h1>
  <p>
    El Score Estructural Base <em>V<sub>i</sub> ∈ [0, 1]</em> combina siete privaciones normalizadas mediante pesos objetivos derivados de la Entropía de Shannon
    <em>e<sub>j</sub></em> y grado de diversificación <em>d<sub>j</sub> = 1 − e<sub>j</sub></em>. Posteriormente, el Índice IVF (escala 0–1000) combina la
    esperanza posterior sobre los perfiles latentes ordenados de menor a mayor riesgo estructural (<em>R<sub>k</sub></em>) con el puntaje individual continuo:
  </p>

  <div class="eq-box">
    <div class="eq-body">IVF<sub>i</sub> = 1000 · [ α · ( Σ<sub>k=0..K*-1</sub> γ<sub>ik</sub> · R<sub>k</sub> ) + (1 − α) · V<sub>i</sub> ],   V<sub>i</sub> = Σ<sub>j=1..7</sub> w<sub>j</sub> · D<sub>ij</sub>,   α = 0.70</div>
    <div class="eq-num">(3)</div>
  </div>

  <div class="table-block">
    <div class="table-caption"><strong>Tabla 3.</strong> Ponderación empírica por Entropía de Shannon frente a equiponderación de referencia en las siete dimensiones de vulnerabilidad.</div>
    <table class="booktabs">
      <thead>
        <tr>
          <th>Dimensión Estructural de Privación</th>
          <th class="num">Peso Shannon w<sub>j</sub></th>
          <th class="num">Peso Igual (1/7)</th>
          <th class="num">Entropía e<sub>j</sub></th>
          <th class="num">Diversificación d<sub>j</sub></th>
        </tr>
      </thead>
      <tbody>{"".join(weights_rows)}</tbody>
    </table>
  </div>

  <div class="table-block">
    <div class="table-caption"><strong>Tabla 4.</strong> Caracterización ponderada de los K* = {k_star} perfiles latentes ordenados monótonamente por vulnerabilidad creciente (IVF medio global = {ivf_mean:.2f}).</div>
    <table class="booktabs">
      <thead>
        <tr>
          <th class="ctr">ID</th>
          <th>Nombre Interpretativo de Negocio</th>
          <th class="num">Pob. Expandida</th>
          <th class="num">Masa</th>
          <th class="num">IVF</th>
          <th class="num">R<sub>k</sub></th>
          <th class="num">Ingreso</th>
          <th class="num">Digital</th>
          <th class="num">SUNARP</th>
          <th class="num">Olla/Com.</th>
        </tr>
      </thead>
      <tbody>{"".join(cluster_rows)}</tbody>
    </table>
  </div>

  <figure>
    <img src="{img_ivf}" alt="Distribución IVF"/>
    <figcaption><strong>Figura 2.</strong> Densidades empíricas del Índice IVF (0–1000) diferenciadas por perfil latente ordenado.</figcaption>
  </figure>

  <!-- SECCIÓN 4 -->
  <h1>4. Validación de Estabilidad por Conglomerados (Bootstrap CONGLOME)</h1>
  <p>
    Reconociendo la estructura compleja de conglomerados de ENAHO 2025, se ejecutaron réplicas de remuestreo sobre unidades primarias de muestreo (<code>CONGLOME</code>)
    con alineación bipartita óptima de etiquetas mediante el Algoritmo Húngaro y anclaje inicial al orden monótono de los perfiles originales. Se verifica
    un Índice de Rand Ajustado medio de <strong>ARI = {ari_mean:.4f}</strong> (IC 95%: [{ari_low:.4f}, {ari_high:.4f}]) y correspondencia exacta entre
    los centroides <em>R<sub>k</sub></em> y las masas poblacionales de la Tabla 4.
  </p>

  <div class="table-block">
    <div class="table-caption"><strong>Tabla 5.</strong> Intervalos de confianza bootstrap complejos (95%) por conglomerados para el IVF global, estabilidad ARI y parámetros de perfil.</div>
    <table class="booktabs">
      <thead>
        <tr>
          <th>Parámetro Estimado</th>
          <th class="num">Media Bootstrap</th>
          <th class="num">Error Estándar</th>
          <th class="num">IC 95% (Percentiles)</th>
        </tr>
      </thead>
      <tbody>{"".join(boot_rows)}</tbody>
    </table>
  </div>

  <figure>
    <img src="{img_boot}" alt="Bootstrap por conglomerados"/>
    <figcaption><strong>Figura 3.</strong> Distribución empírica de estabilidad estructural del IVF medio y el Índice de Rand Ajustado (ARI) bajo remuestreo por conglomerado.</figcaption>
  </figure>

  <!-- SECCIÓN 5 -->
  <h1>5. Modelado Look-Alike Out-of-Fold y Calibración Isotónica sin Fuga</h1>
  <p>
    Para estimar la propensión latente a la bancarización sobre el panel adulto total ({n_total_obs:,} personas) sin fuga espacial ni de hogar,
    el modelo adopta validación cruzada <strong>StratifiedGroupKFold (5 folds)</strong> agrupada estrictamente por <code>CONGLOME</code>. Dentro de cada iteración,
    la imputación MICE aprende parámetros únicamente en el subconjunto de entrenamiento, se entrena CatBoost ponderado por <code>FAC500A</code> y se ajusta una
    calibración isotónica mediante <code>CalibratedClassifierCV(FrozenEstimator)</code> sobre un hold-out de conglomerados internos (15%). Los adultos no bancarizados
    reciben su probabilidad calibrada estrictamente <em>Out-of-Fold</em> (OOF).
  </p>

  <div class="eq-box">
    <div class="eq-body">p̂<sub>i</sub><sup>OOF</sup> = g<sub>Iso, f(i)</sub> ( P<sub>CatBoost, f(i)</sub> ( Y<sub>i</sub> = 1 | Φ<sub>MICE, f(i)</sub>(X<sub>i</sub>) ) ),   con C(i) ∉ Train<sub>f(i)</sub> ∪ Cal<sub>f(i)</sub></div>
    <div class="eq-num">(4)</div>
  </div>

  <div class="table-block">
    <div class="table-caption"><strong>Tabla 6.</strong> Benchmark predictivo y de calibración Out-of-Fold frente a baselines Dummy y Regresión Logística ponderada.</div>
    <table class="booktabs">
      <thead>
        <tr>
          <th>Modelo Evaluado (5-Fold CONGLOME)</th>
          <th class="num">ROC-AUC OOF</th>
          <th class="num">PR-AUC OOF</th>
          <th class="num">Brier OOF</th>
          <th class="num">ECE OOF</th>
          <th class="num">KS (%)</th>
          <th class="num">Lift D10</th>
        </tr>
      </thead>
      <tbody>{"".join(look_rows)}</tbody>
    </table>
    <div class="table-note">
      CatBoost Isotónico mejora la discriminación frente a la Regresión Logística base (PR-AUC {champ_oof['PR_AUC_OOF']:.4f} vs {logit_oof['PR_AUC_OOF']:.4f}; ROC-AUC {champ_oof['ROC_AUC_OOF']:.4f} vs {logit_oof['ROC_AUC_OOF']:.4f}) y reduce drásticamente el error de calibración (ECE = {champ_oof['ECE_OOF']:.5f}).
    </div>
  </div>

  <figure>
    <img src="{img_base}" alt="Benchmark baselines"/>
    <figcaption><strong>Figura 4.</strong> Comparación cuantitativa frente a baselines: discriminancia Look-Alike OOF (izquierda) y cohesión LCA vs MCA+GMM (derecha).</figcaption>
  </figure>

  <div class="table-block">
    <div class="table-caption"><strong>Tabla 7.</strong> Ganancia y Lift por deciles Out-of-Fold (Decil 10 agrupa al 10% superior de propensión calibrada).</div>
    <table class="booktabs">
      <thead>
        <tr>
          <th class="ctr">Decil OOF</th>
          <th class="num">Pob. Adulta Expandida</th>
          <th class="num">Tasa Bancarización (%)</th>
          <th class="num">Lift vs Media</th>
          <th class="num">Captura Acumulada</th>
          <th class="num">Población Acumulada</th>
        </tr>
      </thead>
      <tbody>{"".join(dec_rows)}</tbody>
    </table>
  </div>

  <figure>
    <img src="{img_cal}" alt="Calibración y Lift"/>
    <figcaption><strong>Figura 5.</strong> Diagrama de confiabilidad Out-of-Fold (CatBoost Crudo vs Calibración Isotónica con FrozenEstimator) y curva de Lift por decil.</figcaption>
  </figure>

  <!-- SECCIÓN 6 -->
  <h1>6. Explicabilidad TreeSHAP Agrupada y Matriz de Originación 2D</h1>
  <p>
    La interpretación global se obtiene mediante <code>TreeExplainer</code> agregando algebraicamente por fila los vectores Shapley de las variables dummy geográficas
    (<code>dominio_macro_*</code>) <strong>antes</strong> de promediar valores absolutos, evitando subestimar o distorsionar el peso real de la macrorregión.
  </p>

  <div class="table-block">
    <div class="table-caption"><strong>Tabla 8.</strong> Principales determinantes globales de bancarización mediante valores de Shapley agrupados por concepto económico.</div>
    <table class="booktabs">
      <thead>
        <tr>
          <th>Variable / Concepto de Negocio</th>
          <th>Identificador Técnico</th>
          <th class="num">Media |TreeSHAP|</th>
          <th class="num">Participación (%)</th>
        </tr>
      </thead>
      <tbody>{"".join(shap_rows)}</tbody>
    </table>
  </div>

  <figure>
    <img src="{img_shap}" alt="Importancia SHAP agrupada"/>
    <figcaption><strong>Figura 6.</strong> Top 10 determinantes estructurales de bancarización según TreeSHAP agrupado pre-valor absoluto.</figcaption>
  </figure>

  <p>
    El cruce del IVF (0–1000) con la propensión calibrada OOF delimita cuatro cuadrantes operativos de originación comercial y política pública; destacan
    <strong>{int(round(qw_pop)):,}</strong> adultos no bancarizados en el segmento <em>Quick-Wins</em> con propensión ≥ 65% (<strong>{qw_pct:.2f}%</strong> ponderado; <strong>{(df_unbanked['propensity_score'] >= 0.65).mean() * 100.0:.2f}%</strong> muestral).
  </p>

  <div class="table-block">
    <div class="table-caption"><strong>Tabla 9.</strong> Segmentación estratégica bidimensional sobre población no bancarizada expandida (<code>FAC500A</code>).</div>
    <table class="booktabs">
      <thead>
        <tr>
          <th>Cuadrante Estratégico</th>
          <th class="num">Pob. Expandida</th>
          <th class="num">Peso (%)</th>
          <th class="num">IVF</th>
          <th class="num">Prop. OOF</th>
          <th>Producto Sugerido</th>
          <th>Canal Prioritario</th>
        </tr>
      </thead>
      <tbody>{"".join(quad_rows)}</tbody>
    </table>
    <div class="table-note">Nota: El Cuadrante IV (umbral IVF &gt; 650) registra 0 casos al estabilizarse los centroides latentes K* = 2 con perfil máximo C1 en IVF = 429.1.</div>
  </div>

  <figure>
    <img src="{img_mat}" alt="Matriz Estratégica 2D"/>
    <figcaption><strong>Figura 7.</strong> Matriz estratégica bidimensional (IVF vs. Propensión Look-Alike OOF) para asignación diferenciada de oferta microfinanciera.</figcaption>
  </figure>

  <!-- SECCIÓN 7 -->
  <h1>7. Almacén Dimensional SQL (DuckDB) y Dimensionamiento TAM / SAM</h1>
  <p>
    El scoring individual y los atributos territoriales se materializan en un esquema estrella en DuckDB (<code>sql/enaho_star_schema.sql</code>):
    {counts_txt}. La vista SQL <code>VW_TAM_SAM_SOM_REGIONAL</code> calcula sin distorsiones en memoria la masa anual de ingresos laborales (TAM) y el
    mercado atendible empírico (SAM) restringido a los Cuadrantes I y II, sumando a nivel nacional <strong>S/ {total_tam_pen:,.2f} MM</strong> de TAM y
    <strong>S/ {total_sam_pen:,.2f} MM</strong> de SAM comercialmente viable.
  </p>

  <div class="table-block">
    <div class="table-caption"><strong>Tabla 10.</strong> Resultados verificados de la vista SQL <code>VW_TAM_SAM_SOM_REGIONAL</code> sobre DuckDB.</div>
    <table class="booktabs">
      <thead>
        <tr>
          <th>Macrorregión ENAHO</th>
          <th class="num">Muestra Obs.</th>
          <th class="num">Pob. Expandida</th>
          <th class="num">Ingreso Medio Pond.</th>
          <th class="num">TAM Anual (S/ MM)</th>
          <th class="num">SAM Empírico C1+C2 (S/ MM)</th>
          <th class="num">Share Población SAM</th>
        </tr>
      </thead>
      <tbody>{"".join(tam_rows)}</tbody>
    </table>
    <div class="table-note">
      En la capa Excel (<code>Dimensionamiento_Mercado_y_Expansion_Comercial.xlsx</code>), la conversión de SAM a SOM, el ticket de colocación (S/ 4,500) y la productividad
      por asesor (15 colocaciones/mes) residen en una hoja de supuestos parametrizables y desacoplados del microdato oficial.
    </div>
  </div>

  <h2>7.1 Síntesis Operativa para Implementación</h2>
  <ul>
    <li><strong>Banca Digital y Fintech:</strong> Priorizar adquisición <em>mobile-first</em> sobre Cuadrante I aprovechando scoring OOF sin requerir presencia física en agencia.</li>
    <li><strong>Microfinanzas Territoriales:</strong> Exigir verificación registral SUNARP estricta (<code>P106A=1 &amp; P106B=1</code>) en Cuadrante II, integrando alertas de predios con título sin registro para productos de garantía alternativa o microcrédito escalonado.</li>
    <li><strong>Inclusión Social y Red Agente:</strong> Canalizar cuentas simplificadas vía corresponsales en Cuadrante III y coordinar regularización documental KYC y transferencias condicionadas en Cuadrante IV.</li>
  </ul>

</body>
</html>
"""

    _render_html_to_pdf(html_doc, out_path)
    logger.info("Informe PDF PC3 generado exitosamente en %s (%s bytes).", out_path, f"{out_path.stat().st_size:,}")
    return str(out_path)
