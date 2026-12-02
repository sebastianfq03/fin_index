# Índice de Vulnerabilidad Financiera (IVF) y Modelado Look-Alike (ENAHO 2025)

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![Data: INEI ENAHO 2025](https://img.shields.io/badge/Data-INEI%20ENAHO%202025-green.svg)](https://proyectos.inei.gob.pe/microdatos/)
[![LCA: StepMix Mixed](https://img.shields.io/badge/Model%201-StepMix%20(Bernoulli%2BOrd%2BGauss)-7A121D.svg)](https://github.com/stepmix/stepmix)
[![Look-Alike: CatBoost OOF](https://img.shields.io/badge/Model%202-CatBoost%20Isotonic%20(OOF)-1E40AF.svg)](https://catboost.ai/)
[![DW: DuckDB Star Schema](https://img.shields.io/badge/SQL-DuckDB%20Star%20Schema-0F766E.svg)](sql/enaho_star_schema.sql)

**Última ejecución verificada del pipeline:** `2026-11-19` (`run_pipeline.py` · 5.54 min)

---

## Resumen Ejecutivo y Alcance de Datos

Integrando relacionalmente **7 módulos oficiales de la ENAHO 2025** del INEI (`100`, `200`, `300`, `400`, `500`, `602` y `700`) mediante clave jerárquica `CONGLOME + VIVIENDA + HOGAR (+ CODPERSO)`, se construye un panel adulto de **62,825 personas** (18–65 años) en **5,357 conglomerados** (**22,192,192** habitantes expandidos con `FAC500A`), del cual **28,016 individuos** (**8,857,542** expandidos; `44.6%` muestral / `39.91%` ponderado) se encuentran excluidos del sistema financiero formal (`P558E1_6 == 6`).

> **Transparencia de fuentes:** El directorio `Datos/` contiene 9 archivos CSV de la ENAHO 2025; el pipeline integra 7 módulos y excluye intencionalmente los módulos `601` (gasto detallado) y `700A` (programas complementarios) para evitar redundancia y colinealidad directa con el ingreso laboral monetario del Módulo `500`.

Los principales aportes metodológicos y de ingeniería del proyecto son:
1. **Colateral Registral SUNARP Estricto (`P106A == 1 & P106B == 1`):** Exige título de propiedad e inscripción registral vigente (`29.09%` ponderado en no bancarizados; `5.26%` adicional posee título sin saneamiento SUNARP).
2. **Clases Latentes Mixtas `StepMix` Sin Colapso Gaussiano:** Modela por separado indicadores dicotómicos (`bernoulli`), ordinales (`categorical`) y `log_ingreso` estandarizado (`gaussian_diag` con jitter de estabilización σ = 0.05 en masa cero), ponderados por `FAC500A`, frente al baseline `Prince MCA + GMM`.
3. **Propensión Look-Alike 100% Out-of-Fold (`StratifiedGroupKFold` por `CONGLOME`):** Entrena `CatBoost` con `SurveyImputer` (MICE + `TFNR = 0.0`) ajustado **dentro de cada fold** y calibración isotónica sobre hold-out interno vía `FrozenEstimator`, superando explícitamente a `Dummy` y `Regresión Logística` ponderada.
4. **Almacén Dimensional SQL (`DuckDB` Star Schema):** Persiste `DIM_HOGAR_UBIGEO`, `DIM_PERFIL_VULNERABILIDAD` y `FACT_IVF_INCLUSION_ENAHO` con vistas reproducibles de TAM/SAM regional (`VW_TAM_SAM_SOM_REGIONAL`).

---

## Arquitectura del Pipeline

```mermaid
flowchart LR
    A["ENAHO 2025 INEI<br/>(7 módulos CSV)"] --> B["enaho_2025_loader.py<br/>Llaves + SUNARP estricto"]
    B --> C["Panel Adulto Raw<br/>(62,825 obs · 5,357 CONGLOME)"]
    C -->|Subconjunto No Bancarizado 28,016| D["imputation_engine.py<br/>SurveyImputer MICE (TFNR=0)"]
    D --> E["lca_vulnerability_model.py<br/>StepMix Mixto K=2..7 + Shannon + MCA/GMM"]
    C -->|5-Fold CONGLOME sin fuga| F["lookalike_propensity_model.py<br/>MICE Inside-Fold + CatBoost + FrozenEstimator"]
    E --> G["bootstrap_validation.py<br/>Bootstrap CONGLOME B=200 + Húngaro"]
    E --> H["explainability_and_strategy.py<br/>TreeSHAP Agrupado Pre-Abs + Matriz 2D"]
    F --> H
    H --> I["sql_warehouse.py + sql/enaho_star_schema.sql<br/>DuckDB DW (VW_TAM_SAM_SOM_REGIONAL)"]
    H --> J["Entregables: PDF PC3 · HTML Dashboard · Excel TAM/SAM/SOM"]
```

---

## Resultados Verificados (Ejecución `2026-11-19`)

### 1. Segmentación Latente (`StepMix` Mixto) y Baseline `Prince MCA + GMM`

| Modelo $K$ | Log-Likelihood | Parámetros $d_K$ | BIC | ICL | Entropía Rel. | Masa Mín. (%) | Estado ($\ge 5\%$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **K = 2** | **-144,224.61** | **35** | **288,807.63** | **288,807.63** | **-0.0000** | **10.58%** | **Óptimo $K^*=2$** |
| K = 3 | -141,375.85 | 53 | 283,294.44 | 297,845.94 | 0.2178 | 10.58% | Válido |
| K = 4 | -137,358.82 | 71 | 275,444.71 | 299,849.79 | 0.2938 | 10.58% | Válido |
| K = 5 | -136,690.49 | 89 | 274,292.39 | 303,469.57 | 0.3081 | 10.58% | Válido |
| K = 6 | -136,243.57 | 107 | 273,582.87 | 310,911.26 | 0.3578 | 10.58% | Válido |
| K = 7 | -135,960.21 | 125 | 273,200.48 | 314,006.15 | 0.3630 | 8.08% | Válido |

Comparación directa frente al paradigma clásico de dos etapas (`K = 2`):
- **Baseline `Prince MCA (5 dim) + GMM`:** Silhouette `0.4049`, Calinski-Harabasz `3,439.84`, ARI vs LCA `0.0108` (sin soporte para pesos muestrales `FAC500A` ni inclusión de ingreso laboral continuo).
- **Propuesto `StepMix LCA Mixto Ponderado`:** Silhouette MCA `0.1388`, Calinski-Harabasz `1,734.05`, separa probabilísticamente con pesos Horvitz-Thompson al segmento sin ingreso monetario (**C1**: `937,406` pers., `10.58%`, IVF `429.07`, ingreso `S/ 0.00`) frente al segmento económicamente activo (**C0**: `7,920,135` pers., `89.42%`, IVF `250.86`, ingreso medio `S/ 544.71`).

### 2. Estabilidad Bootstrap por Conglomerados (`CONGLOME`, $B=200$)

| Parámetro | Media Bootstrap | Error Estándar | IC 95% (Percentiles) |
| :--- | :---: | :---: | :---: |
| IVF Medio Poblacional | 269.81 | 2.33 | `[265.24, 274.06]` |
| Índice de Rand Ajustado (ARI) | 1.0000 | 0.0000 | `[1.0000, 1.0000]` |
| Vulnerabilidad $R_0$ / Masa Perfil 0 | 0.2509 / 89.41% | 0.0022 / 0.28% | `[0.2469, 0.2550]` / `[88.88%, 89.90%]` |
| Vulnerabilidad $R_1$ / Masa Perfil 1 | 0.4292 / 10.59% | 0.0034 / 0.28% | `[0.4230, 0.4356]` / `[10.10%, 11.12%]` |

### 3. Benchmark Look-Alike Out-of-Fold vs. Baselines (`StratifiedGroupKFold` 5 folds)

| Modelo Evaluado (Sin Traslape `CONGLOME`) | ROC-AUC OOF | PR-AUC OOF | Brier OOF | ECE OOF | KS (%) | Lift Decil 10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dummy Baseline (Prior) | 0.4958 | 0.5978 | 0.24200 | 0.04681 | 0.01% | 0.97x |
| Regresión Logística Ponderada (Baseline) | 0.8045 | 0.8645 | 0.17620 | 0.01810 | 46.86% | 1.61x |
| CatBoost Look-Alike (Crudo OOF) | 0.8279 | 0.8842 | 0.16520 | 0.00881 | 49.14% | 1.64x |
| **CatBoost + Isotónica (`FrozenEstimator`)** | **0.8260** | **0.8806** | **0.16600** | **0.00534** | **48.86%** | **1.63x** |

- En el **Decil 10 OOF** (`2,218,433` adultos), la tasa real de bancarización alcanza **98.09%** (`1.63x` lift).
- Top drivers **TreeSHAP agrupados** (sumando dummies `dominio_macro_*` antes de aplicar valor absoluto): Acceso Digital (`19.08%`), Logaritmo del Ingreso (`18.13%`), Educación (`11.82%`), Informalidad (`10.41%`), Edad (`9.72%`), Macrorregión agrupada (`7.52%`), Tenencia de RUC (`6.47%`).

### 4. Segmentación Estratégica 2D y Almacén Dimensional DuckDB (`VW_TAM_SAM_SOM_REGIONAL`)

- **Cuadrante I (Onboarding Digital Inmediato):** `1,311,015` personas (`14.80%`, IVF `220.3`, Propensión OOF `78.2%`).
- **Cuadrante II (Microfinanzas Productivas):** `3,875,211` personas (`43.75%`, IVF `268.3`, Propensión OOF `48.9%`).
- **Cuadrante III (Bancarización Asistida por Agentes):** `3,671,316` personas (`41.45%`, IVF `288.9`, Propensión OOF `20.5%`).
- **Cuadrante IV (Inclusión Social, IVF > 650):** `0` casos bajo los parámetros del óptimo `K*=2`.

| Macrorregión (`DuckDB SQL`) | Muestra Obs. | Pob. Expandida | Ingreso Medio | TAM Anual (S/ MM) | SAM C1+C2 (S/ MM) | Share Pob. SAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sierra** | 10,363 | 3,229,699 | S/ 417.47 | S/ 16,179.50 | S/ 10,772.18 | 49.77% |
| **Costa** | 8,242 | 2,164,112 | S/ 513.27 | S/ 13,329.30 | S/ 9,833.59 | 60.92% |
| **Lima Metropolitana** | 2,257 | 2,056,040 | S/ 532.92 | S/ 13,148.55 | S/ 11,578.12 | 78.30% |
| **Selva** | 7,154 | 1,407,690 | S/ 539.44 | S/ 9,112.41 | S/ 5,432.12 | 46.21% |
| **Total Nacional** | **28,016** | **8,857,542** | **S/ 487.06** | **S/ 51,769.76** | **S/ 37,616.01** | **58.55%** |

---

## Galería de Evidencia (Figuras Generadas a 300 DPI)

| Selección Multicriterio $K^*$ & MCA Baseline | Calibración Isotónica & Lift OOF | TreeSHAP Agrupado & Matriz 2D |
| :---: | :---: | :---: |
| ![Seleccion K](reports/figures/fig_k_selection.png) | ![Calibracion y Lift](reports/figures/fig_lookalike_calibration_lift.png) | ![SHAP Agrupado](reports/figures/fig_shap_importance.png) |
| ![Baselines](reports/figures/fig_lca_vs_mca_baseline.png) | ![Bootstrap](reports/figures/fig_bootstrap_validation.png) | ![Matriz 2D](reports/figures/fig_strategic_matrix_2d.png) |

---

## Estructura y Entregables Principales

- **`run_pipeline.py`:** Orquestador completo (ingesta ENAHO, StepMix, Look-Alike OOF, Bootstrap, DuckDB, HTML y PDF).
- **`src/`:** Modulos desacoplados (`enaho_2025_loader.py`, `imputation_engine.py`, `lca_vulnerability_model.py`, `lookalike_propensity_model.py`, `bootstrap_validation.py`, `explainability_and_strategy.py`, `sql_warehouse.py`, `html_dashboard_generator.py`, `pdf_research_generator.py`, `build_market_sizing_excel.py`).
- **`sql/enaho_star_schema.sql` & `reports/data/enaho_ivf_dw.duckdb`:** Esquema estrella dimensional y vistas regionales.
- **`reports/Informe_Tecnico_IVF_ENAHO2025.pdf`:** Informe técnico editorial formato PC3 (9 páginas, compilado vía Chrome Headless).
- **`reports/dashboard_ejecutivo_ivf_enaho2025.html` *(Actualización más reciente — Visual-First)*:** Generado por [`src/build_executive_html_dashboard.py`](src/build_executive_html_dashboard.py) en Chart.js (2 vistas): *Mercado TAM/SAM & Segmentación 2D* (filtros en vivo por Macrorregión, Cuadrante y Perfil LCA + 4 gráficos comerciales) y *Simulador SOM & Look-Alike* (sliders de cuota, ticket y CAC recalculando margen neto regional en vivo).
- **`reports/dashboard_ivf_enaho2025.html`:** Dashboard autónomo con Plotly.js y simulador paramétrico calibrado por Entropía de Shannon + Logit OOF.
- **`dashboards_excel/Dimensionamiento_Mercado_y_Expansion_Comercial.xlsx`:** Modelo comercial con supuestos editables de SOM (cuota de captura, ticket y productividad) desacoplados del microdato ENAHO.

---

## Reproducción en 3 Comandos

```powershell
# 1. Activar entorno virtual e instalar dependencias
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Verificar integridad sintáctica y pruebas unitarias (Cero Data Leakage + DuckDB)
.\.venv\Scripts\python.exe -m pytest tests/ -v

# 3. Ejecutar pipeline completo + libro Excel de dimensionamiento comercial + Dashboard HTML Ejecutivo
.\.venv\Scripts\python.exe run_pipeline.py; .\.venv\Scripts\python.exe src\build_market_sizing_excel.py; .\.venv\Scripts\python.exe src\build_executive_html_dashboard.py
```
