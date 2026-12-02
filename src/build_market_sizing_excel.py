"""
Generador de la Herramienta de Dimensionamiento de Mercado (TAM / SAM / SOM) y Expansión Comercial Regional
Genera un archivo Excel (.xlsx) ejecutivo con:
1. Dashboard_Expansion_Mercado: Dashboard interactivo con selector de región geográfica (Nacional, Lima, Costa, Sierra, Selva),
   tarjetas KPI de TAM, SAM y SOM, tabla de priorización de cuadrantes, gráfico comercial y cálculo de fuerza de ventas.
2. Parametros_Mercado: Parámetros editables de penetración comercial, ticket promedio, spread financiero y productividad de ventas.
3. Motor_TAM_SAM_SOM: Fórmulas consolidadas de tamaño de mercado, población expandida y valor económico anual por región y cuadrante.
4. Base_Muestra_Poblacional: Muestra de 10,000 registros expandidos del estudio ENAHO 2025 con datos demográficos, socioeconómicos y productos recomendados.
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.chart import BarChart, Reference

def build_market_sizing():
    base_dir = Path(__file__).resolve().parent.parent
    data_dir = base_dir / "reports" / "data"
    output_dir = base_dir / "dashboards_excel"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "Dimensionamiento_Mercado_y_Expansion_Comercial.xlsx"

    print("Cargando base ENAHO 2025 de población no bancarizada...")
    csv_path = data_dir / "enaho_2025_no_bancarizados_ivf_scored.csv"
    df = pd.read_csv(csv_path, sep=";", encoding="latin1")
    print(f"Dataset cargado: {len(df)} registros.")

    # Mapeo de Región
    region_map = {
        "Total Nacional": 1,
        "Lima Metropolitana": 2,
        "Costa": 3,
        "Sierra": 4,
        "Selva": 5
    }

    # Resumen regional ponderado por factor Horvitz-Thompson (FAC500A)
    def _weighted_agg(grp: pd.DataFrame) -> pd.Series:
        w = grp["FAC500A"].astype(float)
        w_sum = float(w.sum()) + 1e-12
        q_col = grp["cuadrante_estrategico"] if "cuadrante_estrategico" in grp.columns else pd.Series(str(grp.name), index=grp.index)
        sam_mask = q_col.astype(str).str.startswith(("Cuadrante I:", "Cuadrante II:"))
        sam_ing_share = float((grp.loc[sam_mask, "FAC500A"] * grp.loc[sam_mask, "ingreso_mensual"]).sum()) / (
            float((grp["FAC500A"] * grp["ingreso_mensual"]).sum()) + 1e-12
        )
        return pd.Series({
            "n_obs": int(len(grp)),
            "pob_expandida": float(w_sum),
            "ingreso_prom": float((grp["ingreso_mensual"] * w).sum() / w_sum),
            "prop_prom": float((grp["propensity_score"] * w).sum() / w_sum),
            "ivf_prom": float((grp["indice_ivf"] * w).sum() / w_sum),
            "sam_ratio_q12": round(sam_ing_share, 4),
        })

    reg_summary = df.groupby("dominio_macro", group_keys=False).apply(_weighted_agg).reset_index()
    quad_summary = df.groupby("cuadrante_estrategico", group_keys=False).apply(_weighted_agg).reset_index()

    nac_w = df["FAC500A"].astype(float)
    nac_ing_mean = float((df["ingreso_mensual"] * nac_w).sum() / (nac_w.sum() + 1e-12))
    nac_sam_mask = df["cuadrante_estrategico"].astype(str).str.startswith(("Cuadrante I:", "Cuadrante II:"))
    nac_sam_ratio = round(
        float((df.loc[nac_sam_mask, "FAC500A"] * df.loc[nac_sam_mask, "ingreso_mensual"]).sum())
        / (float((df["FAC500A"] * df["ingreso_mensual"]).sum()) + 1e-12),
        4,
    )

    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    # Estilos Corporativos (Teal Executive / Market Expansion)
    c_teal_dark = "0F766E"   # Verde azulado profundo
    c_teal_mid = "0D9488"    # Verde azulado medio
    c_teal_light = "14B8A6"  # Acento
    c_zebra = "F8FAFC"
    c_input_fill = "CCFBF1"  # Input verde menta suave
    c_kpi_fill = "F0FDFA"    # Fondo tarjeta KPI
    c_green_dark = "166534"
    c_blue_dark = "1E293B"

    font_family = "Segoe UI"
    font_title = Font(name=font_family, size=15, bold=True, color="FFFFFF")
    font_subtitle = Font(name=font_family, size=10, italic=True, color="CCFBF1")
    font_sec_hdr = Font(name=font_family, size=11, bold=True, color="FFFFFF")
    font_bold = Font(name=font_family, size=10, bold=True, color="000000")
    font_regular = Font(name=font_family, size=10, color="000000")
    font_input = Font(name=font_family, size=11, bold=True, color="0F766E")
    font_kpi_val = Font(name=font_family, size=18, bold=True, color="0F766E")
    font_kpi_lbl = Font(name=font_family, size=9, bold=True, color="475569")

    thin_border_side = Side(style="thin", color="CBD5E1")
    thin_border = Border(left=thin_border_side, right=thin_border_side, top=thin_border_side, bottom=thin_border_side)
    double_bottom = Border(bottom=Side(style="double", color="0F766E"), top=thin_border_side, left=thin_border_side, right=thin_border_side)
    box_border = Border(
        left=Side(style="medium", color="0F766E"),
        right=Side(style="medium", color="0F766E"),
        top=Side(style="medium", color="0F766E"),
        bottom=Side(style="medium", color="0F766E")
    )

    # -------------------------------------------------------------
    # HOJA 2: Parametros_Mercado
    # -------------------------------------------------------------
    ws_param = wb.create_sheet(title="Parametros_Mercado")
    ws_param.views.sheetView[0].showGridLines = True

    ws_param.merge_cells("B2:F2")
    ws_param["B2"] = "PARÁMETROS DE PENETRACIÓN COMERCIAL Y DIMENSIONAMIENTO"
    ws_param["B2"].font = font_title
    ws_param["B2"].fill = PatternFill(start_color=c_teal_dark, end_color=c_teal_dark, fill_type="solid")
    ws_param["B2"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws_param.row_dimensions[2].height = 34

    ws_param["B3"] = "Supuestos para el cálculo de SOM (Mercado Objetivo Capturable), ticket de colocación y productividad comercial."
    ws_param["B3"].font = Font(name=font_family, size=9, italic=True, color="475569")

    param_headers = ["Parámetro de Expansión Comercial", "Valor", "Unidad", "Descripción y Aplicación Estratégica"]
    for col_idx, h in enumerate(param_headers, start=2):
        c = ws_param.cell(row=5, column=col_idx, value=h)
        c.font = font_sec_hdr
        c.fill = PatternFill(start_color=c_teal_mid, end_color=c_teal_mid, fill_type="solid")
        c.alignment = Alignment(horizontal="center", vertical="center")
        c.border = thin_border
    ws_param.row_dimensions[5].height = 24

    market_params = [
        ("Cuota de Penetración Objetivo sobre SAM (SOM %)", 0.12, "% capturable", "Porcentaje del mercado disponible que la fuerza comercial espera capturar en 12-24 meses."),
        ("Ticket Promedio de Captación / Saldo Inicial", 1250.0, "S/ / cliente", "Saldo promedio proyectado por cuenta de ahorro, depósito o línea de microcrédito inicial."),
        ("Margen Financiero Neto Estimado (Spread %)", 0.075, "% anual", "Margen financiero neto obtenido sobre el volumen comercial administrado (7.5% estándar microfinanzas)."),
        ("Productividad Comercial por Oficial de Negocios", 25.0, "clientes / mes", "Meta mensual de vinculación y captación de nuevos clientes por ejecutivo de ventas en terreno."),
        ("Capacidad de Atención por Agente Express / Corresponsal", 800.0, "clientes / mes", "Población atendida de forma recurrente por un punto corresponsal bancario o agente de barrio.")
    ]

    for i, (p_name, p_val, p_unit, p_desc) in enumerate(market_params, start=6):
        c_name = ws_param.cell(row=i, column=2, value=p_name)
        c_val = ws_param.cell(row=i, column=3, value=p_val)
        c_unit = ws_param.cell(row=i, column=4, value=p_unit)
        c_desc = ws_param.cell(row=i, column=5, value=p_desc)

        for cell in [c_name, c_unit, c_desc]:
            cell.font = font_regular
            cell.border = thin_border
            cell.alignment = Alignment(vertical="center")

        c_val.font = font_input
        c_val.fill = PatternFill(start_color=c_input_fill, end_color=c_input_fill, fill_type="solid")
        c_val.border = box_border
        c_val.alignment = Alignment(horizontal="right", vertical="center")

        if "%" in p_unit:
            c_val.number_format = "0.0%"
        elif "S/" in p_unit:
            c_val.number_format = "$#,##0.0"
        else:
            c_val.number_format = "#,##0"
        ws_param.row_dimensions[i].height = 22

    ws_param.column_dimensions["B"].width = 50
    ws_param.column_dimensions["C"].width = 18
    ws_param.column_dimensions["D"].width = 18
    ws_param.column_dimensions["E"].width = 65

    # -------------------------------------------------------------
    # HOJA 3: Motor_TAM_SAM_SOM
    # -------------------------------------------------------------
    ws_motor = wb.create_sheet(title="Motor_TAM_SAM_SOM")
    ws_motor.views.sheetView[0].showGridLines = True

    ws_motor.merge_cells("A1:I1")
    ws_motor["A1"] = "MOTOR DE DIMENSIONAMIENTO ECONÓMICO REGIONAL (TAM / SAM / SOM)"
    ws_motor["A1"].font = font_title
    ws_motor["A1"].fill = PatternFill(start_color=c_teal_dark, end_color=c_teal_dark, fill_type="solid")
    ws_motor["A1"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws_motor.row_dimensions[1].height = 32

    motor_headers = [
        "ID Región",
        "Región Geográfica",
        "Muestra ENAHO (Obs)",
        "Población Expandida (Pers.)",
        "Ingreso Mensual Medio (S/)",
        "TAM: Mercado Total (S/ MM)",
        "SAM: Mercado Disponible (S/ MM)",
        "SOM: Mercado Objetivo (S/ MM)",
        "Margen Financiero SOM (S/ MM)"
    ]

    for col_idx, h in enumerate(motor_headers, start=1):
        cell = ws_motor.cell(row=3, column=col_idx, value=h)
        cell.font = font_sec_hdr
        cell.fill = PatternFill(start_color=c_teal_mid, end_color=c_teal_mid, fill_type="solid")
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = thin_border
    ws_motor.row_dimensions[3].height = 28

    # Filas: 1. Total Nacional, 2. Lima Metropolitana, 3. Costa, 4. Sierra, 5. Selva
    def _reg_row(idx_id: int, label: str) -> tuple:
        if label == "Total Nacional":
            return (idx_id, label, len(df), float(df["FAC500A"].sum()), nac_ing_mean, nac_sam_ratio)
        sub = reg_summary[reg_summary["dominio_macro"] == label]
        if sub.empty:
            return (idx_id, label, 0, 0.0, 0.0, 0.0)
        r = sub.iloc[0]
        return (idx_id, label, int(r["n_obs"]), float(r["pob_expandida"]), float(r["ingreso_prom"]), float(r["sam_ratio_q12"]))

    regions_data = [
        _reg_row(1, "Total Nacional"),
        _reg_row(2, "Lima Metropolitana"),
        _reg_row(3, "Costa"),
        _reg_row(4, "Sierra"),
        _reg_row(5, "Selva"),
    ]

    for idx, (r_id, r_name, n_obs, pob_exp, ing_med, sam_share) in enumerate(regions_data, start=1):
        r_i = 3 + idx
        ws_motor.cell(row=r_i, column=1, value=r_id).alignment = Alignment(horizontal="center")
        ws_motor.cell(row=r_i, column=2, value=r_name).alignment = Alignment(horizontal="left")

        c_n = ws_motor.cell(row=r_i, column=3, value=n_obs)
        c_n.number_format = "#,##0"
        c_n.alignment = Alignment(horizontal="right")

        c_pob = ws_motor.cell(row=r_i, column=4, value=pob_exp)
        c_pob.number_format = "#,##0"
        c_pob.alignment = Alignment(horizontal="right")

        c_ing = ws_motor.cell(row=r_i, column=5, value=ing_med)
        c_ing.number_format = "$#,##0.0"
        c_ing.alignment = Alignment(horizontal="right")

        # TAM = (Población * Ingreso Ponderado * 12) / 1,000,000 (en S/ Millones anuales)
        c_tam = ws_motor.cell(row=r_i, column=6, value=f"=(D{r_i}*E{r_i}*12)/1000000")
        c_tam.number_format = "$#,##0.0"
        c_tam.alignment = Alignment(horizontal="right")

        # SAM = TAM * % Empírico Ponderado de Ingresos en Cuadrantes I y II (Onboarding + Microfinanzas)
        c_sam = ws_motor.cell(row=r_i, column=7, value=f"=F{r_i}*{sam_share:.4f}")
        c_sam.number_format = "$#,##0.0"
        c_sam.alignment = Alignment(horizontal="right")

        # SOM = SAM * Cuota Objetivo Parametros!C6
        c_som = ws_motor.cell(row=r_i, column=8, value=f"=G{r_i}*Parametros_Mercado!$C$6")
        c_som.number_format = "$#,##0.0"
        c_som.alignment = Alignment(horizontal="right")

        # Margen Financiero SOM = SOM * Spread Parametros!C8
        c_mg = ws_motor.cell(row=r_i, column=9, value=f"=H{r_i}*Parametros_Mercado!$C$8")
        c_mg.number_format = "$#,##0.0"
        c_mg.alignment = Alignment(horizontal="right")

        for c_k in range(1, 10):
            cell = ws_motor.cell(row=r_i, column=c_k)
            cell.font = font_bold if r_id == 1 else font_regular
            cell.border = thin_border
            if r_id == 1:
                cell.fill = PatternFill(start_color="E6FFFA", end_color="E6FFFA", fill_type="solid")
            elif idx % 2 == 0:
                cell.fill = PatternFill(start_color=c_zebra, end_color=c_zebra, fill_type="solid")
        ws_motor.row_dimensions[r_i].height = 22

    for c_letter in ["A", "C", "E"]:
        ws_motor.column_dimensions[c_letter].width = 16
    ws_motor.column_dimensions["B"].width = 24
    for c_letter in ["D", "F", "G", "H", "I"]:
        ws_motor.column_dimensions[c_letter].width = 22

    # -------------------------------------------------------------
    # HOJA 1: Dashboard_Expansion_Mercado
    # -------------------------------------------------------------
    ws_dash = wb.create_sheet(title="Dashboard_Expansion_Mercado", index=0)
    ws_dash.views.sheetView[0].showGridLines = False

    # Header Principal
    ws_dash.merge_cells("B2:L3")
    dash_title = ws_dash["B2"]
    dash_title.value = "MARKET SIZING & REGIONAL EXPANSION — TAM / SAM / SOM"
    dash_title.font = font_title
    dash_title.fill = PatternFill(start_color=c_teal_dark, end_color=c_teal_dark, fill_type="solid")
    dash_title.alignment = Alignment(horizontal="center", vertical="center")

    ws_dash.merge_cells("B4:L4")
    dash_sub = ws_dash["B4"]
    dash_sub.value = "Dimensionamiento del Mercado No Bancarizado y Estrategia de Expansión Comercial (INEI - ENAHO 2025)"
    dash_sub.font = font_subtitle
    dash_sub.fill = PatternFill(start_color=c_blue_dark, end_color=c_blue_dark, fill_type="solid")
    dash_sub.alignment = Alignment(horizontal="center", vertical="center")
    ws_dash.row_dimensions[2].height = 24
    ws_dash.row_dimensions[3].height = 24
    ws_dash.row_dimensions[4].height = 20

    # Selector de Región en celda interactiva
    ws_dash.merge_cells("B6:C6")
    ws_dash["B6"] = "MACRO-REGIÓN OBJETIVO:"
    ws_dash["B6"].font = font_bold
    ws_dash["B6"].fill = PatternFill(start_color="E2E8F0", end_color="E2E8F0", fill_type="solid")
    ws_dash["B6"].alignment = Alignment(horizontal="center", vertical="center")
    ws_dash["B6"].border = thin_border

    c_reg_id = ws_dash["D6"]
    c_reg_id.value = 1  # 1 = Total Nacional
    c_reg_id.font = Font(name=font_family, size=13, bold=True, color=c_teal_dark)
    c_reg_id.fill = PatternFill(start_color=c_input_fill, end_color=c_input_fill, fill_type="solid")
    c_reg_id.border = box_border
    c_reg_id.alignment = Alignment(horizontal="center", vertical="center")

    ws_dash.merge_cells("E6:H6")
    c_reg_desc = ws_dash["E6"]
    c_reg_desc.value = '=VLOOKUP(D6, Motor_TAM_SAM_SOM!A4:B8, 2, FALSE)'
    c_reg_desc.font = Font(name=font_family, size=11, bold=True, color="1E293B")
    c_reg_desc.fill = PatternFill(start_color="F1F5F9", end_color="F1F5F9", fill_type="solid")
    c_reg_desc.alignment = Alignment(vertical="center", indent=1)
    c_reg_desc.border = thin_border

    ws_dash.merge_cells("I6:L6")
    ws_dash["I6"] = "Ingrese 1 (Nacional), 2 (Lima), 3 (Costa), 4 (Sierra) o 5 (Selva) para enfocar el dimensionamiento regional."
    ws_dash["I6"].font = Font(name=font_family, size=8.5, italic=True, color="475569")
    ws_dash["I6"].alignment = Alignment(vertical="center", indent=1)
    ws_dash.row_dimensions[6].height = 28

    # 4 TARJETAS KPI (TAM, SAM, SOM, POBLACIÓN)
    # Tarjeta 1: TAM
    ws_dash.merge_cells("B8:C8")
    ws_dash["B8"] = "TAM: MERCADO TOTAL (ANUAL)"
    ws_dash["B8"].font = font_kpi_lbl
    ws_dash["B8"].fill = PatternFill(start_color="E2E8F0", end_color="E2E8F0", fill_type="solid")
    ws_dash["B8"].alignment = Alignment(horizontal="center")

    ws_dash.merge_cells("B9:C10")
    k1 = ws_dash["B9"]
    k1.value = '=VLOOKUP(D6, Motor_TAM_SAM_SOM!A4:I8, 6, FALSE)'
    k1.font = font_kpi_val
    k1.number_format = "$#,##0.0"
    k1.alignment = Alignment(horizontal="center", vertical="center")
    k1.fill = PatternFill(start_color=c_kpi_fill, end_color=c_kpi_fill, fill_type="solid")
    for r in range(8, 11):
        for c in range(2, 4):
            ws_dash.cell(row=r, column=c).border = thin_border

    # Tarjeta 2: SAM
    ws_dash.merge_cells("E8:F8")
    ws_dash["E8"] = "SAM: MERCADO DISPONIBLE"
    ws_dash["E8"].font = font_kpi_lbl
    ws_dash["E8"].fill = PatternFill(start_color="E2E8F0", end_color="E2E8F0", fill_type="solid")
    ws_dash["E8"].alignment = Alignment(horizontal="center")

    ws_dash.merge_cells("E9:F10")
    k2 = ws_dash["E9"]
    k2.value = '=VLOOKUP(D6, Motor_TAM_SAM_SOM!A4:I8, 7, FALSE)'
    k2.font = font_kpi_val
    k2.number_format = "$#,##0.0"
    k2.alignment = Alignment(horizontal="center", vertical="center")
    k2.fill = PatternFill(start_color=c_kpi_fill, end_color=c_kpi_fill, fill_type="solid")
    for r in range(8, 11):
        for c in range(5, 7):
            ws_dash.cell(row=r, column=c).border = thin_border

    # Tarjeta 3: SOM
    ws_dash.merge_cells("H8:I8")
    ws_dash["H8"] = "SOM: META OBJETIVO (12-24M)"
    ws_dash["H8"].font = font_kpi_lbl
    ws_dash["H8"].fill = PatternFill(start_color="E2E8F0", end_color="E2E8F0", fill_type="solid")
    ws_dash["H8"].alignment = Alignment(horizontal="center")

    ws_dash.merge_cells("H9:I10")
    k3 = ws_dash["H9"]
    k3.value = '=VLOOKUP(D6, Motor_TAM_SAM_SOM!A4:I8, 8, FALSE)'
    k3.font = Font(name=font_family, size=18, bold=True, color=c_green_dark)
    k3.number_format = "$#,##0.0"
    k3.alignment = Alignment(horizontal="center", vertical="center")
    k3.fill = PatternFill(start_color="F2F8F4", end_color="F2F8F4", fill_type="solid")
    for r in range(8, 11):
        for c in range(8, 10):
            ws_dash.cell(row=r, column=c).border = thin_border

    # Tarjeta 4: Población Expandida
    ws_dash.merge_cells("K8:L8")
    ws_dash["K8"] = "POBLACIÓN NO BANCARIZADA"
    ws_dash["K8"].font = font_kpi_lbl
    ws_dash["K8"].fill = PatternFill(start_color="E2E8F0", end_color="E2E8F0", fill_type="solid")
    ws_dash["K8"].alignment = Alignment(horizontal="center")

    ws_dash.merge_cells("K9:L10")
    k4 = ws_dash["K9"]
    k4.value = '=VLOOKUP(D6, Motor_TAM_SAM_SOM!A4:I8, 4, FALSE)'
    k4.font = font_kpi_val
    k4.number_format = "#,##0"
    k4.alignment = Alignment(horizontal="center", vertical="center")
    k4.fill = PatternFill(start_color=c_kpi_fill, end_color=c_kpi_fill, fill_type="solid")
    for r in range(8, 11):
        for c in range(11, 13):
            ws_dash.cell(row=r, column=c).border = thin_border

    # TABLA DE CUADRANTES ESTRATÉGICOS EN EL DASHBOARD
    ws_dash.merge_cells("B12:H12")
    ws_dash["B12"] = "SEGMENTACIÓN ESTRATÉGICA Y PRIORIZACIÓN DE MERCADO"
    ws_dash["B12"].font = font_sec_hdr
    ws_dash["B12"].fill = PatternFill(start_color=c_teal_mid, end_color=c_teal_mid, fill_type="solid")
    ws_dash["B12"].alignment = Alignment(horizontal="left", indent=1)

    dash_headers = ["Cuadrante", "Población Expandida", "Ingreso Medio", "TAM Anual (S/ MM)", "Producto Recomendado", "Canal Comercial"]
    col_spans = [("B", "C"), ("D", "D"), ("E", "E"), ("F", "F"), ("G", "G"), ("H", "H")]
    
    for c_i, (h, (c1, c2)) in enumerate(zip(dash_headers, col_spans), start=2):
        if c1 != c2:
            ws_dash.merge_cells(f"{c1}13:{c2}13")
        c = ws_dash[f"{c1}13"]
        c.value = h
        c.font = font_bold
        c.fill = PatternFill(start_color="E2E8F0", end_color="E2E8F0", fill_type="solid")
        c.alignment = Alignment(horizontal="center")
        c.border = thin_border
    ws_dash.row_dimensions[13].height = 22

    quadrant_catalog = [
        ("Cuadrante I: Onboarding Digital Inmediato", "Cuenta Digital + Billetera Móvil (Yape/Plin)", "App Móvil / Web"),
        ("Cuadrante II: Microfinanzas Productivas", "Crédito MYPE / Capital de Trabajo", "Agencia Express / Terreno"),
        ("Cuadrante III: Bancarización Asistida por Agentes", "Cuenta Simple + Microseguro Familiar", "Agente Corresponsal"),
        ("Cuadrante IV: Inclusión Social Prioritaria", "Regularización DNI + Transferencias", "Módulos MIDIS / Banco de la Nación"),
    ]
    quad_lookup = quad_summary.set_index("cuadrante_estrategico").to_dict(orient="index")
    quadrants_info = []
    for q_name, q_prod, q_chan in quadrant_catalog:
        row_q = quad_lookup.get(q_name, {})
        q_pob = int(round(row_q.get("pob_expandida", 0.0)))
        q_ing = round(float(row_q.get("ingreso_prom", 0.0)), 1)
        quadrants_info.append((q_name, q_pob, q_ing, q_prod, q_chan))

    for q_i, (q_name, q_pob, q_ing, q_prod, q_chan) in enumerate(quadrants_info, start=14):
        ws_dash.merge_cells(f"B{q_i}:C{q_i}")
        ws_dash[f"B{q_i}"] = q_name
        ws_dash[f"B{q_i}"].font = font_bold
        ws_dash[f"B{q_i}"].alignment = Alignment(vertical="center", indent=1)
        ws_dash[f"B{q_i}"].border = thin_border

        c_p = ws_dash[f"D{q_i}"]
        c_p.value = q_pob
        c_p.number_format = "#,##0"
        c_p.alignment = Alignment(horizontal="right", vertical="center")
        c_p.border = thin_border

        c_in = ws_dash[f"E{q_i}"]
        c_in.value = q_ing
        c_in.number_format = "$#,##0"
        c_in.alignment = Alignment(horizontal="right", vertical="center")
        c_in.border = thin_border

        c_tam_q = ws_dash[f"F{q_i}"]
        c_tam_q.value = f"=(D{q_i}*E{q_i}*12)/1000000"
        c_tam_q.number_format = "$#,##0.0"
        c_tam_q.alignment = Alignment(horizontal="right", vertical="center")
        c_tam_q.border = thin_border
        c_tam_q.font = font_bold

        ws_dash[f"G{q_i}"] = q_prod
        ws_dash[f"G{q_i}"].font = font_regular
        ws_dash[f"G{q_i}"].alignment = Alignment(vertical="center", indent=1)
        ws_dash[f"G{q_i}"].border = thin_border

        ws_dash[f"H{q_i}"] = q_chan
        ws_dash[f"H{q_i}"].font = font_regular
        ws_dash[f"H{q_i}"].alignment = Alignment(vertical="center", indent=1)
        ws_dash[f"H{q_i}"].border = thin_border
        ws_dash.row_dimensions[q_i].height = 22

    # TABLA DE DIMENSIONAMIENTO DE FUERZA COMERCIAL Y RED DE DISTRIBUCIÓN
    ws_dash.merge_cells("J12:L12")
    ws_dash["J12"] = "DIMENSIONAMIENTO DE RED COMERCIAL"
    ws_dash["J12"].font = font_sec_hdr
    ws_dash["J12"].fill = PatternFill(start_color=c_teal_mid, end_color=c_teal_mid, fill_type="solid")
    ws_dash["J12"].alignment = Alignment(horizontal="center")

    ws_dash.merge_cells("J13:L13")
    ws_dash["J13"] = "Fuerza de ventas y agentes requeridos para capturar la cuota SOM"
    ws_dash["J13"].font = Font(name=font_family, size=8.5, italic=True)
    ws_dash["J13"].alignment = Alignment(horizontal="center")

    network_sizing = [
        ("Clientes Objetivo a Capturar (SOM)", "=(H9*1000000)/Parametros_Mercado!C7", "#,##0"),
        ("Oficiales de Microfinanzas Requeridos", "=L14/(Parametros_Mercado!C9*12)", "#,##0"),
        ("Puntos Corresponsales / Agentes Sugeridos", "=L14/Parametros_Mercado!C10", "#,##0"),
        ("Margen Financiero Anual Proyectado (S/ MM)", "=VLOOKUP(D6, Motor_TAM_SAM_SOM!A4:I8, 9, FALSE)", "$#,##0.0")
    ]

    for idx_n, (n_lbl, n_form, n_fmt) in enumerate(network_sizing, start=14):
        ws_dash.merge_cells(f"J{idx_n}:K{idx_n}")
        c_lbl = ws_dash[f"J{idx_n}"]
        c_lbl.value = n_lbl
        c_lbl.font = font_bold if "Margen" in n_lbl else font_regular
        c_lbl.alignment = Alignment(vertical="center", indent=1)
        c_lbl.border = thin_border

        c_v = ws_dash[f"L{idx_n}"]
        c_v.value = n_form
        c_v.font = font_bold
        c_v.number_format = n_fmt
        c_v.alignment = Alignment(horizontal="right", vertical="center")
        c_v.border = thin_border
        if "Margen" in n_lbl:
            c_v.fill = PatternFill(start_color="E6FFFA", end_color="E6FFFA", fill_type="solid")
            c_lbl.fill = PatternFill(start_color="E6FFFA", end_color="E6FFFA", fill_type="solid")
        ws_dash.row_dimensions[idx_n].height = 22

    # GRÁFICO DE BARRAS: Potencial TAM por Cuadrante Estratégico
    chart = BarChart()
    chart.type = "col"
    chart.style = 10
    chart.title = "Potencial de Mercado TAM por Cuadrante Estratégico (S/ MM)"
    chart.y_axis.title = "Masa Anual de Ingresos (S/ MM)"
    chart.x_axis.title = "Cuadrante Estratégico"
    chart.width = 18
    chart.height = 10

    max_q_row = 13 + len(quadrants_info)
    data_ref = Reference(ws_dash, min_col=6, min_row=13, max_col=6, max_row=max_q_row)
    cats_ref = Reference(ws_dash, min_col=2, min_row=14, max_row=max_q_row)
    chart.add_data(data_ref, titles_from_data=True)
    chart.set_categories(cats_ref)
    ws_dash.add_chart(chart, "B20")

    ws_dash.column_dimensions["A"].width = 3
    ws_dash.column_dimensions["B"].width = 18
    ws_dash.column_dimensions["C"].width = 16
    ws_dash.column_dimensions["D"].width = 18
    ws_dash.column_dimensions["E"].width = 16
    ws_dash.column_dimensions["F"].width = 20
    ws_dash.column_dimensions["G"].width = 36
    ws_dash.column_dimensions["H"].width = 24
    ws_dash.column_dimensions["I"].width = 4
    ws_dash.column_dimensions["J"].width = 20
    ws_dash.column_dimensions["K"].width = 16
    ws_dash.column_dimensions["L"].width = 18

    # -------------------------------------------------------------
    # HOJA 4: Base_Muestra_Poblacional (Muestra representativa de 10,000 registros)
    # -------------------------------------------------------------
    ws_base = wb.create_sheet(title="Base_Muestra_Poblacional")
    ws_base.views.sheetView[0].showGridLines = True

    base_cols = [
        "ID_HOGAR",
        "MACRO_REGION",
        "EDAD",
        "ES_MUJER",
        "ES_JEFE_HOGAR",
        "FACTOR_EXPANSION",
        "INGRESO_MENSUAL",
        "NIVEL_EDUCATIVO",
        "INFORMALIDAD",
        "ACCESO_DIGITAL",
        "INDICE_IVF",
        "PROPENSITY_SCORE",
        "CUADRANTE_ESTRATEGICO",
        "PRODUCTO_RECOMENDADO",
        "CANAL_PRIORITARIO"
    ]

    for col_idx, col_name in enumerate(base_cols, start=1):
        cell = ws_base.cell(row=1, column=col_idx, value=col_name)
        cell.font = font_sec_hdr
        cell.fill = PatternFill(start_color=c_teal_dark, end_color=c_teal_dark, fill_type="solid")
        cell.alignment = Alignment(horizontal="center", vertical="center")
    ws_base.row_dimensions[1].height = 25

    sample_size = min(10000, len(df))
    df_sample = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
    print(f"Escribiendo muestra representativa de {sample_size} registros de la ENAHO 2025...")

    for r_i, (_, row_data) in enumerate(df_sample.iterrows(), start=2):
        ws_base.cell(row=r_i, column=1, value=int(row_data["CONGLOME"]))
        ws_base.cell(row=r_i, column=2, value=str(row_data["dominio_macro"]))
        ws_base.cell(row=r_i, column=3, value=float(row_data["edad"]) if pd.notnull(row_data["edad"]) else None)
        ws_base.cell(row=r_i, column=4, value="Mujer" if row_data["es_mujer"] == 1 else "Hombre")
        ws_base.cell(row=r_i, column=5, value="Jefe" if row_data["es_jefe_hogar"] == 1 else "Miembro")
        
        c_fac = ws_base.cell(row=r_i, column=6, value=float(row_data["FAC500A"]))
        c_fac.number_format = "#,##0.0"

        c_ing = ws_base.cell(row=r_i, column=7, value=float(row_data["ingreso_mensual"]))
        c_ing.number_format = "$#,##0"

        ws_base.cell(row=r_i, column=8, value=str(row_data["nivel_educativo_desc"]))
        ws_base.cell(row=r_i, column=9, value="Informal" if row_data["informalidad"] == 1 else "Formal")
        ws_base.cell(row=r_i, column=10, value="Con Acceso" if row_data["acceso_digital"] == 1 else "Sin Acceso")

        c_ivf = ws_base.cell(row=r_i, column=11, value=float(row_data["indice_ivf"]))
        c_ivf.number_format = "0.0"

        c_prop = ws_base.cell(row=r_i, column=12, value=float(row_data["propensity_score"]))
        c_prop.number_format = "0.0%"

        ws_base.cell(row=r_i, column=13, value=str(row_data["cuadrante_estrategico"]))
        ws_base.cell(row=r_i, column=14, value=str(row_data["producto_recomendado"]))
        ws_base.cell(row=r_i, column=15, value=str(row_data["canal_prioritario"]))

        if r_i % 2 == 0:
            for c_k in range(1, 16):
                ws_base.cell(row=r_i, column=c_k).fill = PatternFill(start_color=c_zebra, end_color=c_zebra, fill_type="solid")

    ws_base.auto_filter.ref = f"A1:O{sample_size+1}"
    for col_l in ["A", "B", "C", "D", "E", "F", "G", "I", "J", "K", "L"]:
        ws_base.column_dimensions[col_l].width = 16
    for col_l in ["H", "M", "N", "O"]:
        ws_base.column_dimensions[col_l].width = 32

    print("Guardando libro Excel de Dimensionamiento de Mercado...")
    wb.save(output_file)
    print(f"Libro guardado exitosamente en: {output_file}")
    return output_file

if __name__ == "__main__":
    build_market_sizing()
