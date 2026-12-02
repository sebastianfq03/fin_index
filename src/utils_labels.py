"""
================================================================================
MÓDULO: src/utils_labels.py
UTILITARIO CENTRAL DE TRADUCCIÓN SEMÁNTICA Y ETIQUETADO DE NEGOCIO (ENAHO 2025)
================================================================================
Provee el diccionario unificado de nombres legibles de negocio para el 100% de las
variables analíticas, regresores SHAP y nombres de perfiles ordenados por vulnerabilidad.
"""

from typing import Dict
import pandas as pd


VARIABLE_BUSINESS_LABELS: Dict[str, str] = {
    "ingreso_mensual": "Ingreso Laboral Mensual (S/.)",
    "log_ingreso": "Logaritmo del Ingreso Laboral ln(Y+1)",
    "educacion_anios": "Años de Educación Formal Aprobados",
    "edad": "Edad del Adulto (Años)",
    "es_mujer": "Sexo Femenino (Jefatura / Adulta)",
    "es_jefe_hogar": "Condición de Jefe de Hogar",
    "estado_civil": "Estado Civil",
    "es_lengua_originaria": "Lengua Materna Originaria (Quechua/Aimara/Amazónica)",

    "nbi_score": "Índice de Carencias Básicas en Vivienda (NBI 0-5)",
    "tiene_colateral_propiedad": "Propiedad Inmobiliaria Inscrita en SUNARP (Colateral)",
    "tiene_titulo_sin_sunarp": "Título de Propiedad sin Registro SUNARP",
    "es_urbano": "Residencia en Área Urbana",
    "area": "Área Geográfica (Urbano vs. Rural)",
    "dominio_macro": "Macrorregión Geográfica (Lima / Costa / Sierra / Selva)",
    "tamano_poblacional": "Estrato Poblacional del Distrito",

    "acceso_digital": "Índice Compuesto de Acceso Digital (0-5)",
    "internet_hogar": "Acceso a Internet Fijo en el Hogar",
    "postpago_hogar": "Telefonía / Internet Móvil Postpago en el Hogar",
    "tiene_celular_propio": "Tenencia de Teléfono Celular Propio",
    "tiene_plan_datos": "Tenencia de Plan de Datos / Celular con Internet",
    "usa_internet": "Uso Activo de Internet",
    "usa_computadora": "Uso de Computadora o Laptop",
    "ventas_digitales": "Uso de Comercio / Ventas Digitales (E-Commerce)",

    "tiene_dni": "Tenencia de Documento Nacional de Identidad (DNI)",
    "sin_dni_barrera": "Barrera Documentaria (Sin DNI / Indocumentado)",
    "seguro_essalud": "Afiliación a Seguro de Salud EsSalud",
    "seguro_sis": "Afiliación al Seguro Integral de Salud (SIS)",

    "categoria_ocupacional": "Categoría Ocupacional Laboral",
    "tamano_empresa": "Tamaño de Empresa / Unidad Productiva",
    "tiene_ruc": "Formalización Tributaria (Cuenta con RUC)",
    "tipo_contrato": "Formalidad Contractual / Estabilidad Laboral",
    "informalidad": "Condición de Informalidad Laboral",
    "empleo_vulnerable": "Empleo Vulnerable (TFNR o Autoempleo de Subsistencia)",
    "sin_pension": "Desprotección Previsional (Sin Afiliación a ONP/AFP)",

    "acude_olla_comedor": "Inseguridad Alimentaria (Olla Común / Comedor Popular)",
    "recibe_juntos": "Beneficiario del Programa Social JUNTOS",
    "recibe_pension65": "Beneficiario del Programa Social Pensión 65",
    "recibe_bono_fise": "Beneficiario del Subsidio Energético FISE",
    "recibe_wasi_mikuna": "Beneficiario Alimentario Escolar (Wasi Mikuna)",
    "recibe_subsidio_estatal": "Recepción de Transferencias / Subsidios del Estado",
    "ahorro_juntas": "Práctica de Ahorro Informal (Juntas / Panderos)",
    "ahorro_familiares": "Ahorro Bajo Custodia de Familiares",
    "ahorro_casa": "Tenencia de Dinero en Efectivo en Casa (Alcancia)",
    "prestamo_informal": "Recurrencia a Crédito Informal (Prestamistas / Bodegas)",

    "indice_ivf": "Índice de Vulnerabilidad Financiera (IVF 0-1000)",
    "score_vulnerabilidad_base": "Score Base Objetivo de Carencias (Shannon V_i)",
    "propensity_score": "Probabilidad Calibrada de Bancarización (Look-Alike)",
    "propensity_pct": "Propensión de Bancarización (%)",
    "cuadrante_estrategico": "Segmento Estratégico de Mercado (Matriz 2D)",
    "FAC500A": "Factor de Expansión Poblacional ENAHO"
}


def get_business_label(variable_name: str) -> str:
    """Retorna la traducción de negocio para una variable técnica o dummy SHAP."""
    clean_name = variable_name.replace("$", "_").strip()
    if clean_name in VARIABLE_BUSINESS_LABELS:
        return VARIABLE_BUSINESS_LABELS[clean_name]
    if variable_name in VARIABLE_BUSINESS_LABELS:
        return VARIABLE_BUSINESS_LABELS[variable_name]

    for prefix in ["dominio_macro_", "area_", "nivel_educativo_desc_", "categoria_ocupacional_desc_"]:
        if variable_name.startswith(prefix):
            val = variable_name[len(prefix):]
            base = VARIABLE_BUSINESS_LABELS.get(prefix[:-1], prefix[:-1])
            return f"{base}: {val}"

    return clean_name.replace("_", " ").title()


def generate_profile_names(summary_df: pd.DataFrame) -> Dict[int, str]:
    """
    Asigna nombres de negocio coherentes y monótonos con el orden ascendente
    del Índice de Vulnerabilidad Financiera (Cluster 0 = menor vulnerabilidad).
    """
    ordered_clusters = summary_df.sort_values("indice_ivf", ascending=True).index.tolist()
    n_k = len(ordered_clusters)
    names: Dict[int, str] = {}
    assigned_names = set()

    for rank_pos, k in enumerate(ordered_clusters):
        ing_val = float(summary_df.loc[k, "ingreso_mensual"])
        dig_val = float(summary_df.loc[k, "acceso_digital"])
        nbi_val = float(summary_df.loc[k, "nbi_score"])
        alim_val = float(summary_df.loc[k, "acude_olla_comedor"]) if "acude_olla_comedor" in summary_df.columns else 0.0
        colat_val = float(summary_df.loc[k, "tiene_colateral_propiedad"]) if "tiene_colateral_propiedad" in summary_df.columns else 0.0
        sub_val = float(summary_df.loc[k, "recibe_subsidio_estatal"]) if "recibe_subsidio_estatal" in summary_df.columns else 0.0

        # Tier de vulnerabilidad según orden ascendente del IVF
        if rank_pos == 0:
            if dig_val >= 3.0 and ing_val >= 800:
                candidate = "Segmento Conectado de Baja Vulnerabilidad"
            else:
                candidate = "Emprendedores de Transición con Estabilidad Moderada"
        elif rank_pos == n_k - 1:
            if nbi_val >= 0.9 or sub_val >= 0.35 or alim_val >= 0.08:
                candidate = "Subsistencia Crítica con Privación Material y Protección Estatal"
            else:
                candidate = "Vulnerabilidad Severa y Baja Productividad"
        else:
            if colat_val >= 0.35 and ing_val >= 500:
                candidate = "Emprendedores Tradicionales con Colateral SUNARP"
            elif sub_val >= 0.30 or alim_val >= 0.06:
                candidate = "Hogares Informales con Dependencia Social Intermedia"
            elif dig_val >= 2.2:
                candidate = "Trabajadores Informales Digitalizados de Vulnerabilidad Media"
            elif nbi_val >= 0.6:
                candidate = "Autoempleo Rural/Periurbano con Brecha de Servicios"
            else:
                candidate = "Autoempleo Informal en Riesgo de Exclusión Media"

        counter = 2
        final_name = candidate
        while final_name in assigned_names:
            final_name = f"{candidate} ({counter})"
            counter += 1
        assigned_names.add(final_name)
        names[k] = final_name

    # Preservar el orden original de índice k = 0, ..., K-1 en el diccionario devuelto
    return {k: names[k] for k in summary_df.index.tolist()}
