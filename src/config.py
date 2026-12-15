"""
Configuración central del MVP.

Todas las decisiones metodológicas (semilla, umbrales, metales del índice,
variables excluidas por fuga de datos, fondo geoquímico) viven aquí para que
sean auditables y reproducibles desde un solo lugar.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Rutas
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
CONFIG_DIR = ROOT / "config"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
TABLES = REPORTS / "tables"
LOGS = REPORTS / "logs"
MODELS_DIR = ROOT / "models"

for _d in (DATA_RAW, DATA_INTERIM, DATA_PROCESSED, CONFIG_DIR, FIGURES, TABLES, LOGS, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

#: Ruta del CSV crudo del OEFA. Se puede sobreescribir con la variable de
#: entorno ``OEFA_CSV`` (útil si el archivo pesa y no se quiere copiar).
RAW_CSV = Path(os.environ.get("OEFA_CSV", DATA_RAW / "Monitoreos_SEDIMENTO.csv"))

#: ZIP del catastro minero (shapefiles UTM 17S/18S/19S). Se puede sobreescribir
#: con la variable de entorno ``CMI_ZIP``.
CMI_ZIP = Path(os.environ.get("CMI_ZIP", DATA_RAW / "CMI_WGS84.zip"))

# --------------------------------------------------------------------------
# Alcance del análisis: Moquegua (MVP original) o todo el Perú
# --------------------------------------------------------------------------
#: Cada alcance define el filtro departamental, la caja UTM de validación, las
#: zonas UTM esperadas y el subdirectorio donde se guardan sus artefactos.
#: Moquegua conserva las rutas históricas; Perú escribe en subcarpetas ``peru``
#: para no sobrescribir nada del MVP original.
ALCANCES = {
    "moquegua": {
        "nombre": "Moquegua",
        "titulo": "Moquegua",
        "departamento": "MOQUEGUA",
        "filtrar_departamento": True,
        "utm_bbox": {"este": (200_000, 450_000), "norte": (8_000_000, 8_300_000)},
        "zonas_utm": [19],
        "grid_con_zona": False,
        "columna_territorio": "DISTRITO",
        "utm_etiqueta": "UTM 19S",
        "subdir": None,
    },
    "peru": {
        "nombre": "Perú",
        "titulo": "Perú",
        "departamento": None,
        "filtrar_departamento": False,
        # Caja amplia: el Perú continental abarca latitudes ~0–18.5° S y
        # longitudes ~81–69° O, en las zonas UTM 17S, 18S y 19S.
        "utm_bbox": {"este": (100_000, 900_000), "norte": (0, 10_000_000)},
        "zonas_utm": [17, 18, 19],
        "grid_con_zona": True,
        "columna_territorio": "DEPARTAMENTO",
        "utm_etiqueta": "UTM 17S/18S/19S",
        "subdir": "peru",
    },
}

ALCANCE = "moquegua"

#: Metadatos del alcance activo (se completan con ``configurar_alcance``).
ALCANCE_SPEC = dict(ALCANCES[ALCANCE])


def configurar_alcance(alcance: str = "moquegua") -> dict:
    """
    Activa un alcance y reasigna las rutas de salida de forma consistente.

    Se llama al inicio de ``run_pipeline.py``. Como todos los módulos leen
    ``cfg.DATA_PROCESSED``, ``cfg.TABLES``, etc. en tiempo de ejecución, basta
    con reasignar los globales para que todo el pipeline escriba en el lugar
    correcto sin duplicar código.
    """
    global ALCANCE, ALCANCE_SPEC, DEPARTAMENTO_OBJETIVO, UTM_BBOX, ZONAS_UTM
    global GRID_CON_ZONA, DATA_INTERIM, DATA_PROCESSED, CONFIG_DIR, REPORTS
    global FIGURES, TABLES, LOGS, MODELS_DIR

    clave = (alcance or "moquegua").strip().lower()
    if clave not in ALCANCES:
        raise ValueError(
            f"Alcance desconocido: {alcance!r}. Opciones: {sorted(ALCANCES)}"
        )

    spec = ALCANCES[clave]
    ALCANCE = clave
    ALCANCE_SPEC = dict(spec)
    DEPARTAMENTO_OBJETIVO = spec["departamento"]
    UTM_BBOX = dict(spec["utm_bbox"])
    ZONAS_UTM = list(spec["zonas_utm"])
    GRID_CON_ZONA = bool(spec["grid_con_zona"])

    sub = spec["subdir"]
    if sub:
        DATA_INTERIM = ROOT / "data" / "interim" / sub
        DATA_PROCESSED = ROOT / "data" / "processed" / sub
        CONFIG_DIR = ROOT / "config" / sub
        REPORTS = ROOT / "reports" / sub
        MODELS_DIR = ROOT / "models" / sub
    else:
        DATA_INTERIM = ROOT / "data" / "interim"
        DATA_PROCESSED = ROOT / "data" / "processed"
        CONFIG_DIR = ROOT / "config"
        REPORTS = ROOT / "reports"
        MODELS_DIR = ROOT / "models"

    FIGURES = REPORTS / "figures"
    TABLES = REPORTS / "tables"
    LOGS = REPORTS / "logs"

    for _d in (DATA_INTERIM, DATA_PROCESSED, CONFIG_DIR, FIGURES, TABLES, LOGS, MODELS_DIR):
        _d.mkdir(parents=True, exist_ok=True)

    return spec


# --------------------------------------------------------------------------
# Reproducibilidad
# --------------------------------------------------------------------------
SEED = 42
SEEDS = [42, 7, 2026, 1234, 99]
N_FOLDS = 5
N_BOOTSTRAP = 1000

# --------------------------------------------------------------------------
# Filtros de dominio
# --------------------------------------------------------------------------
#: Filtros de dominio del alcance activo (Moquegua por defecto).
DEPARTAMENTO_OBJETIVO = ALCANCE_SPEC["departamento"]
MATRIZ_OBJETIVO = "Sedimento"

#: Caja envolvente aproximada en UTM del alcance activo. Se usa para validar
#: coordenadas; los registros fuera de rango se marcan, no se eliminan.
UTM_BBOX = dict(ALCANCE_SPEC["utm_bbox"])
#: Zonas UTM que cubre el alcance (Perú usa 17, 18 y 19).
ZONAS_UTM = list(ALCANCE_SPEC["zonas_utm"])
#: Si es True, ``GRID_5KM`` incluye la zona UTM (``18_74_1633``) para evitar
#: colisiones entre celdas de zonas distintas.
GRID_CON_ZONA = bool(ALCANCE_SPEC["grid_con_zona"])

# --------------------------------------------------------------------------
# Calidad de datos
# --------------------------------------------------------------------------
#: Un parámetro entra al análisis descriptivo si tiene al menos esta cobertura.
COBERTURA_MIN_ANALISIS = 0.10
#: Un parámetro entra al modelo supervisado si tiene al menos esta cobertura.
COBERTURA_MIN_MODELO = 0.60
#: Una muestra se conserva si tiene al menos esta fracción de los parámetros
#: retenidos para modelado.
COBERTURA_MIN_MUESTRA = 0.50
#: Parámetros con más de este % de valores censurados se tratan como binarios.
UMBRAL_CENSURA_BINARIA = 0.80

# --------------------------------------------------------------------------
# Tratamiento de valores bajo el límite de detección (LD)
# --------------------------------------------------------------------------
#: Método principal del MVP (guía, paso 3).
METODO_CENSURA = "ld_medio"  # ld_medio | ld_raiz2 | ld_superior
FACTORES_CENSURA = {"ld_medio": 0.5, "ld_raiz2": 0.5 ** 0.5, "ld_superior": 1.0}

# --------------------------------------------------------------------------
# Diseño analítico: índice de riesgo y fuga de datos
# --------------------------------------------------------------------------
#: Metales que COMPONEN el índice de riesgo (PLI / Igeo / RI).
#: Se eligen porque son los que tienen guía CCME ISQG/PEL disponible.
METALES_INDICE = ["Arsénico", "Cadmio", "Cromo", "Cobre", "Mercurio", "Níquel", "Plomo", "Zinc"]

#: Factores de respuesta tóxica de Hakanson (1980) para el riesgo ecológico.
FACTORES_TOXICOS = {
    "Arsénico": 10, "Cadmio": 30, "Cromo": 2, "Cobre": 5,
    "Mercurio": 40, "Níquel": 5, "Plomo": 5, "Zinc": 1,
}

#: Abundancia media en la corteza continental (Turekian & Wedepohl, 1961),
#: en mg/kg. Se usa solo como análisis de sensibilidad del fondo.
FONDO_CORTEZA = {
    "Arsénico": 1.8, "Cadmio": 0.2, "Cromo": 90.0, "Cobre": 45.0,
    "Mercurio": 0.08, "Níquel": 68.0, "Plomo": 20.0, "Zinc": 95.0,
}

#: Percentil local usado como fondo geoquímico (Bn) en el escenario principal.
PERCENTIL_FONDO = 25
PERCENTILES_SENSIBILIDAD = [10, 25, 50]

#: Columnas que NUNCA pueden ser features porque definen el target.
#: Es la barrera anti-fuga de datos; se verifica en tests/test_no_leakage.py.
COLUMNAS_PROHIBIDAS_FEATURES = {
    "PLI", "PLI_log", "RI", "RI_log", "riesgo_alto", "riesgo_alto_pel",
    "n_metales_sobre_isqg", "n_metales_sobre_pel", "clase_riesgo",
    "igeo_max", "igeo_medio", "cf_max", "cf_medio", "score_metalico",
    "excede_pel", "excede_isqg",
}

#: Grupos espaciales para la validación cruzada (evita fuga espacial).
COLUMNA_GRUPO = "PUNTO_NORMALIZADO"
#: Unidad espacial usada para el historial y la agregación. Parametrizable
#: para sustituir la rejilla de 5 km por otra escala en el futuro.
COLUMNA_UNIDAD_ESPACIAL = "GRID_5KM"
#: Peso del previo global al contraer la tasa histórica de la unidad espacial.
HISTORIAL_K = 10
#: Grupos alternativos que se reportan como análisis de sensibilidad.
COLUMNAS_GRUPO_ALTERNATIVAS = ["PUNTO_NORMALIZADO", "DISTRITO", "CUENCA"]

# --------------------------------------------------------------------------
# Modelado
# --------------------------------------------------------------------------
TAREA_PRINCIPAL = "regresion_pli"
TAREAS = {
    "regresion_pli": {
        "tipo": "regresion",
        "target": "PLI_log",
        "descripcion": "log1p(PLI) de 8 metales con guía CCME, predicho con variables que no componen el índice",
    },
    "clasificacion_riesgo": {
        "tipo": "clasificacion",
        "target": "excede_pel",
        #: Modelo de priorización: solo entradas disponibles antes del laboratorio.
        "prelab": True,
        "historial": True,
        "descripcion": (
            "Probabilidad de exceder el PEL de al menos un metal, estimada con "
            "variables previas al análisis de laboratorio e historial de la unidad"
        ),
    },
}

#: Hold-out temporal: se entrena con años <= corte y se prueba con los recientes.
ANIO_CORTE_TEMPORAL = 2023

# --------------------------------------------------------------------------
# Figuras
# --------------------------------------------------------------------------
DPI = 150
FIG_FORMAT = "png"
PALETA_RIESGO = ["#2c7bb6", "#abd9e9", "#ffffbf", "#fdae61", "#d7191c"]
