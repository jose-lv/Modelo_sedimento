"""
Construye ``reports/peru/INFORME_PROYECTO.md`` y su versión HTML a partir de
los artefactos del pipeline con ``--alcance peru``.

El informe de Moquegua se conserva intacto. Este documento explica el mismo
MVP aplicado a **todas** las muestras de sedimento del OEFA, con el fondo
geoquímico nacional y una comparación honesta frente al caso Moquegua.

Uso:
    python reports/build_informe_peru.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reports.build_informe_html import build  # noqa: E402

REPORTS = ROOT / "reports" / "peru"
TABLES = REPORTS / "tables"
PROCESSED = ROOT / "data" / "processed" / "peru"
MD = REPORTS / "INFORME_PROYECTO.md"
HTML = REPORTS / "INFORME_PROYECTO.html"


def _csv(nombre: str) -> pd.DataFrame:
    ruta = TABLES / nombre
    if not ruta.exists():
        return pd.DataFrame()
    return pd.read_csv(ruta, encoding="utf-8-sig")


def _json(nombre: str) -> dict:
    ruta = TABLES / nombre
    if not ruta.exists():
        return {}
    try:
        return json.loads(ruta.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _tabla(df: pd.DataFrame, columnas: list[str] | None = None,
           redondear: int = 3) -> str:
    if df is None or df.empty:
        return "_(sin datos)_"
    d = df.copy()
    if columnas:
        d = d[[c for c in columnas if c in d.columns]]
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].round(redondear)
    return d.to_markdown(index=False)


def _fmt(x, dec: int = 2) -> str:
    try:
        if pd.isna(x):
            return "s/d"
        return f"{float(x):.{dec}f}"
    except (TypeError, ValueError):
        return "s/d"


def _pct(x, dec: int = 1) -> str:
    try:
        if pd.isna(x):
            return "s/d"
        return f"{100 * float(x):.{dec}f} %"
    except (TypeError, ValueError):
        return "s/d"


def _mejor(metricas: pd.DataFrame, columna: str) -> pd.Series | None:
    if metricas.empty or columna not in metricas.columns:
        return None
    return metricas.sort_values(columna, ascending=False).iloc[0]


def _holdout(nombre: str, metrica: str) -> tuple[str, float]:
    h = _csv(nombre)
    if h.empty or metrica not in h.columns:
        return "s/d", float("nan")
    fila = h.sort_values(metrica, ascending=False).iloc[0]
    return str(fila.get("modelo", "s/d")), float(fila[metrica])


def construir_markdown() -> str:
    riesgo = pd.read_csv(PROCESSED / "dataset_riesgo.csv", encoding="utf-8-sig")
    cobertura = _csv("cobertura_parametros.csv")
    log_limpieza = _csv("log_limpieza.csv")
    log_filtros = _csv("log_filtros_carga.csv")
    zonas = _csv("zonas_criticas.csv")
    ranking = _csv("ranking_puntos_criticos.csv")
    perfil = _csv("perfil_clusters.csv")
    patrones = _json("resumen_patrones.json")
    patrones_df = pd.read_csv(PROCESSED / "patrones.csv", encoding="utf-8-sig") \
        if (PROCESSED / "patrones.csv").exists() else pd.DataFrame()
    n_anomalias = (
        int(patrones_df["es_anomalia"].sum())
        if not patrones_df.empty and "es_anomalia" in patrones_df.columns else "s/d"
    )
    sens_fondo = _csv("sensibilidad_fondo.csv")
    shap = _csv("shap_importancia_regresion_pli.csv")
    metricas_reg = _csv("metricas_cv_regresion_pli.csv")
    metricas_cla = _csv("metricas_cv_clasificacion_riesgo.csv")

    n = len(riesgo)
    puntos = int(riesgo["PUNTO_NORMALIZADO"].nunique())
    regiones = int(riesgo["DEPARTAMENTO"].nunique())
    distritos = int(riesgo["DISTRITO"].nunique())
    anio_min = int(pd.to_numeric(riesgo["ANIO"], errors="coerce").min())
    anio_max = int(pd.to_numeric(riesgo["ANIO"], errors="coerce").max())
    pli_med = float(riesgo["PLI"].median())
    pct_pli = float(riesgo["PLI"].gt(1).mean())
    pct_pel = float(riesgo["excede_pel"].mean())
    conteo_nivel = riesgo["nivel_riesgo"].value_counts().to_dict()
    alto_muy_alto = int(
        riesgo["nivel_riesgo"].isin(["Alto", "Muy alto"]).sum()
    )
    n_alto_muy_alto = 100 * alto_muy_alto / max(n, 1)
    n_zonas = len(zonas)
    n_zonas_total = int(riesgo["GRID_5KM"].nunique(dropna=True))
    n_zonas_muy_alto = int((zonas["nivel_riesgo"] == "Muy alto").sum()) if not zonas.empty else 0
    regiones_top = (
        riesgo.groupby("DEPARTAMENTO")["nivel_riesgo"]
        .apply(lambda s: 100 * s.isin(["Alto", "Muy alto"]).mean())
        .sort_values(ascending=False)
        .head(8)
    )

    mejor_reg = _mejor(metricas_reg, "r2_log_media")
    mejor_cla = _mejor(metricas_cla, "roc_auc_media")
    ho_reg_modelo, ho_reg = _holdout("holdout_regresion_pli.csv", "r2_log")
    ho_cla_modelo, ho_cla = _holdout("holdout_clasificacion_riesgo.csv", "roc_auc")
    top_shap = (
        ", ".join(shap.sort_values("shap_abs_medio", ascending=False)["variable"].head(5))
        if not shap.empty and "shap_abs_medio" in shap.columns
        else "s/d"
    )

    reg_tabla = _tabla(
        metricas_reg,
        ["modelo", "r2_log_media", "r2_log_sd", "rmse_log_media",
         "mae_log_media", "r2_pli_media", "rmse_pli_media"],
    )
    cla_tabla = _tabla(
        metricas_cla,
        ["modelo", "f1_media", "f1_sd", "roc_auc_media", "roc_auc_sd",
         "pr_auc_media", "balanced_accuracy_media"],
    )
    zonas_tabla = _tabla(
        zonas.head(15),
        ["GRID_5KM", "distrito", "n_muestras", "n_puntos", "nivel_riesgo",
         "pct_alto", "pct_alto_ic95_inf", "PLI_mediano",
         "max_metales_sobre_pel", "metal_dominante_normativo"],
    )
    ranking_tabla = _tabla(
        ranking.head(10),
        ["PUNTO_NORMALIZADO", "distrito", "n_muestras", "PLI_mediano",
         "PLI_max", "nivel", "pct_excede_pel", "metal_dominante_normativo"],
    )
    perfil_tabla = _tabla(perfil, None)
    sens_tabla = _tabla(sens_fondo, None)
    filtros_tabla = _tabla(log_filtros, None)
    limpieza_tabla = _tabla(log_limpieza, ["regla", "filas_antes", "filas_despues", "filas_eliminadas", "motivo"])
    regiones_tabla = (
        pd.DataFrame({"region": regiones_top.index,
                      "% Alto o Muy alto": regiones_top.round(1).values})
        .to_markdown(index=False)
    )

    lineas = [
        "# Informe del proyecto",
        "",
        "## Modelo de aprendizaje automático para identificar patrones de contaminación y estimar el riesgo en sedimentos del Perú",
        "",
        "**Documento explicativo del alcance nacional**  ",
        "Fuente de datos: Registro de Monitoreos Ambientales del OEFA, matriz sedimento  ",
        f"Periodo analizado: {anio_min}–{anio_max}  ",
        f"Muestras: {n:,} · Puntos de muestreo: {puntos:,} · Regiones: {regiones} · Distritos: {distritos}",
        "",
        "> Este informe es el gemelo nacional del informe de Moquegua. Moquegua sigue ",
        "> siendo un subconjunto de este universo y conserva su propio informe y su ",
        "> propio mapa. Los dos alcances comparten método, pero **no** comparten fondo ",
        "> geoquímico ni conjunto de entrenamiento.",
        "",
        "---",
        "",
        "## Contenido",
        "",
        "1. [Resumen ejecutivo](#1-resumen-ejecutivo)",
        "2. [Qué se buscó y por qué](#2-qué-se-buscó-y-por-qué)",
        "3. [Cómo se trabajó: vista general](#3-cómo-se-trabajó-vista-general)",
        "4. [Preparación de los datos](#4-preparación-de-los-datos)",
        "5. [Análisis exploratorio y primeras señales](#5-análisis-exploratorio-y-primeras-señales)",
        "6. [Medidas de contaminación](#6-medidas-de-contaminación)",
        "7. [Clasificación de los niveles de riesgo](#7-clasificación-de-los-niveles-de-riesgo)",
        "8. [Patrones de contaminación](#8-patrones-de-contaminación)",
        "9. [Modelos supervisados](#9-modelos-supervisados)",
        "10. [Explicación con SHAP](#10-explicación-con-shap)",
        "11. [Zonas críticas](#11-zonas-críticas)",
        "12. [Tablero, pruebas y reproducibilidad](#12-tablero-pruebas-y-reproducibilidad)",
        "13. [Limitaciones](#13-limitaciones)",
        "14. [Conclusiones](#14-conclusiones)",
        "15. [Glosario breve](#15-glosario-breve)",
        "16. [Anexo: figuras y archivos](#16-anexo-figuras-y-archivos)",
        "",
        "---",
        "",
        "## 1. Resumen ejecutivo",
        "",
        "Este informe aplica el MVP de aprendizaje automático a **todas las muestras de ",
        "sedimento publicadas por el OEFA**, sin restringirse a un departamento. Responde ",
        "las mismas dos preguntas del caso Moquegua:",
        "",
        "1. **¿Qué patrones de contaminación existen?** Combinaciones de metales y otros ",
        "   parámetros que aparecen juntas en las muestras.",
        "2. **¿Qué riesgo tienen esas muestras y dónde se concentra?** Usando guías CCME ",
        "   ISQG/PEL y modelos predictivos con validación agrupada por punto.",
        "",
        "### Resultados principales",
        "",
        "| Indicador | Resultado |",
        "|---|---:|",
        f"| Muestras de sedimento en el Perú | **{n:,}** |",
        f"| Puntos de muestreo normalizados | **{puntos:,}** |",
        f"| Regiones con muestras | **{regiones}** |",
        f"| Distritos con muestras | **{distritos}** |",
        f"| Periodo | **{anio_min}–{anio_max}** |",
        "| Metales usados en los índices | **8**: As, Cd, Cr, Cu, Hg, Ni, Pb, Zn |",
        f"| PLI mediano (fondo P25 nacional) | **{_fmt(pli_med)}** |",
        f"| Muestras con PLI > 1 | **{_pct(pct_pli)}** |",
        f"| Muestras que exceden al menos un PEL | **{_pct(pct_pel)}** |",
        f"| Nivel de riesgo *Alto* o *Muy alto* | **{_pct(n_alto_muy_alto / 100)}** "
        f"({alto_muy_alto:,} de {n:,}) |",
        f"| Zonas críticas de 5 × 5 km | **{n_zonas_total:,}** (top 15; {n_zonas_muy_alto} *Muy alto* en el top) |",
    ]
    if mejor_reg is not None:
        lineas.append(
            f"| Mejor modelo de regresión del PLI | **{mejor_reg['modelo']}**, "
            f"R²(log) = **{_fmt(mejor_reg.get('r2_log_media'), 3)} ± "
            f"{_fmt(mejor_reg.get('r2_log_sd'), 3)}** |"
        )
    if mejor_cla is not None:
        lineas.append(
            f"| Mejor modelo de clasificación de excedencia del PEL | "
            f"**{mejor_cla['modelo']}**, ROC-AUC = **{_fmt(mejor_cla.get('roc_auc_media'), 3)} ± "
            f"{_fmt(mejor_cla.get('roc_auc_sd'), 3)}** |"
        )
    lineas += [
        f"| Validación temporal (2024–2026) | R²(log) = **{_fmt(ho_reg, 3)}**; "
        f"ROC-AUC = **{_fmt(ho_cla, 3)}** |",
        f"| Variables más influyentes (SHAP) | **{top_shap}** |",
        "",
        "> **En una frase:** a escala nacional los sedimentos del OEFA muestran una ",
        "> excedencia normativa muy extendida, con focos que se concentran en unas pocas ",
        "> regiones y cuencas; los modelos aprenden el contexto geoquímico y temporal, no ",
        "> los metales del índice, y generalizan razonablemente a campañas futuras.",
        "",
        "---",
        "",
        "## 2. Qué se buscó y por qué",
        "",
        "### 2.1 El problema ambiental",
        "",
        "Los sedimentos de ríos, quebradas y lagunas acumulan metales y otros ",
        "contaminantes. A diferencia del agua, que cambia rápidamente, el sedimento ",
        "funciona como una **memoria** de lo que ocurrió durante meses o años. Por eso ",
        "es clave para detectar fuentes mineras o geogénicas, zonas de acumulación, ",
        "riesgos ecológicos y cambios en el tiempo.",
        "",
        "El Perú combina una geología joven y metalogénicamente rica con una larga ",
        "historia minera. No todas las concentraciones altas son antrópicas: algunas ",
        "provienen de la propia roca. Distinguir **enriquecimiento respecto al fondo** ",
        "de **excedencia respecto a una norma** sigue siendo la decisión central.",
        "",
        "### 2.2 Los objetivos concretos",
        "",
        "1. **Preparar** el registro público del OEFA en una base limpia, una fila por muestra.",
        "2. **Calcular índices** de contaminación y comparar con guías de calidad.",
        "3. **Clasificar** las muestras en niveles de riesgo comprensibles.",
        "4. **Identificar patrones** químicos con técnicas no supervisadas.",
        "5. **Predecir** el PLI y la probabilidad de exceder el PEL.",
        "6. **Explicar** las predicciones con SHAP.",
        "7. **Localizar** puntos y zonas críticas en todo el país.",
        "8. **Comparar** el resultado nacional con el caso Moquegua sin confundirlos.",
        "",
        "### 2.3 Qué significa “patrón” en este informe",
        "",
        "Un **patrón de contaminación** es una **firma química recurrente**: un grupo de ",
        "muestras que, después de escalar sus concentraciones, se parecen entre sí y se ",
        "diferencian de las demás. Un patrón puede ser “Pb–As–Fe–Ba” o “Zn–Cu–Cd–Ni”. ",
        "Esas combinaciones sugieren procesos comunes, pero **no prueban una causa**.",
        "",
        "---",
        "",
        "## 3. Cómo se trabajó: vista general",
        "",
        "El proyecto sigue las seis fases de **CRISP-DM**:",
        "",
        "```text",
        "1. Comprensión del problema",
        "        ↓",
        "2. Comprensión de los datos  →  filtro matriz sedimento, todo el Perú",
        "        ↓",
        "3. Preparación de los datos  →  limpieza R1–R10, formato ancho",
        "        ↓",
        "4. Modelado                  →  índices, clusters, modelos supervisados",
        "        ↓",
        "5. Evaluación                →  CV agrupada, hold-out temporal, SHAP",
        "        ↓",
        "6. Despliegue                →  mapas, tablero, informe, pruebas",
        "```",
        "",
        "Todo el alcance nacional se ejecuta con:",
        "",
        "```bash",
        "python run_pipeline.py --alcance peru",
        "```",
        "",
        "Los artefactos se guardan en `data/processed/peru/`, `data/interim/peru/`, ",
        "`reports/peru/` y `models/peru/`. El pipeline de Moquegua no se modifica ni se ",
        "sobrescribe.",
        "",
        "---",
        "",
        "## 4. Preparación de los datos",
        "",
        "### 4.1 La fuente",
        "",
        "Se usa el archivo `data/raw/Monitoreos_SEDIMENTO.csv` del OEFA. El archivo crudo ",
        "nunca se modifica. Para el alcance Perú se conservan **todas** las filas cuya ",
        "matriz es `Sedimento`; no se aplica filtro departamental.",
        "",
        "### 4.2 Filtro y caché",
        "",
        f"La carga nacional retuvo **{n:,}** muestras útiles. La caché intermedia se ",
        "identifica por el hash del CSV y por el alcance (`raw_peru.pkl`), de modo que ",
        "Moquegua y Perú no comparten caché.",
        "",
        filtros_tabla,
        "",
        "### 4.3 Limpieza: reglas R1–R10",
        "",
        "Las reglas son las mismas del MVP de Moquegua: consolidar valores, normalizar ",
        "unidades a mg/kg, marcar censura, descartar placeholders, separar lixiviados, ",
        "resolver duplicados y validar coordenadas UTM. En el alcance nacional se ",
        "aceptan las zonas UTM **17S, 18S y 19S**, y cada fila se proyecta con su propia ",
        "zona.",
        "",
        limpieza_tabla,
        "",
        "### 4.4 Del dataset limpio al dataset de modelado",
        "",
        f"- **Muestras**: {n:,}",
        f"- **Puntos normalizados**: {puntos:,}",
        f"- **Columnas del dataset de riesgo**: {riesgo.shape[1]}",
        f"- **Periodo**: {anio_min}–{anio_max}",
        "",
        "El pipeline escribe tres archivos con roles distintos:",
        "",
        "| Archivo | Contenido | Uso |",
        "|---|---|---|",
        "| `dataset_ancho.csv` | Una fila por muestra, parámetros homologados y "
        "derivados; sin índices. | Datos limpios y preprocesados. |",
        "| `dataset_riesgo.csv` | `dataset_ancho` + CF, Igeo, PLI, RI, nivel de riesgo "
        "y variables de modelado. | **Insumo del ML supervisado y no supervisado.** |",
        "| `dataset_final.csv` | `dataset_riesgo` + clusters + predicciones. | Salida "
        "enriquecida para mapa y tablero; no se usa para entrenar. |",
        "",
        "El análisis no supervisado usa solo las columnas de concentración de "
        "`dataset_riesgo` (sin índices, ratios, coordenadas ni año); el supervisado "
        "construye desde el mismo archivo una matriz de 54 variables que excluye los "
        "8 metales del índice. No hay dos datasets limpios distintos: hay **una base "
        "común** y dos selecciones de columnas.",
        "",
        "La celda espacial de 5 × 5 km incluye la zona UTM (`18_74_1633`) para evitar ",
        "que dos celdas de zonas distintas compartan identificador.",
        "",
        "### 4.5 Distribución de las muestras",
        "",
        "Regiones con mayor proporción de muestras en nivel *Alto* o *Muy alto* "
        "(top 8):",
        "",
        "| Región | Muestras | % Alto o Muy alto |",
        "|---|---:|---:|",
    ]
    for region, pct in regiones_top.items():
        lineas.append(
            f"| {region} | {int((riesgo['DEPARTAMENTO'] == region).sum()):,} | {_fmt(pct, 1)} % |"
        )
    lineas += [
        "",
        "---",
        "",
        "## 5. Análisis exploratorio y primeras señales",
        "",
        "### 5.1 Cobertura de parámetros",
        "",
        "![Cobertura de parámetros](figures/01_cobertura_parametros.png)",
        "",
        "La cobertura determina qué parámetros entran al análisis descriptivo y cuáles ",
        "al modelo. El detalle está en `reports/peru/tables/cobertura_parametros.csv`.",
        "",
        "### 5.2 Censura: valores bajo el límite de detección",
        "",
        "![Censura por parámetro](figures/02_censura_parametros.png)",
        "",
        "Los valores `<` se sustituyen por la mitad del límite de detección en el ",
        "escenario principal; el análisis de sensibilidad compara LD/2, LD/√2 y LD.",
        "",
        "### 5.3 Distribuciones de concentración",
        "",
        "![Distribuciones](figures/03_distribuciones.png)",
        "",
        "### 5.4 Correlaciones entre contaminantes",
        "",
        "![Correlaciones](figures/04_correlaciones.png)",
        "",
        "---",
        "",
        "## 6. Medidas de contaminación",
        "",
        "### 6.1 Fondo geoquímico nacional (Bn)",
        "",
        "Para el alcance Perú, el fondo es el **percentil 25 de todas las muestras ",
        "nacionales**. Es un fondo distinto del local de Moquegua; por eso los valores ",
        "de PLI de ambos informes no deben compararse uno a uno, sino por su ",
        "distribución y por el nivel normativo (ISQG/PEL), que sí es común.",
        "",
        sens_tabla,
        "",
        "### 6.2 Factor de contaminación (CF) e Igeo",
        "",
        "CF = C / Bn e Igeo = log2(C / (1.5 · Bn)). Se calculan por metal y se resumen ",
        "en `CF_max`, `Igeo_max` y el metal dominante.",
        "",
        "### 6.3 Índice de carga de contaminación (PLI)",
        "",
        "PLI = (∏ CF_i)^(1/n). Se exige un mínimo de 4 de los 8 metales para calcularlo. ",
        f"En el Perú, el PLI mediano es **{_fmt(pli_med)}** y el **{_pct(pct_pli)}** de ",
        "las muestras supera 1.",
        "",
        "### 6.4 Índice de riesgo ecológico (RI)",
        "",
        "RI = Σ Tr_i · CF_i, con los factores tóxicos de Hakanson (1980).",
        "",
        "### 6.5 Comparación con guías de calidad (ISQG y PEL)",
        "",
        f"El **{_pct(pct_pel)}** de las muestras excede el PEL de al menos un metal del ",
        "índice. Esta es la lectura normativa principal, porque no depende del fondo.",
        "",
        "![Excedencias por parámetro](figures/19_excedencias.png)",
        "",
        "---",
        "",
        "## 7. Clasificación de los niveles de riesgo",
        "",
        "### 7.1 Por qué no usar solo PLI",
        "",
        "El PLI depende del fondo elegido. Para comunicar riesgo se usa un nivel anclado ",
        "en las guías CCME, que es comparable entre regiones:",
        "",
        "| Nivel | Criterio | Muestras | % |",
        "|---|---|---:|---:|",
    ]
    criterios = {
        "Bajo": "ningún metal > ISQG",
        "Medio": "≥1 metal > ISQG",
        "Alto": "≥1 metal > PEL",
        "Muy alto": "≥3 metales > PEL",
        "Sin dato": "sin metales del índice",
    }
    for nivel in ["Bajo", "Medio", "Alto", "Muy alto", "Sin dato"]:
        c = int(conteo_nivel.get(nivel, 0))
        lineas.append(
            f"| {nivel} | {criterios[nivel]} | {c:,} | {100 * c / max(n, 1):.1f} % |"
        )
    lineas += [
        "",
        "### 7.2 Riesgo por región",
        "",
        regiones_tabla,
        "",
        "### 7.3 Mapas de riesgo",
        "",
        "![Mapa de PLI](figures/07_mapa_pli.png)",
        "",
        "![Mapa de nivel de riesgo](figures/07_mapa_nivel_riesgo.png)",
        "",
        "### 7.4 Evolución temporal",
        "",
        "![Serie temporal](figures/06_serie_temporal.png)",
        "",
        "---",
        "",
        "## 8. Patrones de contaminación",
        "",
        "### 8.1 Qué se hizo",
        "",
        "Se estandarizaron las concentraciones y se aplicaron PCA, K-Means, GMM e ",
        "Isolation Forest. Los clusters describen **firmas químicas**, no niveles de ",
        "riesgo.",
        "",
        "### 8.2 PCA y selección de clusters",
        "",
        "![PCA y clusters](figures/09_pca_clusters.png)",
        "",
        "![Selección de k](figures/10_seleccion_k.png)",
        "",
        f"- Clusters K-Means: **{patrones.get('k_kmeans', 's/d')}**",
        f"- Componentes GMM: **{patrones.get('k_gmm', 's/d')}**",
        f"- Varianza explicada por PC1+PC2: **{_fmt(100 * patrones.get('varianza_acumulada_2PC', float('nan')), 1)} %**",
        f"- Muestras anómalas (Isolation Forest, p95): **{n_anomalias}**",
        "",
        "### 8.3 Perfil químico de cada cluster",
        "",
        perfil_tabla,
        "",
        "### 8.4 Anomalías químicas",
        "",
        "![Mapa de anomalías](figures/08_mapa_anomalias.png)",
        "",
        "---",
        "",
        "## 9. Modelos supervisados",
        "",
        "### 9.1 Qué se quiso predecir",
        "",
        "- **Regresión**: `PLI_log = log1p(PLI)` de los 8 metales del índice.",
        "- **Clasificación**: si la muestra excede el PEL de al menos un metal.",
        "",
        "### 9.2 La regla anti-fuga",
        "",
        "Los 8 metales que componen el PLI/Igeo/RI están prohibidos como entradas. El ",
        "modelo usa litogénicos no normados, fisicoquímicos, granulometría, ",
        "hidrocarburos, ubicación y tiempo. La verificación es una barrera dura: si ",
        "alguna entrada compone el índice, el pipeline aborta.",
        "",
        "### 9.3 Validación",
        "",
        "- **GroupKFold repetido** (5 semillas) por punto de muestreo normalizado.",
        "- **Hold-out temporal**: entrena con años ≤ 2023 y prueba con 2024–2026.",
        "- **Imputación dentro del fold**, nunca antes de dividir.",
        "",
        "### 9.4 Regresión del PLI",
        "",
        reg_tabla,
        "",
        "![Comparación de modelos de regresión](figures/12_comparacion_modelos_regresion.png)",
        "",
        "![Predicho vs real](figures/13_predicho_vs_real.png)",
        "",
        f"El hold-out temporal lo ganó **{ho_reg_modelo}** con R²(log) = **{_fmt(ho_reg, 3)}**.",
        "",
        "### 9.5 Clasificación de excedencia del PEL",
        "",
        cla_tabla,
        "",
        "![Comparación de modelos de clasificación](figures/12_comparacion_modelos_clasificacion.png)",
        "",
        "![Curva ROC](figures/14_curva_roc.png)",
        "",
        f"El hold-out temporal lo ganó **{ho_cla_modelo}** con ROC-AUC = **{_fmt(ho_cla, 3)}**.",
        "",
        "---",
        "",
        "## 10. Explicación con SHAP",
        "",
        "### 10.1 Importancia global",
        "",
        "![SHAP summary](figures/16_shap_summary_regresion_pli.png)",
        "",
        "![SHAP bar](figures/17_shap_bar_regresion_pli.png)",
        "",
        "### 10.2 Control por permutación",
        "",
        "![Importancia por permutación](figures/15_importancia_permutacion.png)",
        "",
        "### 10.3 Dependencia",
        "",
        "![SHAP dependence](figures/18_shap_dependence_regresion_pli.png)",
        "",
        "### 10.4 Lectura de las variables principales",
        "",
        f"Las variables que más pesan son **{top_shap}**. No todas son de la misma "
        "naturaleza:",
        "",
        "- **Manganeso, Antimonio, Hierro y Talio** son litogénicos o trazadores "
        "geoquímicos que no componen el índice. El modelo los usa como contexto: "
        "acompañan a los metales del PLI sin ser el PLI.",
        "- **COORD_NORTE** es una variable **espacial**, no química. En un país que "
        "abarca desde la Amazonía hasta los Andes, la latitud resume geología, "
        "altitud, cuenca e historia minera; por eso el modelo la usa como contexto "
        "regional. En la gráfica de dependencia se ve como escalones por bandas de "
        "northing, no como una relación química continua.",
        "",
        "Esto tiene dos lecturas importantes:",
        "",
        "1. **SHAP explica el modelo, no el mundo real.** Que COORD_NORTE tenga un "
        "SHAP alto significa que el modelo la usa para predecir, no que la "
        "ubicación cause el PLI.",
        "2. **El PLI usa un fondo nacional (P25 de todo el Perú).** Parte de la señal "
        "espacial refleja que algunas regiones tienen concentraciones naturales por "
        "encima de ese fondo. El nivel normativo (ISQG/PEL) no depende del fondo y "
        "es la lectura más comparable entre regiones.",
        "",
        "Además, la validación agrupa por punto de muestreo, no por distrito o cuenca; "
        "puntos cercanos pueden quedar en entrenamiento y prueba a la vez. Por eso la "
        "importancia de las coordenadas debe leerse como **contexto predictivo**, y el "
        "hold-out temporal es el control principal. El modelo sigue siendo útil como "
        "alerta temprana, pero no sustituye la interpretación geoquímica ni el "
        "monitoreo de campo.",
        "",
        "---",
        "",
        "## 11. Zonas críticas",
        "",
        "### 11.1 Cómo se agregaron las zonas",
        "",
        "Las muestras se agrupan en celdas UTM de 5 × 5 km **con la zona incluida**. ",
        "Cada celda reporta número de muestras y puntos, PLI mediano, porcentaje de ",
        "muestras en Alto/Muy alto, su límite inferior del IC 95 % de Wilson y el metal ",
        "con mayor presión normativa.",
        "",
        "### 11.2 Resultados",
        "",
        f"El país tiene **{n_zonas_total:,}** celdas de 5 × 5 km con datos. La tabla "
        "muestra las **15 más críticas**; las 15 del top son de nivel *Muy alto*.",
        "",
        zonas_tabla,
        "",
        "### 11.3 Puntos críticos",
        "",
        ranking_tabla,
        "",
        "### 11.4 Mapa de focos",
        "",
        "El mapa nacional está en [`reports/peru/mapa_focos.html`](mapa_focos.html). ",
        "El envoltorio con el botón Moquegua/Perú está en ",
        "[`reports/mapa_focos.html`](../mapa_focos.html).",
        "",
        "---",
        "",
        "## 12. Tablero, pruebas y reproducibilidad",
        "",
        "### 12.1 Tablero",
        "",
        "El tablero de Streamlit sigue leyendo los artefactos de Moquegua. Para el ",
        "alcance nacional se puede apuntar a `data/processed/peru/` y ",
        "`reports/peru/tables/` cambiando las constantes de `app/streamlit_app.py`.",
        "",
        "### 12.2 Pruebas",
        "",
        "```bash",
        "python -m pytest -q",
        "```",
        "",
        "### 12.3 Reproducibilidad",
        "",
        "```bash",
        "# 1. Activar entorno",
        "python -m venv .venv",
        ".venv\\Scripts\\activate",
        "pip install -r requirements.txt",
        "",
        "# 2. Pipeline nacional",
        "python run_pipeline.py --alcance peru",
        "",
        "# 3. Informe nacional",
        "python reports/build_informe_peru.py",
        "```",
        "",
        "El archivo `config/peru/run_config.json` guarda versiones, semillas, hash del ",
        "CSV y parámetros del alcance.",
        "",
        "---",
        "",
        "## 13. Limitaciones",
        "",
        "1. **Fondo nacional vs local.** El PLI nacional usa el P25 de todo el país. ",
        "   Moquegua usa su propio P25. Los valores no son directamente comparables.",
        "2. **Cobertura desigual.** Las regiones con más monitoreo (Loreto, Piura, Junín, ",
        "   Amazonas, Cajamarca) pesan más en el entrenamiento y en el fondo.",
        "3. **Datos históricos heterogéneos.** Los límites de detección, laboratorios y ",
        "   campañas cambian entre años y regiones.",
        "4. **Asociación, no causalidad.** Los patrones y SHAP sugieren procesos; no ",
        "   prueban fuentes.",
        "5. **Escala espacial.** Una celda de 5 × 5 km puede mezclar ambientes distintos ",
        "   (río, quebrada, laguna).",
        "6. **El modelo no sustituye monitoreo.** Es una herramienta de priorización.",
        "7. **Autocorrelación espacial.** La validación agrupa por punto de muestreo, "
        "   no por distrito o cuenca. Puntos cercanos pueden quedar en entrenamiento y "
        "   prueba, por lo que el R² y la importancia de COORD_NORTE pueden estar "
        "   inflados. Una validación leave-one-district-out queda como extensión.",
        "",
        "---",
        "",
        "## 14. Conclusiones",
        "",
        f"1. El OEFA contiene **{n:,}** muestras de sedimento útiles en **{regiones}** ",
        f"   regiones y **{distritos}** distritos, entre {anio_min} y {anio_max}.",
        f"2. El **{_pct(pct_pel)}** de las muestras excede al menos un PEL, y el ",
        f"   **{_pct(n_alto_muy_alto / 100)}** se clasifica como Alto o Muy alto.",
        "3. El riesgo no se reparte de forma homogénea: se concentra en un conjunto ",
        "   acotado de regiones, cuencas y celdas de 5 km.",
        "4. Los modelos predicen el PLI y la excedencia del PEL con validación agrupada ",
        "   y temporal, usando variables que no componen el índice.",
        "5. SHAP confirma que el modelo se apoya en el contexto geoquímico y ",
        "   fisicoquímico, no en los metales objetivo.",
        "6. Moquegua es un subconjunto del universo nacional; su informe y su mapa se ",
        "   conservan separados para no mezclar escalas ni fondos.",
        "",
        "---",
        "",
        "## 15. Glosario breve",
        "",
        "| Término | Significado |",
        "|---|---|",
        "| **ISQG** | Interim Sediment Quality Guidelines (CCME): umbral de efecto posible. |",
        "| **PEL** | Probable Effect Level (CCME): umbral de efecto probable. |",
        "| **CF** | Factor de contaminación: concentración / fondo. |",
        "| **Igeo** | Índice de geoacumulación: log2(CF / 1.5). |",
        "| **PLI** | Pollution Load Index: media geométrica de los CF. |",
        "| **RI** | Riesgo ecológico: suma ponderada de CF por toxicidad. |",
        "| **OOF** | Out-of-fold: predicción de una muestra por un modelo que no la vio. |",
        "| **SHAP** | Atribución de la predicción a cada variable. |",
        "| **UTM** | Proyección cartográfica; el Perú usa las zonas 17S, 18S y 19S. |",
        "",
        "---",
        "",
        "## 16. Anexo: figuras y archivos",
        "",
        "### 16.1 Figuras incluidas",
        "",
        "- `figures/01_cobertura_parametros.png`",
        "- `figures/02_censura_parametros.png`",
        "- `figures/03_distribuciones.png`",
        "- `figures/04_correlaciones.png`",
        "- `figures/05_pli_por_distrito.png`",
        "- `figures/06_serie_temporal.png`",
        "- `figures/07_mapa_pli.png`",
        "- `figures/07_mapa_nivel_riesgo.png`",
        "- `figures/08_mapa_anomalias.png`",
        "- `figures/09_pca_clusters.png`",
        "- `figures/10_seleccion_k.png`",
        "- `figures/11_perfil_clusters.png`",
        "- `figures/12_comparacion_modelos_regresion.png`",
        "- `figures/12_comparacion_modelos_clasificacion.png`",
        "- `figures/13_predicho_vs_real.png`",
        "- `figures/14_curva_roc.png`",
        "- `figures/15_importancia_permutacion.png`",
        "- `figures/16_shap_summary_regresion_pli.png`",
        "- `figures/17_shap_bar_regresion_pli.png`",
        "- `figures/18_shap_dependence_regresion_pli.png`",
        "- `figures/19_excedencias.png`",
        "- `figures/20_nivel_riesgo.png`",
        "",
        "### 16.2 Tablas y datos",
        "",
        "- `tables/metricas_cv_regresion_pli.csv`",
        "- `tables/metricas_cv_clasificacion_riesgo.csv`",
        "- `tables/holdout_regresion_pli.csv`",
        "- `tables/holdout_clasificacion_riesgo.csv`",
        "- `tables/zonas_criticas.csv`",
        "- `tables/ranking_puntos_criticos.csv`",
        "- `tables/shap_importancia_regresion_pli.csv`",
        "- `data/processed/peru/dataset_ancho.csv` (datos limpios, una fila por muestra)",
        "- `data/processed/peru/dataset_riesgo.csv` (**insumo del ML**: índices, riesgo y variables de modelado)",
        "- `data/processed/peru/dataset_final.csv` (dataset de riesgo + clusters + predicciones)",
        "",
        "### 16.3 Comparación rápida con Moquegua",
        "",
        "| Aspecto | Moquegua | Perú |",
        "|---|---|---|",
        f"| Muestras | 394 | {n:,} |",
        "| Fondo geoquímico | P25 local | P25 nacional |",
        "| Filtro | Departamento Moquegua | Toda la matriz sedimento |",
        "| Mapa | `reports/mapa_focos_moquegua.html` | `reports/peru/mapa_focos.html` |",
        "| Informe | `reports/INFORME_PROYECTO.html` | `reports/peru/INFORME_PROYECTO.html` |",
        "",
    ]
    return "\n".join(lineas)


def main() -> None:
    if not (PROCESSED / "dataset_riesgo.csv").exists():
        raise SystemExit(
            "No existe data/processed/peru/dataset_riesgo.csv. "
            "Ejecute primero: python run_pipeline.py --alcance peru"
        )
    MD.parent.mkdir(parents=True, exist_ok=True)
    MD.write_text(construir_markdown(), encoding="utf-8")
    print(f"Markdown generado: {MD}")
    build(MD, HTML, titulo="Perú")


if __name__ == "__main__":
    main()
