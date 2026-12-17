# Flujo de datos del proyecto (Moquegua)

Este documento explica cómo viajan los datos desde el CSV crudo del OEFA hasta el tablero, el mapa y el informe. Todo el flujo se ejecuta con:

```bash
python run_pipeline.py
```

Las etapas están numeradas igual que en `run_pipeline.py`. La regla general es:

```text
data/raw  →  data/interim  →  data/processed  →  reports/  →  app/ + informe
```

![Diagrama del flujo de datos del pipeline](flujo_datos_pipeline.png)

*Vista rápida: [`flujo_datos_pipeline.png`](flujo_datos_pipeline.png).*

## 1. Diagrama general del pipeline

```mermaid
flowchart TD
    subgraph EXT["Entradas externas / configuración"]
        OEFA["data/raw/Monitoreos_SEDIMENTO.csv<br/>OEFA · registro crudo"]
        CMI["data/raw/CMI_WGS84.zip<br/>catastro minero"]
        GEO["data/raw/geocatmin_sedimentos_moquegua.json<br/>INGEMMET · 541 sedimentos de quebrada"]
        CCME["Canadian Council*.csv<br/>(si existe junto al proyecto)"]
        GUIAS["config/guias_calidad.csv<br/>ISQG/PEL versionados"]
        CFG["src/config.py<br/>semillas, umbrales, metales, rutas"]
    end

    CFG --> S0["0. Reproducibilidad<br/>run_pipeline.py"]
    CFG --> S1
    OEFA --> S1["1. Carga y filtro<br/>src/load.py · src/parametros.py"]
    S0 --> OUT0["config/run_config.json<br/>sha256 del CSV, versiones, parámetros"]
    S1 --> CACHE["data/interim/raw_moquegua.pkl + .sha256<br/>caché del CSV ya filtrado a Moquegua"]
    S1 --> LOGF["reports/tables/log_filtros_carga.csv"]
    S1 --> PARAM["config/parametros.csv<br/>equivalencias parámetro/unidad"]
    S1 --> S2["2. Limpieza y formato ancho<br/>src/clean.py"]

    S2 --> INTERIM["data/interim/largo_limpio.csv<br/>data/interim/ancho_bruto.csv"]
    S2 --> LIMP["reports/tables/log_limpieza.csv<br/>censura_por_parametro.csv<br/>duplicados_con_conflicto.csv"]
    S2 --> S3["3. Cobertura y variables derivadas<br/>src/features.py"]

    S3 --> ANCHO["data/processed/dataset_ancho.csv<br/>394 muestras × 107 columnas"]
    S3 --> COB["reports/tables/cobertura_parametros.csv"]
    S3 --> S4["4. Índices de riesgo<br/>src/indices.py"]
    CCME -.-> S4
    GUIAS -.-> S4
    GEO --> GEOF["src/geoquimica_ingemmet.py<br/>data/processed/fondo_ingemmet_moquegua.csv + _meta.json"]
    GEOF --> S4
    S4 --> RIESGO["data/processed/dataset_riesgo.csv<br/>394 × 177: concentraciones + CF/Igeo/PLI/RI + niveles + excedencias"]
    S4 --> SENS["reports/tables/sensibilidad_fondo.csv<br/>sensibilidad_censura.csv<br/>sensibilidad_sin_arsenico.csv<br/>fondo_geoquimico_por_metal.csv"]
    S4 --> FIG21["reports/figures/21_sensibilidad_fondo.png"]
    S4 --> S5["5. EDA<br/>src/eda.py · src/plots.py"]

    S5 --> EDA["reports/tables/estadisticos_descriptivos.csv<br/>reports/figures/01–07, 19–20"]
    S5 --> CUT["--solo-datos: fin opcional<br/>no ejecuta 6–10"]

    S5 --> S6["6. Patrones<br/>src/patterns.py"]
    S6 --> PAT["data/processed/patrones.csv<br/>PC1, PC2, cluster_kmeans, cluster_gmm, anomalía"]
    S6 --> PATT["reports/tables/seleccion_k_kmeans.csv<br/>seleccion_k_gmm.csv<br/>perfil_clusters.csv · perfil_clusters_z.csv<br/>resumen_patrones.json"]
    S6 --> PATF["reports/figures/08–11"]

    S5 --> S7["7. Modelos supervisados<br/>src/features.py · src/models.py"]
    PAT -.-> S7
    S7 --> PRED["data/processed/predicciones_regresion_pli.csv (357 × 16)<br/>data/processed/predicciones_clasificacion_riesgo.csv (394 × 16)"]
    S7 --> MOD["models/regresion_pli__XGBoost.joblib<br/>models/clasificacion_riesgo__RandomForest.joblib"]
    S7 --> MET["reports/tables/metricas_cv_*.csv · cv_detalle_*.csv<br/>holdout_*.csv · resumen_modelo_*.json<br/>predicciones_oof_*.csv · faltantes_features_*.csv"]
    S7 --> MODF["reports/figures/12–14"]

    RIESGO --> S8["8. Interpretación SHAP<br/>src/explain.py"]
    MOD -.-> S8
    S8 --> SHAP["data/processed/shap_contribucion_por_muestra.csv"]
    S8 --> SHAPT["reports/tables/shap_importancia_regresion_pli.csv<br/>importancia_permutacion_regresion_pli.csv<br/>resumen_shap_regresion_pli.json"]
    S8 --> SHAPF["reports/figures/15–19 SHAP/permutación"]

    RIESGO --> S9["9. Mapa, ranking y exportación<br/>src/report.py"]
    PAT --> S9
    PRED --> S9
    GEOF --> S9
    CMI --> CAT["src/catastro.py<br/>data/processed/catastro_minero.json<br/>1 462 polígonos de Moquegua"]
    CAT --> S9
    S9 --> MAP["reports/mapa_focos.html<br/>mapa interactivo autocontenido"]
    S9 --> RANK["reports/tables/ranking_puntos_criticos.csv<br/>zonas_criticas.csv"]
    S9 --> FINAL["data/processed/dataset_final.csv<br/>394 × 194: riesgo + patrones + predicciones"]

    FINAL --> S10["10. Checklist y resumen<br/>src/report.py"]
    S10 --> RES["reports/tables/checklist_aceptacion.csv<br/>reports/RESUMEN_MVP.md"]
```

## 2. A dónde va cada artefacto

![Quién consume los artefactos del proyecto](flujo_datos_consumidores.png)

*Vista rápida: [`flujo_datos_consumidores.png`](flujo_datos_consumidores.png).*

```mermaid
flowchart LR
    subgraph PROC["data/processed"]
        FINAL["dataset_final.csv"]
        RIESGO["dataset_riesgo.csv"]
        PATRONES["patrones.csv"]
        SHAP["shap_contribucion_por_muestra.csv"]
        CATASTRO["catastro_minero.json"]
        FONDO["fondo_ingemmet_moquegua.csv"]
    end

    subgraph REP["reports"]
        MAPA["mapa_focos.html"]
        TABLES["tables/*.csv y *.json"]
        FIGS["figures/*.png"]
        RESUMEN["RESUMEN_MVP.md"]
    end

    subgraph CONSUMIDORES["Consumidores finales"]
        APP["app/streamlit_app.py<br/>tablero Streamlit de solo lectura"]
        NAV["Navegador<br/>mapa_focos.html"]
        INFORME["INFORME_PROYECTO.md / .html / .pdf<br/>documento de tesis"]
        SOLOMAPA["python run_pipeline.py --solo-mapa"]
    end

    FINAL --> APP
    RIESGO -. "fallback si falta dataset_final" .-> APP
    MAPA --> APP
    TABLES --> APP
    FIGS --> APP
    CATASTRO --> APP
    MAPA --> NAV

    TABLES --> INFORME
    FIGS --> INFORME
    RESUMEN --> INFORME

    RIESGO --> SOLOMAPA
    PATRONES --> SOLOMAPA
    FONDO --> SOLOMAPA
    CATASTRO --> SOLOMAPA
    TABLES --> SOLOMAPA
    SOLOMAPA --> MAPA
```

## 3. Etapas en detalle

| # | Módulo | Entrada principal | Qué hace | Salidas principales |
|---|---|---|---|---|
| 0 | `run_pipeline.py` | `src/config.py`, argumentos, CSV crudo | Registra versiones, semillas, umbrales y sha256 del CSV | `config/run_config.json` |
| 1 | `src/load.py`, `src/parametros.py` | `data/raw/Monitoreos_SEDIMENTO.csv` | Valida columnas, filtra `MATRIZ = Sedimento` y `TXUBIGEO` de Moquegua, cachea el resultado y genera equivalencias de parámetros/unidades | `data/interim/raw_moquegua.pkl`, `.sha256`, `config/parametros.csv`, `reports/tables/log_filtros_carga.csv` |
| 2 | `src/clean.py` | DataFrame crudo filtrado | Consolida las 12 columnas de valor, normaliza nombres/unidades, imputa `<LD` como LD/2, elimina inválidos/lixiviados/negativos, consolida duplicados, extrae fecha/ubicación y construye `GRID_5KM`; pivota largo → ancho | `data/interim/largo_limpio.csv`, `data/interim/ancho_bruto.csv`, `reports/tables/log_limpieza.csv`, `censura_por_parametro.csv`, `duplicados_con_conflicto.csv` (si hay) |
| 3 | `src/features.py` | `ancho` | Calcula cobertura por parámetro y agrega variables derivadas (`suma_pah16`, `suma_btex`, `tph_total`, ratios Fe/Al, Mn/Fe, Ca/Mg) | `data/processed/dataset_ancho.csv`, `reports/tables/cobertura_parametros.csv` |
| 4 | `src/indices.py` | `dataset_ancho.csv`, `config/guias_calidad.csv`, fondo INGEMMET | Calcula CF e Igeo por metal, PLI, RI, niveles, ratios ISQG/PEL, excedencias, metal dominante normativo y escenarios de sensibilidad | `data/processed/dataset_riesgo.csv`, `reports/tables/sensibilidad_fondo.csv`, `sensibilidad_censura.csv`, `sensibilidad_sin_arsenico.csv`, `fondo_geoquimico_por_metal.csv`, `reports/figures/21_sensibilidad_fondo.png` |
| 5 | `src/eda.py`, `src/plots.py` | `dataset_riesgo.csv`, cobertura, guías | Estadísticos descriptivos y figuras exploratorias (distribuciones, correlaciones, series, mapas estáticos, excedencias) | `reports/tables/estadisticos_descriptivos.csv`, `reports/figures/01–07`, `19`, `20` |
| 6 | `src/patterns.py` | `dataset_riesgo.csv`, cobertura | PCA, K-Means, GMM e Isolation Forest (5 % superior como anomalía); perfiles de clusters | `data/processed/patrones.csv`, `reports/tables/seleccion_k_kmeans.csv`, `seleccion_k_gmm.csv`, `perfil_clusters.csv`, `perfil_clusters_z.csv`, `resumen_patrones.json`, `reports/figures/08–11` |
| 7 | `src/features.py`, `src/models.py` | `dataset_riesgo.csv`, cobertura | Construye dos matrices anti-fuga: `regresion_pli` (target `PLI_log`, 357 × 45) y `clasificacion_riesgo` (target `excede_pel`, 394 × 19 pre-laboratorio). Valida con CV agrupada, hold-out temporal, bootstrap, entrena el modelo final y predice | `data/processed/predicciones_regresion_pli.csv`, `predicciones_clasificacion_riesgo.csv`, `models/*.joblib`, tablas `cv_*`, `holdout_*`, `resumen_modelo_*`, `predicciones_oof_*`, `faltantes_features_*`, `reports/figures/12–14` |
| 8 | `src/explain.py` | Modelo final de `regresion_pli` + matriz principal | Calcula SHAP global, contribución por muestra, figuras waterfall y permutación | `data/processed/shap_contribucion_por_muestra.csv`, `reports/tables/shap_importancia_regresion_pli.csv`, `importancia_permutacion_regresion_pli.csv`, `resumen_shap_regresion_pli.json`, `reports/figures/15–19` |
| 9 | `src/report.py`, `src/catastro.py` | `dataset_riesgo`, `patrones`, predicciones, fondo INGEMMET, catastro | Ranking de puntos críticos, zonas de 5 km, mapa interactivo y unión de todo en el dataset final | `data/processed/dataset_final.csv`, `reports/tables/ranking_puntos_criticos.csv`, `zonas_criticas.csv`, `reports/mapa_focos.html` |
| 10 | `src/report.py` | Estado de artefactos y resultados | Genera checklist de aceptación y resumen automático | `reports/tables/checklist_aceptacion.csv`, `reports/RESUMEN_MVP.md` |

## 4. Formatos de datos: de largo a ancho y a dataset final

### 4.1 CRUDO → LARGO → ANCHO

- **Crudo OEFA** (`Monitoreos_SEDIMENTO.csv`): formato original del OEFA, con 12 columnas posibles para el valor numérico según el tipo de análisis.
- **Filtrado** (`raw_moquegua.pkl`): ya solo contiene filas de `MATRIZ = Sedimento` y departamento `MOQUEGUA`; sigue en formato largo (14 889 filas × 35 columnas en la última corrida).
- **Largo limpio** (`largo_limpio.csv`): una fila por muestra y parámetro, con `valor`, `valor_proc`, `censurado`, `familia`, `parametro_estandar`, coordenadas, fecha, etc. (12 254 × 58).
- **Ancho** (`dataset_ancho.csv`): una fila por muestra (`id_muestra`); cada parámetro es una columna (394 × 107).
- **Dataset de riesgo** (`dataset_riesgo.csv`): al ancho se le agregan índices, niveles, excedencias y fondos (394 × 177).
- **Dataset final** (`dataset_final.csv`): al de riesgo se le unen clusters/anomalías y predicciones OOF/finales (394 × 194).
- **Artefactos auxiliares**:
  - `fondo_ingemmet_moquegua.csv`: 541 sedimentos de quebrada de INGEMMET (2000 y 2013), usados solo como fondo/sensibilidad, no como variables de entrenamiento.
  - `catastro_minero.json`: 1 462 polígonos de concesiones mineras de Moquegua, usado como capa contextual del mapa.

### 4.2 Columnas añadidas en cada salto

| Archivo | Columnas nuevas respecto al anterior |
|---|---|
| `dataset_ancho.csv` | `suma_pah16`, `suma_btex`, `tph_total`, `ratio_Fe_Al`, `ratio_Mn_Fe`, `ratio_Ca_Mg` |
| `dataset_riesgo.csv` | `CF_*`, `Igeo_*`, `clase_igeo_*` por metal; `PLI`, `PLI_log`, `RI`, `RI_log`; `CF_max/medio`, `Igeo_max/medio`; `metal_dominante`, `metal_dominante_normativo`; `nivel_pli`, `nivel_ri`, `clase_igeo_max`; `ratio_isqg_*`, `ratio_pel_*`; `n_metales_sobre_isqg/pel`; `excede_isqg`, `excede_pel`; `riesgo_alto`, `riesgo_alto_pel`; `nivel_riesgo`, `nivel_riesgo_num`; `Bn_*` |
| `patrones.csv` | `PC1`, `PC2`, `cluster_kmeans`, `cluster_gmm`, `anomalia_score`, `es_anomalia` |
| `dataset_final.csv` | columnas de `patrones.csv` + `PLI_predicho`, `prob_riesgo_alto`, `clase_predicha`, sus versiones OOF (`*_oof`) y de mapa (`*_mapa`), `fuente_pli`, `fuente_prob` |

## 5. Consumidores y dependencias

| Consumidor | Qué lee | Para qué |
|---|---|---|
| `app/streamlit_app.py` | `data/processed/dataset_final.csv` (si falta, `dataset_riesgo.csv`), `reports/mapa_focos.html`, `reports/tables/*.csv|json`, `reports/figures/*.png`, `data/processed/catastro_minero.json` | Tablero de solo lectura: filtros, KPIs, mapa, ranking, modelos, SHAP, calidad de datos y descargas |
| Navegador | `reports/mapa_focos.html` | Visualización interactiva autocontenida (Leaflet/Folium) de focos, clusters, predicciones, celdas 5 km, fondo INGEMMET y catastro |
| `reports/INFORME_PROYECTO.md` | Tablas y figuras de `reports/` | Informe de tesis redactado manualmente; `reports/build_informe_html.py` lo convierte a `INFORME_PROYECTO.html` autocontenido; el PDF es un entregable aparte |
| `reports/RESUMEN_MVP.md` | Se genera al final del pipeline | Resumen ejecutivo automático con cifras y tablas |
| `--solo-mapa` | `dataset_riesgo.csv`, `patrones.csv` (si existe), `predicciones_oof_*.csv`, `fondo_ingemmet_moquegua.csv`, `catastro_minero.json`, `perfil_clusters.csv` | Regenera únicamente `reports/mapa_focos.html` sin reentrenar |
| Tests (`tests/`) | Generan o leen artefactos temporales/versionados | Verifican anti-fuga, índices, fondo INGEMMET, catastro, reporte y filtro departamental |

## 6. Qué hace cada bandera del pipeline

| Bandera | Efecto en el flujo |
|---|---|
| `--solo-datos` | Ejecuta etapas 0–5 y se detiene antes de patrones, modelos, SHAP y mapa |
| `--sin-cache` | Ignora `data/interim/raw_moquegua.pkl` y vuelve a leer el CSV crudo |
| `--sin-tunear` | Omite `RandomizedSearchCV` en los modelos de árboles (excepto cuando ya usa historial por pliegue) |
| `--sin-patrones` | Omite la etapa 6; `patrones.csv` no se actualiza y el mapa/exportación se hacen sin clusters |
| `--solo-mapa` | Salta todo y solo regenera `reports/mapa_focos.html` desde artefactos existentes |

## 7. Resumen mental del recorrido

```text
OEFA CSV (nacional, largo)
  → filtro Sedimento + Moquegua
  → limpieza y normalización
  → dataset ancho (1 fila = 1 muestra)
  → índices de riesgo + sensibilidad con fondo INGEMMET
  → EDA
  → patrones no supervisados (PCA/K-Means/GMM/Isolation Forest)
  → modelos supervisados anti-fuga (regresión PLI y clasificación excede_pel)
  → SHAP
  → ranking, zonas 5 km, mapa interactivo, dataset_final.csv
  → tablero Streamlit e informe de tesis
```

Los únicos datos externos que se incorporan al mapa son el fondo geoquímico de INGEMMET y el catastro minero; ambos son capas de contexto y no entran como variables de entrenamiento.
