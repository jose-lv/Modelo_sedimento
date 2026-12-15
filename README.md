# Plataforma web basada en aprendizaje automático para la identificación de patrones de contaminación por metales y la priorización del monitoreo de sedimentos de cuerpos de agua de Moquegua

Implementación ejecutable del plan de tesis homónimo, sobre el registro público de monitoreos ambientales del OEFA (matriz **sedimento**). Sigue la metodología de **ciencia del diseño (DSR)** y, dentro de la construcción del componente analítico, **CRISP-DM**.

> **Estado:** MVP funcional y reproducible en local. La sección [9. Estado frente al plan de tesis](#9-estado-frente-al-plan-de-tesis) resume las brechas metodológicas y de evaluación que aún deben cerrarse para cumplir el plan completo.

> **Informe completo:** [`reports/INFORME_PROYECTO.md`](reports/INFORME_PROYECTO.md) · [versión HTML autocontenida](reports/INFORME_PROYECTO.html) · [Resumen del MVP](reports/RESUMEN_MVP.md)
>
> **Mapas:** [`reports/mapa_focos.html`](reports/mapa_focos.html) (alterna Moquegua y Perú).

---

## 1. Resultados en una mirada

| Indicador | Valor |
|---|---|
| Muestras de sedimento en Moquegua | **394** (2013–2026) |
| Expedientes de supervisión | **53** |
| Puntos de muestreo normalizados | **193** |
| Distritos | Carumas (288), Torata (78), Ichuña (12), Pacocha (7), El Algarrobal (4), Chojata (3), Ilo (2) |
| Metales del índice (con guía CCME) | As, Cd, Cr, Cu, Hg, Ni, Pb, Zn |
| PLI mediano | **2.44** |
| Muestras con PLI > 1 | **79.7 %** |
| Muestras que exceden ≥ 1 PEL | **66.5 %** (262/394) |
| Nivel de riesgo *Alto* o *Muy alto* | **66.5 %** (262/394) |
| Zonas críticas (celdas de 5 × 5 km) | **15**, todas *Muy alto*: 12 en Carumas y 3 en Torata |
| Mejor modelo de regresión de `log1p(PLI)` | **XGBoost**, R²(log) = **0.823 ± 0.043** (CV agrupada repetida) |
| Mejor modelo de priorización pre-laboratorio | **Random Forest**, ROC-AUC = **0.939 ± 0.023** |
| Validación temporal (2024–2026) | R²(log) = **0.513** (XGBoost); ROC-AUC = **0.824** (regresión logística) |
| Sensibilidad sin arsénico | **43 de 63** muestras *Muy alto* salen de esa categoría |
| Entradas del modelo de priorización | **20**, todas pre-laboratorio (19 base + `hist_unidad`) |
| Variables más influyentes (SHAP de regresión) | **Fe, Mo, Co, Tl, Sb** |

> Las cifras y tablas se regeneran en `reports/tables/`; el resumen corto está en `reports/RESUMEN_MVP.md` y la explicación completa en `reports/INFORME_PROYECTO.md`.

---

## 2. Datos

**Fuente.** `data/raw/Monitoreos_SEDIMENTO.csv` — Registro de monitoreos ambientales del OEFA (matriz sedimento). **257 092 filas** a nivel nacional.

**Filtro a Moquegua.** Se aplica sobre el **primer segmento** de `TXUBIGEO` (departamento), no sobre el ubigeo completo:

| Etapa | Filas |
|---|---:|
| Registro nacional | 257 092 |
| Moquegua (primer segmento de `TXUBIGEO`) | 14 889 |
| Tras reglas de limpieza R1–R10 | 12 254 |
| Dataset ancho (una fila por muestra) | **394 muestras × 107 columnas** |

**Verificación del filtro.** 66 680 filas nacionales tienen varios ubigeos separados por `/`. De ellas, 10 372 mencionan Moquegua pero pertenecen a otra región en su primer segmento: son parte de una supervisión que abarca Amazonas, Cajamarca, Lambayeque, Loreto y Piura, y sus coordenadas caen fuera de la caja UTM 19S de Moquegua (0 de 10 372 dentro). Filtrar por el texto completo habría introducido muestras de todo el país.

### 2.1 Cobertura y calidad

- **91 parámetros** numéricos en el dataset ancho.
- **47 parámetros** con cobertura ≥ 10 % (análisis descriptivo).
- **39 parámetros** con cobertura ≥ 60 % (candidatos a modelado).
- `dataset_ancho.csv` tiene una fila por muestra; `dataset_riesgo.csv` añade índices, nivel de riesgo y variables de modelado; `dataset_final.csv` añade clusters y predicciones.

### 2.2 Placeholders y reglas de limpieza

El CSV codifica celdas vacías como `valor = 0` **sin unidad y sin signo**. No son mediciones: la regla **R5** los elimina.

- 14 889 → 12 834 filas (−2 055).
- Al quitarlos desaparecen los **208 duplicados conflictivos** (dos valores distintos para la misma muestra y parámetro), sin promediar ni descartar muestras.
- Los valores negativos solo aparecen en pruebas ABA (NNP/RNP) y son físicamente válidos; se conservan. Solo se descartan negativos en familias de concentración.
- La bitácora de reglas R1–R10 está en `reports/tables/log_limpieza.csv`.

### 2.3 Censura (valores bajo el límite de detección)

El porcentaje de censura por parámetro se documenta en `reports/tables/censura_por_parametro.csv`. Imputación principal: **LD/2**, con análisis de sensibilidad a LD/√2 y LD. Los parámetros con censura > 80 % se tratan como binarios (detectado / no detectado).

> **Pendiente del plan:** incorporar un método formal para datos censurados (p. ej. Kaplan-Meier, ROS, máxima verosimilitud tobística o imputación múltiple; Helsel, 2012) como escenario principal o comparación obligatoria.

---

## 3. Decisiones metodológicas

### 3.1 Variable objetivo y anti-fuga de datos

El **PLI** se calcula con 8 metales:

```text
PLI = exp( (1/n) · Σ ln( Cᵢ / Bnᵢ ) )      n ≥ 4 metales
```

Si esos metales entran como variables de entrada, el modelo aprende la respuesta y las métricas son ficticias. Por eso:

- **Prohibidos como features**: As, Cd, Cr, Cu, Hg, Ni, Pb, Zn y cualquier columna derivada (`CF_*`, `Igeo_*`, `Bn_*`, `n_metales_sobre_*`, `ratio_pel_*`, `PLI`, `RI`, etc.).
- **Regresión de `log1p(PLI)`**: usa litogénicos no normados, fisicoquímicos, granulometría, hidrocarburos, ratios y coordenadas/tiempo.
- **Priorización (`excede_pel`)**: usa **solo variables conocidas antes del laboratorio** (ubicación, época, tipo de punto, origen del registro, dummies territoriales) más `hist_unidad` calculado por pliegue. Ninguna concentración de laboratorio entra al modelo.
- La regla se verifica en `features.verificar_no_fuga()` (aborta el pipeline) y en `tests/test_no_leakage.py` (falla la suite).

### 3.2 Fondo geoquímico

**Estado actual del MVP:** `Bn` = **percentil 25 local** de cada metal como escenario principal, con sensibilidad a P10, P25, P50, a la corteza de Turekian & Wedepohl (1961) y a un **fondo regional externo INGEMMET**.

**Fondo regional INGEMMET (implementado).** `src/geoquimica_ingemmet.py` consulta la capa **Sedimentos de Quebrada** (`SERV_GEOQUIMICA_2022/MapServer/0`) de GEOCATMIN para `REGION='Moquegua'` y normaliza los 8 metales del índice (As, Cd, Cr, Cu, Hg, Ni, Pb, Zn) a mg/kg:

- **541 muestras** de sedimentos de quebrada (278 de la Franja 1, año 2000; 263 de la cuenca Tambo, año 2013).
- Valores `< LD` se sustituyen por `LD/2` (coherente con `METODO_CENSURA=ld_medio`) y se marcan en columnas `censurado_<metal>`; los `N.R.` quedan como faltantes. Mercurio tiene 6.5 % de censura y Cd 0.4 %.
- Tabla procesada versionada: `data/processed/fondo_ingemmet_moquegua.csv` y metadatos de consulta en `data/processed/fondo_ingemmet_moquegua_meta.json`. La caché cruda de la API queda en `data/raw/` (ignorada por git).
- El escenario `INGEMMET_mediana` usa la mediana robusta: As 13, Cd 1, Cr 22, Cu 36.5, Hg 0.04, Ni 11, Pb 13.3 y Zn 66 mg/kg. En `sensibilidad_fondo.csv` da PLI mediano **0.876** y **43.4 %** con PLI > 1 (Spearman 0.9997 frente al P25 local), frente a 2.445 y 79.7 % del P25 local.
- Comparación por metal en `reports/tables/fondo_geoquimico_por_metal.csv` y figura `reports/figures/21_sensibilidad_fondo.png`.
- El fondo INGEMMET es una **referencia externa de prospección geológico-minera** (no monitoreo ambiental OEFA): se usa solo para el análisis de sensibilidad del Bn y nunca como variable de entrenamiento.

**Pendiente del plan:** el plan exige que el fondo regional publicado sea el **escenario principal**, no solo una sensibilidad. Para promoverlo hace falta justificar la comparabilidad metodológica (digestión, granulometría, año) y la representatividad por cuenca/dominio litológico; también queda pendiente contrastar los umbrales publicados del **INGEMMET Boletín Serie B N.° 43 (Vargas et al., 2017)** —Cuadro 6.1, sin Cd y solo cuenca Tambo— y usar `Geología Regional` de GEOCATMIN para asignar dominio litológico a cada muestra. Hasta entonces el P25 local se conserva como escenario principal y el INGEMMET como referencia regional documentada.

### 3.3 Nivel de riesgo normativo

La guía original proponía clasificar el riesgo por umbrales de PLI. Con estos datos eso no discrimina: el **79.7 %** de las muestras tiene PLI > 1. Se usa una escala anclada en las guías **CCME ISQG/PEL**:

| Nivel | Criterio | Muestras |
|---|---|---:|
| Bajo | ningún metal > ISQG | 19 |
| Medio | ≥ 1 metal > ISQG | 89 |
| Alto | ≥ 1 metal > PEL | 199 |
| Muy alto | ≥ 3 metales > PEL | 63 |
| Sin dato | sin metales del índice | 24 |

El PLI se conserva como variable objetivo de regresión y como indicador continuo; no como definición principal de riesgo.

### 3.4 Variable de clasificación

Se descarta `PLI > 1` (79.7 % positivos, modelo trivialmente optimista) y se usa **`excede_pel`**: la muestra supera el PEL de al menos un metal del índice.

> **Pendiente:** las 24 muestras con `nivel_riesgo = "Sin dato"` tienen actualmente `excede_pel = False` y entran al clasificador. Deben pasar a faltante (`NA`) y excluirse del entrenamiento/evaluación, o documentar explícitamente otra decisión.

### 3.5 Validación

| Esquema | Para qué | Estado |
|---|---|---|
| **GroupKFold repetido (5 semillas)** por `PUNTO_NORMALIZADO` | métricas honestas; un punto nunca cae en train y test a la vez | Implementado |
| **Hold-out temporal** (entrena ≤ 2023, prueba 2024–2026) | escenario real: predecir campañas futuras | Implementado |
| **Bootstrap 95 %** sobre el hold-out | intervalo de confianza de la métrica | Implementado |
| **Permutación** como control de SHAP | verifica que la explicación no dependa de la técnica | Implementado (solo regresión) |
| Agrupación por **`EXPEDIENTE`** y por unidad espacial definida empíricamente | evitar fuga entre campañas/unidades | **Pendiente** |
| Validación aleatoria como contraste | mostrar la diferencia frente a la agrupada | **Pendiente** |
| Baseline de **frecuencia histórica por pliegue** | comparación honesta con el modelo de priorización | **Pendiente** (hoy se usa `DummyClassifier(strategy="prior")`) |
| Curva de calibración / Brier | evaluar probabilidades del clasificador | **Pendiente** |

`PUNTO_NORMALIZADO` normaliza variantes como `ESP-SED-01` → `ESP-SED-1` para evitar fuga espacial entre nombres equivalentes.

### 3.6 Guías de calidad

`config/guias_calidad.csv` contiene ISQG/PEL de CCME para 20 parámetros. CCME no publica valor para **níquel**, así que se complementa con **NOAA ERL/ERM** (20.9 / 51.6 mg/kg) y se deja explícito en la columna `fuente`.

### 3.7 Dos definiciones de «metal dominante»

| Columna | Definición | Para qué sirve |
|---|---|---|
| `metal_dominante` | argmax del **factor de contaminación** `CF = C / Bn` | Detectar anomalías respecto al fondo geoquímico |
| `metal_dominante_normativo` | argmax de `C / PEL` (o `C / ISQG` si el metal no tiene PEL) | Responder qué metal presiona más la norma |

El CF sobrepondera metales con fondo muy bajo (p. ej. Hg). Por eso el **ranking de puntos, las zonas críticas y el mapa** usan `metal_dominante_normativo`; el CF se mantiene como indicador de enriquecimiento relativo.

### 3.8 Mapas interactivos: Moquegua y Perú

`reports/mapa_focos.html` es un **envoltorio** con un botón para alternar entre el mapa de Moquegua y el de todo el Perú. Cada alcance conserva su mapa individual, autocontenido (Folium + Leaflet):

- `reports/mapa_focos_moquegua.html` — MVP de Moquegua.
- `reports/peru/mapa_focos.html` — las 23 regiones del OEFA.

El mapa base es el lienzo claro de Esri con etiquetas de referencia; se evita OpenStreetMap porque bloquea teselas cuando el HTML se abre con `file://`. El panel superior derecho permite cambiar la variable que colorea los puntos:

| Grupo | Capas |
|---|---|
| Observado | riesgo normativo CCME (por defecto), PLI observado |
| Sensibilidad de fondo | PLI con fondo INGEMMET y Cambio de PLI (INGEMMET − P25 local), solo Moquegua |
| Patrones (no son riesgo) | cluster K-Means, cluster GMM |
| Predicho | PLI predicho, probabilidad de exceder ≥ 1 PEL, clase predicha |

Decisiones de lectura:

- **Un solo conjunto de marcadores.** El mapa pinta los puntos una vez y los recolorea desde JavaScript; con el Perú completo el archivo sigue pesando pocos MB.
- **Coordenadas por zona UTM.** El Perú abarca zonas 17S, 18S y 19S; cada fila se proyecta con su `TXZONA`.
- **Clusters ≠ riesgo.** La paleta de clusters es distinta de la escala CCME; un cluster describe una firma química, no un nivel de peligro.
- **Predicciones honestas.** Para muestras con predicción fuera de fold (OOF) se usa esa predicción; si no existe, el popup indica `modelo final (in-sample)`.
- **Anomalías.** La casilla superpone anillos negros discontinuos (Isolation Forest, percentil 95).
- **Celdas de 5 × 5 km.** Se muestran las 15 celdas críticas o todas las celdas con datos. En Perú el código incluye la zona UTM (`18_74_1633`).
- **Trazabilidad.** El popup muestra muestra, distrito, fecha, nivel CCME, PLI, RI, PLI con fondo INGEMMET (cuando existe), metales sobre PEL/ISQG, metal dominante normativo, metal enriquecido por CF, clusters, anomalía, predicciones y fuente de cada predicción.
- **Fondo regional INGEMMET (cambio de PLI).** En el mapa de Moquegua, el selector «PLI con fondo INGEMMET (sensibilidad)» recolorea los puntos con el PLI calculado usando la mediana de los 541 sedimentos de quebrada del INGEMMET, y «Cambio de PLI: INGEMMET − P25 local» muestra directamente ΔPLI por punto (azul = baja el PLI con el fondo regional, rojo = sube). La leyenda resume la comparación (PLI mediano 2.44 → 0.88; muestras con PLI > 1: 79.7 % → 43.4 %), el popup indica el PLI con ambos fondos y si cambia el estado «PLI > 1», y el panel muestra las medianas por metal (mg/kg). Es una referencia externa de prospección (GEOCATMIN, 2000/2013), no monitoreo OEFA; no se muestra en el alcance Perú porque la capa procesada es solo de Moquegua.
- **Concesiones mineras (catastro).** La casilla «Concesiones mineras» dibuja polígonos del catastro minero oficial (fuente `CMI_WGS84.zip`), filtrados a Moquegua en el mapa departamental y completos para Perú. El color resume el estado legal (titulado, en trámite, cantera/planta, extinguido/cautelar) y, al hacer clic en un polígono, el popup muestra nombre de la concesión, estado legal, sustancia y superficie en hectáreas, además del titular, código y distrito. Los polígonos se dibujan solo para la vista actual (con un tope de 5 000) para mantener el mapa ágil. La capa es una referencia de derechos mineros vigentes o históricos: no demuestra que exista actividad minera en el punto.

El tablero de Streamlit mantiene la vista simple por riesgo normativo y el mismo popup enriquecido; incorpora también la capa de concesiones mineras de Moquegua con el mismo popup. El botón de descarga entrega el HTML completo con todas las capas.

### 3.9 ¿Con qué CSV se entrenan los modelos?

El modelo **no** se entrena directamente con el CSV crudo del OEFA. La cadena es:

| Archivo | Papel |
|---|---|
| `data/raw/Monitoreos_SEDIMENTO.csv` | Registro crudo del OEFA (no se modifica). |
| `data/processed/dataset_ancho.csv` | Una fila por muestra, parámetros homologados (sin índices). |
| **`data/processed/dataset_riesgo.csv`** | **Insumo del modelado**: muestra + índices + nivel de riesgo + variables de modelado. |
| `data/processed/dataset_final.csv` | `dataset_riesgo` + clusters + predicciones; es el que consume el tablero. |

Para el alcance Perú, los artefactos equivalentes están en `data/processed/peru/`, `models/peru/` y `reports/peru/`.

### 3.10 Patrones y anomalías

Se aplican **K-Means** y **GMM** sobre concentraciones transformadas (sin índices, coordenadas ni año), más **Isolation Forest** para anomalías. K-Means usa k = 6 y GMM k = 8; los dos primeros componentes explican 34.9 % de la varianza. Los clusters describen asociaciones químicas, no fuentes comprobadas.

> **Pendiente:** evaluar la estabilidad de los clusters (bootstrap/subsampling, ARI/AMI, consenso) y justificar `k` también por estabilidad.

### 3.11 Explicabilidad y calibración

SHAP y permutación se calculan actualmente sobre la **regresión del PLI** (variables litogénicas/contexto), no sobre el clasificador de priorización.

> **Pendiente:** SHAP/permutación del modelo de priorización (`clasificacion_riesgo`) y calibración del clasificador (curva de confiabilidad, Brier/ECE).

---

## 4. Estructura del proyecto

```text
Modelo_sedimento/
├── run_pipeline.py            # orquestador único (DSR / CRISP-DM)
├── requirements.txt
├── config/
│   ├── parametros.csv         # equivalencias de parámetros OEFA → nombre estándar
│   ├── guias_calidad.csv      # ISQG/PEL (CCME + complemento NOAA)
│   ├── run_config.json        # semillas, versiones, sha256 del CSV
│   └── peru/                  # configuración y guías del alcance Perú
├── data/
│   ├── raw/                   # CSV original del OEFA (no se modifica)
│   ├── interim/               # caché de la carga filtrada (Moquegua)
│   ├── interim/peru/          # caché de la carga nacional
│   ├── processed/             # dataset_ancho, dataset_riesgo, patrones, predicciones
│   └── processed/peru/        # los mismos artefactos para el Perú completo
├── src/
│   ├── config.py              # decisiones centrales, rutas y alcances
│   ├── load.py                # carga + filtro departamental opcional
│   ├── parametros.py          # homologación de nombres y unidades
│   ├── clean.py               # reglas R1–R10 con bitácora
│   ├── features.py            # cobertura, derivadas, matriz anti-fuga
│   ├── geoquimica_ingemmet.py # fondo regional de sedimentos de quebrada (GEOCATMIN)
│   ├── indices.py             # CF, Igeo, PLI, RI, nivel_riesgo, sensibilidad
│   ├── models.py              # pipelines, CV agrupada, hold-out, bootstrap
│   ├── patterns.py            # K-Means, GMM, PCA, Isolation Forest
│   ├── explain.py             # SHAP + permutación
│   ├── plots.py               # todas las figuras
│   ├── eda.py                 # tablas y figuras exploratorias
│   ├── report.py              # mapas, ranking, resumen, checklist
│   └── utils.py               # logging, guardado, hashing
├── app/streamlit_app.py       # tablero (5 pantallas)
├── notebooks/                 # 01–05, narrativa exploratoria
├── tests/                     # 42 pruebas: anti-fuga, índices, fondo INGEMMET, alcance, mapa y catastro
└── reports/
    ├── figures/               # PNG del alcance Moquegua
    ├── tables/                # CSV/JSON del alcance Moquegua
    ├── logs/                  # bitácoras de ejecución
    ├── mapa_focos.html        # envoltorio con botón Moquegua / Perú
    ├── mapa_focos_moquegua.html
    ├── RESUMEN_MVP.md
    ├── INFORME_PROYECTO.md|html
    └── peru/                  # figuras, tablas, mapa e informe del Perú
```

---

## 5. Instalación y ejecución

```bash
# 1. Entorno (Python 3.11–3.12)
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

# 2. Pipeline completo de Moquegua (datos → EDA → patrones → modelos → SHAP → mapa)
python run_pipeline.py

# 3. Pipeline completo de todo el Perú (artefactos en subcarpetas peru/)
python run_pipeline.py --alcance peru

# 4. Solo la etapa de datos (rápido, sin modelos)
python run_pipeline.py --solo-datos
python run_pipeline.py --alcance peru --solo-datos

# 5. Regenerar solo los mapas desde artefactos existentes
python run_pipeline.py --solo-mapa
python run_pipeline.py --alcance peru --solo-mapa

# 6. Informe nacional (Markdown + HTML autocontenido)
python reports/build_informe_peru.py

# 7. Tablero
streamlit run app/streamlit_app.py

# 8. Pruebas
python -m pytest -q
```

**Opciones del pipeline**

| Flag | Efecto |
|---|---|
| `--alcance {moquegua,peru}` | elige el alcance; por defecto `moquegua` |
| `--sin-cache` | ignora la caché intermedia y relee el CSV crudo |
| `--sin-tunear` | omite `RandomizedSearchCV` (más rápido) |
| `--sin-patrones` | omite clustering y anomalías |
| `--solo-datos` | se detiene antes del modelado |
| `--solo-mapa` | regenera mapa individual y envoltorio desde artefactos |

**Alcance Perú.** No aplica filtro departamental: conserva todas las muestras de la matriz `Sedimento`. Usa un fondo geoquímico nacional (P25 de todo el país), coordenadas por zona UTM (17S/18S/19S) y celdas de 5 × 5 km con la zona en el identificador. No sobrescribe artefactos de Moquegua. El fondo nacional también es provisional frente al requisito del plan.

**Ruta del CSV.** Por defecto `data/raw/Monitoreos_SEDIMENTO.csv`; se puede sobreescribir con la variable de entorno `OEFA_CSV`.

**Capa de concesiones mineras.** El ZIP oficial `CMI_WGS84.zip` se ubica en `data/raw/` (o se indica con la variable `CMI_ZIP`). El pipeline lo procesa a `data/processed/catastro_minero.json` (Moquegua) y `data/processed/peru/catastro_minero.json` (Perú), que ya están versionados; si la capa procesada no existe, se reconstruye automáticamente al generar los mapas.

**Nota para clones desde GitHub.** El CSV crudo (~98 MB) y los archivos intermedios **no se versionan** por tamaño (están en `.gitignore`). Descarga `Monitoreos_SEDIMENTO.csv` del portal de datos abiertos del OEFA y guárdalo en `data/raw/`. Sin ese archivo el pipeline se detiene en el paso 1. Los artefactos de `data/processed/`, `models/` y `reports/` sí se incluyen, de modo que el tablero funciona sin reentrenar.

---

## 6. Modelos

Se comparan cuatro enfoques por tarea: *baseline*, modelo lineal regularizado, Random Forest y XGBoost. La imputación y el escalado viven **dentro** del `Pipeline`, de modo que nunca se filtran estadísticos del test al train.

### 6.1 Regresión de `log1p(PLI)`

| Modelo | R² (log) | RMSE (log) | MAE (log) | R² (escala PLI) |
|---|---:|---:|---:|---:|
| **XGBoost** | **0.823 ± 0.043** | 0.262 | 0.197 | 0.774 |
| Random Forest | 0.781 ± 0.046 | 0.292 | 0.222 | 0.689 |
| Ridge | 0.675 ± 0.087 | 0.354 | 0.279 | 0.606 |
| Media (baseline) | −0.031 ± 0.050 | 0.640 | 0.535 | −0.085 |

n = 357 muestras, 45 variables, 170 grupos espaciales, 25 evaluaciones (5 folds × 5 semillas).

**Diagnóstico fuera de fold:** R² = **0.843**. En el **hold-out temporal** (2024–2026): XGBoost R²(log) = **0.513**, RMSE(log) = 0.354, MAE(log) = 0.257; media bootstrap = **0.503 [0.232, 0.724]** (n train/test = 308/49). En este pliegue Ridge obtiene R²(log) = 0.570.

### 6.2 Clasificación de `excede_pel` (priorización pre-laboratorio)

| Modelo | F1 | ROC-AUC | PR-AUC | Balanced accuracy |
|---|---:|---:|---:|---:|
| **Random Forest** | 0.922 ± 0.030 | **0.939 ± 0.023** | 0.965 | 0.898 |
| XGBoost | 0.916 ± 0.024 | 0.937 ± 0.019 | **0.967** | 0.882 |
| Regresión logística | 0.904 ± 0.032 | 0.918 ± 0.036 | 0.950 | 0.893 |
| Prior (baseline) | 0.800 ± 0.018 | 0.500 | 0.666 | 0.500 |

n = 394, **20 variables pre-laboratorio** (19 base + `hist_unidad` calculado por pliegue), 193 grupos espaciales, 25 evaluaciones.

**Fuera de fold:** ROC-AUC = **0.938**. En el **hold-out temporal** (2024–2026, n train/test = 331/63): regresión logística ROC-AUC = **0.824**; Random Forest ROC-AUC = **0.798 [0.679, 0.909]**.

El rendimiento del clasificador es alto porque el historial de la unidad espacial y el contexto territorial resumen patrones persistentes de excedencia. No usa ninguna concentración de laboratorio de la misma muestra; aun así, debe leerse como **capacidad de priorizar puntos a muestrear**, no como prueba de causalidad.

### 6.3 Interpretación (regresión del PLI)

Las variables que más empujan la predicción del PLI son **Fe, Mo, Co, Tl y Sb** (con `ratio_Ca_Mg` también entre las primeras). La concordancia con la importancia por permutación es **9 de 10**.

La lectura geoquímica es coherente con un sistema mineralizado de tipo pórfido/epitermal: Fe como fase portadora y Mo-Co-Tl-Sb como trazadores de alteración hidrotermal. Ninguno de los 8 metales que componen el PLI entra al modelo.

`reports/tables/shap_importancia_regresion_pli.csv`, `reports/tables/importancia_permutacion_regresion_pli.csv` y `reports/tables/resumen_shap_regresion_pli.json` contienen el detalle.

### 6.4 Zonas críticas

Las 394 muestras se agregaron en celdas UTM de **5 × 5 km** y se ordenaron por severidad normativa, **límite inferior del IC 95 % de Wilson** del porcentaje de muestras en *Alto/Muy alto*, número de puntos y PLI mediano. Las 15 celdas del ranking son **todas *Muy alto*** y cubren **230 muestras (58 %)**: **12 en Carumas** y **3 en Torata**. El metal de mayor presión normativa es el **arsénico en 12 celdas**, con plomo en `63_1622` y cobre en `62_1622` y `64_1621` (Torata).

| Celda | Distrito | Muestras | Puntos | PLI mediano | % alto/muy alto | IC95 inferior |
|---|---|---:|---:|---:|---:|---:|
| `74_1633` | Carumas | 79 | 68 | 3.86 | 94.9 | 87.6 |
| `73_1633` | Carumas | 37 | 33 | 3.79 | 97.3 | 86.2 |
| `70_1634` | Carumas | 24 | 14 | 4.11 | 100 | 86.2 |
| `72_1632` | Carumas | 19 | 10 | 3.69 | 100 | 83.2 |

La tabla completa está en `reports/tables/zonas_criticas.csv`. La celda con PLI mediano más alto (`62_1636`, 14.3) tiene una sola muestra: es un indicio, no prevalencia de zona.

**Sensibilidad sin arsénico.** Al excluir el arsénico del índice, el PLI mediano baja de 2.445 a 2.134, el porcentaje que supera algún PEL cae de 66.5 % a 41.4 % y las muestras *Muy alto* pasan de 63 a 20 (**43 salen de esa categoría**; 178 cambian de nivel; Spearman = 0.970). Ver `reports/tables/sensibilidad_sin_arsenico.csv`.

---

## 7. Tablero

`streamlit run app/streamlit_app.py` abre cinco pantallas:

1. **Resumen** — KPIs, distribución del nivel de riesgo, metales sobre PEL.
2. **Mapa** — puntos coloreados por nivel normativo, con filtros laterales, popup enriquecido y descarga del HTML completo.
3. **Ranking** — puntos críticos ordenados por severidad y PLI, con metal de mayor presión normativa, metal más enriquecido por CF, variable SHAP dominante, zonas críticas y exploración de una muestra.
4. **Modelo** — métricas de CV, hold-out temporal, IC bootstrap, SHAP y control por permutación.
5. **Datos** — explorador con vistas por grupo de columnas, calidad de datos y descarga del subconjunto filtrado.

El tablero es **de solo lectura**: consume los artefactos del pipeline. **Pendiente:** desplegarlo en un entorno accesible públicamente y medir tiempos de respuesta.

---

## 8. Pruebas y calidad

```bash
python -m pytest -q     # 42 pruebas
```

- `tests/test_no_leakage.py` — los 8 metales del índice y sus derivadas nunca entran como features; `verificar_no_fuga` aborta; ninguna feature reproduce el PLI (|r| < 0.95).
- `tests/test_indices.py` — PLI = media geométrica de CF, Igeo = log2(CF/1.5), RI ponderado por toxicidad, mínimo de 4 metales, cortes de nivel, coherencia PEL > ISQG en las guías.
- `tests/test_geoquimica_ingemmet.py` — lectura de valores censurados (`<LD`, `N.R.`), normalización de la capa de sedimentos de quebrada, mediana regional, comparación por metal y escenario `INGEMMET_mediana` en la sensibilidad del PLI.
- `tests/test_report.py` — zonas agregadas y ordenadas por severidad; `top=None` devuelve todas las celdas; ranking con `metal_dominante_normativo`; geometría de celdas UTM; capas del mapa; escenario y cambio de PLI por fondo INGEMMET en el mapa; unión de predicciones por `id_muestra`.
- `tests/test_alcance.py` - coherencia del alcance Perú y sus configuraciones.
- `tests/test_catastro.py` - lectura del catastro minero, capa procesada de Moquegua, colores por estado legal y popup de concesión en el mapa.

**Pendiente para evaluación ISO/IEC 25010:** cobertura ≥ 70 % (`pytest-cov`), análisis estático, pruebas de integración y de los módulos de carga/limpieza/features/modelos/patrones/explicación, reglas de rango plausible y medición de tiempos de respuesta.

---

## 9. Estado frente al plan de tesis

### Ya cubierto por el MVP

- Pipeline de un comando con bitácora R1–R10 y manejo de censura LD/2 con sensibilidad.
- Nivel de riesgo ISQG/PEL y análisis de sensibilidad sin arsénico.
- K-Means, GMM e Isolation Forest; tres algoritmos comparados en cada tarea supervisada.
- Validación agrupada por punto, hold-out temporal, bootstrap y anti-fuga automatizado.
- SHAP + permutación en la regresión del PLI.
- Mapa interactivo con capa de concesiones mineras, escenario de cambio de PLI con fondo INGEMMET en Moquegua, tablero local, alcance Perú y 42 pruebas.
- Fondo regional INGEMMET (541 sedimentos de quebrada de Moquegua) como escenario de sensibilidad documentado.
- Predictores de priorización exclusivamente pre-laboratorio e historial por pliegue sin fuga.

### Brechas por cerrar

| Requisito del plan | Estado actual | Acción necesaria |
|---|---|---|
| Fondo regional de fuente publicada | P25 local como principal; escenario INGEMMET (GEOCATMIN, 541 sedimentos) ya calculado como sensibilidad | Promover el fondo publicado a escenario principal justificando comparabilidad metodológica; contrastar umbrales del Boletín 43 y dominio litológico; resolver cobertura de Torata/Ilo |
| Contexto: cuenca y distancia a componentes mineros | Ausentes | Integrar capas oficiales (ANA/IGN/MINEM/GEOCATMIN) y añadirlas a `FEATURES_PRELAB` |
| Validación por expediente y unidad espacial empírica | Solo por punto | Definir/justificar la unidad espacial, validar por `EXPEDIENTE` y por esa unidad, y reportar contraste con validación aleatoria |
| Baseline de frecuencia histórica por pliegue | `DummyClassifier` prior | Implementar baseline de tasa histórica de la unidad calculada solo con train de cada pliegue |
| SHAP del modelo de priorización | Solo regresión del PLI | Calcular SHAP/permutación también para `clasificacion_riesgo` |
| Calibración del clasificador | Ausente | Curva de confiabilidad/reliability, Brier, ECE o pendiente/intercepto |
| Etiqueta `excede_pel` en muestras sin metales | 24 `Sin dato` con `False` | Pasar a `NA` y excluirlas del clasificador (o documentar decisión) |
| Censura formal (Helsel, 2012) | Solo sustitución LD | Implementar Kaplan-Meier/ROS/MLE/IM y comparar |
| Estabilidad de clusters | No medida | Bootstrap/subsampling, ARI/AMI y consenso; justificar `k` |
| Requisitos, arquitectura y diccionario de datos | Ausentes | Crear documentos en `docs/` con trazabilidad y atributos ISO/IEC 25010 |
| Evaluación ISO/IEC 25010 | Sin métricas | Cobertura ≥ 70 %, análisis estático, pruebas de integración y medición de tiempos |
| Visor desplegado | Solo local | Desplegar Streamlit/mapa y documentar URL e instrucciones |
| Reproducibilidad en entorno limpio y otra región sin cambiar código | Parcial (`--alcance peru`) | Documentar corrida limpia y parametrizar alcance regional sin editar `config.py` |
| Validez externa | Ausente | Contrastar focos con De los Santos Valladares et al. (2022), INDECI-COEN (2024) y Contraloría (2024) |
| Tesis y artículo científico | Ausentes | Redactar manuscrito de tesis y artículo, y registrar envío |

---

## 10. Limitaciones

1. **Muestreo no probabilístico.** Las campañas del OEFA priorizan zonas de influencia minera; los porcentajes no son prevalencia poblacional.
2. **Datos censurados.** La imputación LD/2 es estándar pero introduce sesgo; por eso se reporta el análisis de sensibilidad. Falta un método formal.
3. **Fondo geoquímico sensible a la fuente.** El P25 local no es un fondo publicado; ya se calcula un escenario INGEMMET, pero sus muestras de prospección (2000/2013) no son directamente equivalentes al monitoreo OEFA y el resultado del PLI depende del fondo elegido para valores absolutos.
4. **Deriva temporal.** El hold-out 2024–2026 tiene 49 muestras (regresión) y 63 (clasificación); el IC bootstrap es obligatorio para leerlo.
5. **Causalidad.** SHAP explica el modelo, no el mecanismo ambiental. Las hipótesis de causa requieren verificación de campo.
6. **Resolución espacial.** 193 puntos para todo un departamento; el mapa muestra puntos y celdas, no superficies continuas de riesgo. El tamaño de celda aún no tiene justificación empírica.
7. **Clusters y arsénico.** Los clusters tienen separación moderada y estabilidad no cuantificada; al excluir arsénico 43 de 63 muestras *Muy alto* cambian de nivel.
8. **Contexto incompleto.** Faltan cuenca y distancia a componentes mineros en el modelo de priorización.
9. **Dependencia del historial.** El clasificador se apoya en `hist_unidad`; su desempeño debe interpretarse como priorización, no como diagnóstico químico.

---

## 11. Reproducibilidad

`config/run_config.json` registra en cada ejecución: fecha, versiones de Python, pandas, numpy y scikit-learn, semillas (`42, 7, 2026, 1234, 99`), número de folds, sha256 del CSV crudo, método de censura, percentil de fondo, metales del índice, umbrales de cobertura y año de corte temporal.

```bash
python run_pipeline.py --sin-cache   # reconstrucción total desde el CSV
```

---

## 12. Referencias metodológicas

- Hakanson, L. (1980). An ecological risk index for aquatic pollution control. *Water Research*, 14(8), 975–1001.
- Müller, G. (1969). Index of geoaccumulation in sediments of the Rhine River. *GeoJournal*, 2(3), 108–118.
- CCME (1999–2002). *Canadian Sediment Quality Guidelines for the Protection of Aquatic Life* — ISQG/PEL de agua dulce.
- Turekian, K. K. & Wedepohl, K. H. (1961). Distribution of the elements in some major units of the Earth's crust. *GSA Bulletin*, 72(2), 175–192.
- Lundberg, S. M. & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
- NOAA (1996). *Sediment Quality Guidelines* — ERL/ERM (complemento para Ni).
- Vargas, L., Perez, V., Castañeda, D., Tacuche, E., Pajares, C., Aguilar, P., De la Cruz, C., Pascual, O. & Vargas, J. (2017). *Prospección geoquímica de segunda fase en la cuenca Tambo: subcuencas Medio Tambo, Coralaque, Medio Alto Tambo, Ichuña y Alto Tambo*. INGEMMET, Boletín Serie B: Geología Económica, 43, 182 p.
- Helsel, D. R. (2012). *Statistics for Censored Environmental Data Using Minitab and R*. Wiley.
- INGEMMET (2022). *GEOCATMIN — Servicio REST `SERV_GEOQUIMICA_2022`, capa Sedimentos de Quebrada*. Instituto Geológico, Minero y Metalúrgico. `https://geocatmin.ingemmet.gob.pe/arcgis/rest/services/SERV_GEOQUIMICA_2022/MapServer/0`.
