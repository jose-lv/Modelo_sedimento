# Informe del proyecto

## Modelo de aprendizaje automático para identificar patrones de contaminación y estimar el riesgo en sedimentos del Perú

**Documento explicativo del alcance nacional**  
Fuente de datos: Registro de Monitoreos Ambientales del OEFA, matriz sedimento  
Periodo analizado: 2011–2026  
Muestras: 6,385 · Puntos de muestreo: 3,381 · Regiones: 23 · Distritos: 205

> Este informe es el gemelo nacional del informe de Moquegua. Moquegua sigue 
> siendo un subconjunto de este universo y conserva su propio informe y su 
> propio mapa. Los dos alcances comparten método, pero **no** comparten fondo 
> geoquímico ni conjunto de entrenamiento.

---

## Contenido

1. [Resumen ejecutivo](#1-resumen-ejecutivo)
2. [Qué se buscó y por qué](#2-qué-se-buscó-y-por-qué)
3. [Cómo se trabajó: vista general](#3-cómo-se-trabajó-vista-general)
4. [Preparación de los datos](#4-preparación-de-los-datos)
5. [Análisis exploratorio y primeras señales](#5-análisis-exploratorio-y-primeras-señales)
6. [Medidas de contaminación](#6-medidas-de-contaminación)
7. [Clasificación de los niveles de riesgo](#7-clasificación-de-los-niveles-de-riesgo)
8. [Patrones de contaminación](#8-patrones-de-contaminación)
9. [Modelos supervisados](#9-modelos-supervisados)
10. [Explicación con SHAP](#10-explicación-con-shap)
11. [Zonas críticas](#11-zonas-críticas)
12. [Tablero, pruebas y reproducibilidad](#12-tablero-pruebas-y-reproducibilidad)
13. [Limitaciones](#13-limitaciones)
14. [Conclusiones](#14-conclusiones)
15. [Glosario breve](#15-glosario-breve)
16. [Anexo: figuras y archivos](#16-anexo-figuras-y-archivos)

---

## 1. Resumen ejecutivo

Este informe aplica el MVP de aprendizaje automático a **todas las muestras de 
sedimento publicadas por el OEFA**, sin restringirse a un departamento. Responde 
las mismas dos preguntas del caso Moquegua:

1. **¿Qué patrones de contaminación existen?** Combinaciones de metales y otros 
   parámetros que aparecen juntas en las muestras.
2. **¿Qué riesgo tienen esas muestras y dónde se concentra?** Usando guías CCME 
   ISQG/PEL y modelos predictivos con validación agrupada por punto.

### Resultados principales

| Indicador | Resultado |
|---|---:|
| Muestras de sedimento en el Perú | **6,385** |
| Puntos de muestreo normalizados | **3,381** |
| Regiones con muestras | **23** |
| Distritos con muestras | **205** |
| Periodo | **2011–2026** |
| Metales usados en los índices | **8**: As, Cd, Cr, Cu, Hg, Ni, Pb, Zn |
| PLI mediano (fondo P25 nacional) | **3.20** |
| Muestras con PLI > 1 | **76.9 %** |
| Muestras que exceden al menos un PEL | **52.2 %** |
| Nivel de riesgo *Alto* o *Muy alto* | **52.2 %** (3,336 de 6,385) |
| Zonas críticas de 5 × 5 km | **757** (top 15; 15 *Muy alto* en el top) |
| Mejor modelo de regresión del PLI | **XGBoost**, R²(log) = **0.879 ± 0.012** |
| Mejor modelo de clasificación de excedencia del PEL | **RandomForest**, ROC-AUC = **0.978 ± 0.004** |
| Validación temporal (2024–2026) | R²(log) = **0.863**; ROC-AUC = **0.975** |
| Variables más influyentes (SHAP) | **Manganeso, Antimonio, Hierro, COORD_NORTE, Talio** |

> **En una frase:** a escala nacional los sedimentos del OEFA muestran una 
> excedencia normativa muy extendida, con focos que se concentran en unas pocas 
> regiones y cuencas; los modelos aprenden el contexto geoquímico y temporal, no 
> los metales del índice, y generalizan razonablemente a campañas futuras.

---

## 2. Qué se buscó y por qué

### 2.1 El problema ambiental

Los sedimentos de ríos, quebradas y lagunas acumulan metales y otros 
contaminantes. A diferencia del agua, que cambia rápidamente, el sedimento 
funciona como una **memoria** de lo que ocurrió durante meses o años. Por eso 
es clave para detectar fuentes mineras o geogénicas, zonas de acumulación, 
riesgos ecológicos y cambios en el tiempo.

El Perú combina una geología joven y metalogénicamente rica con una larga 
historia minera. No todas las concentraciones altas son antrópicas: algunas 
provienen de la propia roca. Distinguir **enriquecimiento respecto al fondo** 
de **excedencia respecto a una norma** sigue siendo la decisión central.

### 2.2 Los objetivos concretos

1. **Preparar** el registro público del OEFA en una base limpia, una fila por muestra.
2. **Calcular índices** de contaminación y comparar con guías de calidad.
3. **Clasificar** las muestras en niveles de riesgo comprensibles.
4. **Identificar patrones** químicos con técnicas no supervisadas.
5. **Predecir** el PLI y la probabilidad de exceder el PEL.
6. **Explicar** las predicciones con SHAP.
7. **Localizar** puntos y zonas críticas en todo el país.
8. **Comparar** el resultado nacional con el caso Moquegua sin confundirlos.

### 2.3 Qué significa “patrón” en este informe

Un **patrón de contaminación** es una **firma química recurrente**: un grupo de 
muestras que, después de escalar sus concentraciones, se parecen entre sí y se 
diferencian de las demás. Un patrón puede ser “Pb–As–Fe–Ba” o “Zn–Cu–Cd–Ni”. 
Esas combinaciones sugieren procesos comunes, pero **no prueban una causa**.

---

## 3. Cómo se trabajó: vista general

El proyecto sigue las seis fases de **CRISP-DM**:

```text
1. Comprensión del problema
        ↓
2. Comprensión de los datos  →  filtro matriz sedimento, todo el Perú
        ↓
3. Preparación de los datos  →  limpieza R1–R10, formato ancho
        ↓
4. Modelado                  →  índices, clusters, modelos supervisados
        ↓
5. Evaluación                →  CV agrupada, hold-out temporal, SHAP
        ↓
6. Despliegue                →  mapas, tablero, informe, pruebas
```

Todo el alcance nacional se ejecuta con:

```bash
python run_pipeline.py --alcance peru
```

Los artefactos se guardan en `data/processed/peru/`, `data/interim/peru/`, 
`reports/peru/` y `models/peru/`. El pipeline de Moquegua no se modifica ni se 
sobrescribe.

---

## 4. Preparación de los datos

### 4.1 La fuente

Se usa el archivo `data/raw/Monitoreos_SEDIMENTO.csv` del OEFA. El archivo crudo 
nunca se modifica. Para el alcance Perú se conservan **todas** las filas cuya 
matriz es `Sedimento`; no se aplica filtro departamental.

### 4.2 Filtro y caché

La carga nacional retuvo **6,385** muestras útiles. La caché intermedia se 
identifica por el hash del CSV y por el alcance (`raw_peru.pkl`), de modo que 
Moquegua y Perú no comparten caché.

| regla                                   |   filas_antes |   filas_despues |   filas_eliminadas |   pct_eliminado | motivo                                                 |
|:----------------------------------------|--------------:|----------------:|-------------------:|----------------:|:-------------------------------------------------------|
| Filtro matriz = Sedimento               |        257092 |          257092 |                  0 |               0 | El estudio es de sedimentos; se descartan agua y suelo |
| Sin filtro departamental (alcance Perú) |        257092 |          257092 |                  0 |               0 | Se conservan las 23 regiones con muestras de sedimento |

### 4.3 Limpieza: reglas R1–R10

Las reglas son las mismas del MVP de Moquegua: consolidar valores, normalizar 
unidades a mg/kg, marcar censura, descartar placeholders, separar lixiviados, 
resolver duplicados y validar coordenadas UTM. En el alcance nacional se 
aceptan las zonas UTM **17S, 18S y 19S**, y cada fila se proyecta con su propia 
zona.

| regla                                             |   filas_antes |   filas_despues |   filas_eliminadas | motivo                                                                       |
|:--------------------------------------------------|--------------:|----------------:|-------------------:|:-----------------------------------------------------------------------------|
| R1 Consolidar columnas de valor                   |        257092 |          257092 |                  0 | Una sola columna 'valor' por registro                                        |
| R4 Descartar valor no numérico                    |        257092 |          256926 |                166 | Texto, celdas vacías o '-' en todas las columnas de valor                    |
| R5 Descartar placeholders (0 sin unidad ni signo) |        256926 |          232530 |              24396 | Filas espejo del OEFA: 0.0 sin unidad ni signo que duplican la medición real |
| R6 Excluir ensayos de lixiviación (mg/L)          |        232530 |          218138 |              14392 | Otra matriz de exposición: no comparable con mg/kg de sedimento              |
| R7a Excluir unidad no convertible                 |        218138 |          218052 |                 86 | Unidades como 'g', 'sin unidad' o de campo en concentraciones                |
| R7b Excluir concentraciones negativas             |        218052 |          218052 |                  0 | Físicamente imposibles; los negativos de ABA (NNP/RNP) se conservan          |
| R8 Consolidar duplicados (muestra, parámetro)     |        218052 |          217828 |                224 | Se conserva la mediana; 33 pares tenían valores distintos                    |

### 4.4 Del dataset limpio al dataset de modelado

- **Muestras**: 6,385
- **Puntos normalizados**: 3,381
- **Columnas del dataset de riesgo**: 194
- **Periodo**: 2011–2026

El pipeline escribe tres archivos con roles distintos:

| Archivo | Contenido | Uso |
|---|---|---|
| `dataset_ancho.csv` | Una fila por muestra, parámetros homologados y derivados; sin índices. | Datos limpios y preprocesados. |
| `dataset_riesgo.csv` | `dataset_ancho` + CF, Igeo, PLI, RI, nivel de riesgo y variables de modelado. | **Insumo del ML supervisado y no supervisado.** |
| `dataset_final.csv` | `dataset_riesgo` + clusters + predicciones. | Salida enriquecida para mapa y tablero; no se usa para entrenar. |

El análisis no supervisado usa solo las columnas de concentración de `dataset_riesgo` (sin índices, ratios, coordenadas ni año); el supervisado construye desde el mismo archivo una matriz de 54 variables que excluye los 8 metales del índice. No hay dos datasets limpios distintos: hay **una base común** y dos selecciones de columnas.

La celda espacial de 5 × 5 km incluye la zona UTM (`18_74_1633`) para evitar 
que dos celdas de zonas distintas compartan identificador.

### 4.5 Distribución de las muestras

Regiones con mayor proporción de muestras en nivel *Alto* o *Muy alto* (top 8):

| Región | Muestras | % Alto o Muy alto |
|---|---:|---:|
| PASCO | 331 | 97.9 % |
| HUANCAVELICA | 386 | 95.9 % |
| TACNA | 54 | 94.4 % |
| HUANUCO | 69 | 92.8 % |
| CAJAMARCA | 456 | 92.3 % |
| ANCASH | 282 | 91.5 % |
| LA LIBERTAD | 231 | 87.9 % |
| JUNIN | 433 | 87.3 % |

---

## 5. Análisis exploratorio y primeras señales

### 5.1 Cobertura de parámetros

![Cobertura de parámetros](figures/01_cobertura_parametros.png)

La cobertura determina qué parámetros entran al análisis descriptivo y cuáles 
al modelo. El detalle está en `reports/peru/tables/cobertura_parametros.csv`.

### 5.2 Censura: valores bajo el límite de detección

![Censura por parámetro](figures/02_censura_parametros.png)

Los valores `<` se sustituyen por la mitad del límite de detección en el 
escenario principal; el análisis de sensibilidad compara LD/2, LD/√2 y LD.

### 5.3 Distribuciones de concentración

![Distribuciones](figures/03_distribuciones.png)

### 5.4 Correlaciones entre contaminantes

![Correlaciones](figures/04_correlaciones.png)

---

## 6. Medidas de contaminación

### 6.1 Fondo geoquímico nacional (Bn)

Para el alcance Perú, el fondo es el **percentil 25 de todas las muestras 
nacionales**. Es un fondo distinto del local de Moquegua; por eso los valores 
de PLI de ambos informes no deben compararse uno a uno, sino por su 
distribución y por el nivel normativo (ISQG/PEL), que sí es común.

| escenario   |   mediana_PLI |   pct_PLI_mayor_1 |   spearman_vs_P25 |
|:------------|--------------:|------------------:|------------------:|
| P10         |         7.537 |              87.8 |             1     |
| P25         |         3.198 |              76.9 |             1     |
| P50         |         1.04  |              46.8 |             1     |
| Corteza     |         0.811 |              39   |             0.999 |

### 6.2 Factor de contaminación (CF) e Igeo

CF = C / Bn e Igeo = log2(C / (1.5 · Bn)). Se calculan por metal y se resumen 
en `CF_max`, `Igeo_max` y el metal dominante.

### 6.3 Índice de carga de contaminación (PLI)

PLI = (∏ CF_i)^(1/n). Se exige un mínimo de 4 de los 8 metales para calcularlo. 
En el Perú, el PLI mediano es **3.20** y el **76.9 %** de 
las muestras supera 1.

### 6.4 Índice de riesgo ecológico (RI)

RI = Σ Tr_i · CF_i, con los factores tóxicos de Hakanson (1980).

### 6.5 Comparación con guías de calidad (ISQG y PEL)

El **52.2 %** de las muestras excede el PEL de al menos un metal del 
índice. Esta es la lectura normativa principal, porque no depende del fondo.

![Excedencias por parámetro](figures/19_excedencias.png)

---

## 7. Clasificación de los niveles de riesgo

### 7.1 Por qué no usar solo PLI

El PLI depende del fondo elegido. Para comunicar riesgo se usa un nivel anclado 
en las guías CCME, que es comparable entre regiones:

| Nivel | Criterio | Muestras | % |
|---|---|---:|---:|
| Bajo | ningún metal > ISQG | 1,045 | 16.4 % |
| Medio | ≥1 metal > ISQG | 1,434 | 22.5 % |
| Alto | ≥1 metal > PEL | 1,534 | 24.0 % |
| Muy alto | ≥3 metales > PEL | 1,802 | 28.2 % |
| Sin dato | sin metales del índice | 570 | 8.9 % |

### 7.2 Riesgo por región

| region       |   % Alto o Muy alto |
|:-------------|--------------------:|
| PASCO        |                97.9 |
| HUANCAVELICA |                95.9 |
| TACNA        |                94.4 |
| HUANUCO      |                92.8 |
| CAJAMARCA    |                92.3 |
| ANCASH       |                91.5 |
| LA LIBERTAD  |                87.9 |
| JUNIN        |                87.3 |

### 7.3 Mapas de riesgo

![Mapa de PLI](figures/07_mapa_pli.png)

![Mapa de nivel de riesgo](figures/07_mapa_nivel_riesgo.png)

### 7.4 Evolución temporal

![Serie temporal](figures/06_serie_temporal.png)

---

## 8. Patrones de contaminación

### 8.1 Qué se hizo

Se estandarizaron las concentraciones y se aplicaron PCA, K-Means, GMM e 
Isolation Forest. Los clusters describen **firmas químicas**, no niveles de 
riesgo.

### 8.2 PCA y selección de clusters

![PCA y clusters](figures/09_pca_clusters.png)

![Selección de k](figures/10_seleccion_k.png)

- Clusters K-Means: **3**
- Componentes GMM: **8**
- Varianza explicada por PC1+PC2: **43.0 %**
- Muestras anómalas (Isolation Forest, p95): **320**

### 8.3 Perfil químico de cada cluster

|   cluster |   n_muestras | elementos_dominantes                   |   z_max | elementos_depletados      |   z_min |   mediana_global_mg_kg |
|----------:|-------------:|:---------------------------------------|--------:|:--------------------------|--------:|-----------------------:|
|         0 |         4171 | Vanadio, Titanio, Sodio, Aluminio      |    0.29 | Plata, Plomo, Cadmio      |   -0.42 |                 13.038 |
|         1 |          765 | Antimonio, Estaño, Mercurio, Molibdeno |   -0.1  | Magnesio, Potasio, Calcio |   -1.75 |                  5.21  |
|         2 |         1449 | Plomo, Zinc, Cadmio, Plata             |    1.31 | Titanio, Vanadio, Sodio   |   -0.26 |                 45.525 |

### 8.4 Anomalías químicas

![Mapa de anomalías](figures/08_mapa_anomalias.png)

---

## 9. Modelos supervisados

### 9.1 Qué se quiso predecir

- **Regresión**: `PLI_log = log1p(PLI)` de los 8 metales del índice.
- **Clasificación**: si la muestra excede el PEL de al menos un metal.

### 9.2 La regla anti-fuga

Los 8 metales que componen el PLI/Igeo/RI están prohibidos como entradas. El 
modelo usa litogénicos no normados, fisicoquímicos, granulometría, 
hidrocarburos, ubicación y tiempo. La verificación es una barrera dura: si 
alguna entrada compone el índice, el pipeline aborta.

### 9.3 Validación

- **GroupKFold repetido** (5 semillas) por punto de muestreo normalizado.
- **Hold-out temporal**: entrena con años ≤ 2023 y prueba con 2024–2026.
- **Imputación dentro del fold**, nunca antes de dividir.

### 9.4 Regresión del PLI

| modelo           |   r2_log_media |   r2_log_sd |   rmse_log_media |   mae_log_media |   r2_pli_media |   rmse_pli_media |
|:-----------------|---------------:|------------:|-----------------:|----------------:|---------------:|-----------------:|
| XGBoost          |          0.879 |       0.012 |            0.382 |           0.269 |          0.674 |           12.354 |
| RandomForest     |          0.871 |       0.012 |            0.395 |           0.271 |          0.632 |           13.187 |
| Ridge            |          0.692 |       0.021 |            0.61  |           0.468 |          0.38  |           17.029 |
| Media (baseline) |         -0.035 |       0.051 |            1.118 |           0.904 |         -0.088 |           22.608 |

![Comparación de modelos de regresión](figures/12_comparacion_modelos_regresion.png)

![Predicho vs real](figures/13_predicho_vs_real.png)

El hold-out temporal lo ganó **XGBoost** con R²(log) = **0.863**.

### 9.5 Clasificación de excedencia del PEL

| modelo              |   f1_media |   f1_sd |   roc_auc_media |   roc_auc_sd |   pr_auc_media |   balanced_accuracy_media |
|:--------------------|-----------:|--------:|----------------:|-------------:|---------------:|--------------------------:|
| RandomForest        |      0.936 |   0.008 |           0.978 |        0.004 |          0.984 |                     0.922 |
| XGBoost             |      0.935 |   0.007 |           0.975 |        0.004 |          0.982 |                     0.923 |
| Regresión logística |      0.89  |   0.007 |           0.942 |        0.006 |          0.956 |                     0.875 |
| Prior (baseline)    |      0.728 |   0     |           0.5   |        0     |          0.573 |                     0.5   |

![Comparación de modelos de clasificación](figures/12_comparacion_modelos_clasificacion.png)

![Curva ROC](figures/14_curva_roc.png)

El hold-out temporal lo ganó **RandomForest** con ROC-AUC = **0.975**.

---

## 10. Explicación con SHAP

### 10.1 Importancia global

![SHAP summary](figures/16_shap_summary_regresion_pli.png)

![SHAP bar](figures/17_shap_bar_regresion_pli.png)

### 10.2 Control por permutación

![Importancia por permutación](figures/15_importancia_permutacion.png)

### 10.3 Dependencia

![SHAP dependence](figures/18_shap_dependence_regresion_pli.png)

### 10.4 Lectura de las variables principales

Las variables que más pesan son **Manganeso, Antimonio, Hierro, COORD_NORTE, Talio**. No todas son de la misma naturaleza:

- **Manganeso, Antimonio, Hierro y Talio** son litogénicos o trazadores geoquímicos que no componen el índice. El modelo los usa como contexto: acompañan a los metales del PLI sin ser el PLI.
- **COORD_NORTE** es una variable **espacial**, no química. En un país que abarca desde la Amazonía hasta los Andes, la latitud resume geología, altitud, cuenca e historia minera; por eso el modelo la usa como contexto regional. En la gráfica de dependencia se ve como escalones por bandas de northing, no como una relación química continua.

Esto tiene dos lecturas importantes:

1. **SHAP explica el modelo, no el mundo real.** Que COORD_NORTE tenga un SHAP alto significa que el modelo la usa para predecir, no que la ubicación cause el PLI.
2. **El PLI usa un fondo nacional (P25 de todo el Perú).** Parte de la señal espacial refleja que algunas regiones tienen concentraciones naturales por encima de ese fondo. El nivel normativo (ISQG/PEL) no depende del fondo y es la lectura más comparable entre regiones.

Además, la validación agrupa por punto de muestreo, no por distrito o cuenca; puntos cercanos pueden quedar en entrenamiento y prueba a la vez. Por eso la importancia de las coordenadas debe leerse como **contexto predictivo**, y el hold-out temporal es el control principal. El modelo sigue siendo útil como alerta temprana, pero no sustituye la interpretación geoquímica ni el monitoreo de campo.

---

## 11. Zonas críticas

### 11.1 Cómo se agregaron las zonas

Las muestras se agrupan en celdas UTM de 5 × 5 km **con la zona incluida**. 
Cada celda reporta número de muestras y puntos, PLI mediano, porcentaje de 
muestras en Alto/Muy alto, su límite inferior del IC 95 % de Wilson y el metal 
con mayor presión normativa.

### 11.2 Resultados

El país tiene **757** celdas de 5 × 5 km con datos. La tabla muestra las **15 más críticas**; las 15 del top son de nivel *Muy alto*.

|    GRID_5KM | distrito      |   n_muestras |   n_puntos | nivel_riesgo   |   pct_alto |   pct_alto_ic95_inf |   PLI_mediano |   max_metales_sobre_pel | metal_dominante_normativo   |
|------------:|:--------------|-------------:|-----------:|:---------------|-----------:|--------------------:|--------------:|------------------------:|:----------------------------|
| 17_153_1850 | HUALGAYOC     |           87 |         25 | Muy alto       |      100   |                95.8 |        42.449 |                       6 | Arsénico                    |
| 17_151_1851 | HUALGAYOC     |           54 |         29 | Muy alto       |      100   |                93.4 |        23.877 |                       6 | Arsénico                    |
| 17_154_1845 | CAJAMARCA     |           49 |         44 | Muy alto       |      100   |                92.7 |         6.535 |                       6 | Arsénico                    |
| 18_100_1716 | HUANCAVELICA  |           71 |         34 | Muy alto       |       98.6 |                92.5 |        17.632 |                       6 | Mercurio                    |
|  18_72_1758 | SIMON BOLIVAR |           46 |         26 | Muy alto       |      100   |                92.3 |        52.419 |                       6 | Mercurio                    |
|  18_44_1784 | AIJA          |           45 |         33 | Muy alto       |      100   |                92.1 |        27.587 |                       6 | Arsénico                    |
|  18_68_1756 | HUAYLLAY      |           38 |         27 | Muy alto       |      100   |                90.8 |        26.685 |                       7 | Plomo                       |
|  18_43_1783 | AIJA          |           35 |         30 | Muy alto       |      100   |                90.1 |        44.969 |                       6 | Arsénico                    |
|  18_71_1761 | TINYAHUARCO   |           35 |         22 | Muy alto       |      100   |                90.1 |        37.641 |                       6 | Arsénico                    |
|  18_71_1763 | SIMON BOLIVAR |           53 |         30 | Muy alto       |       98.1 |                90   |        44.063 |                       6 | Mercurio                    |
|  18_96_1708 | SANTA ANA     |           45 |         30 | Muy alto       |       97.8 |                88.5 |         8.403 |                       6 | Plomo                       |
|  18_77_1740 | HUAY-HUAY     |           28 |         23 | Muy alto       |      100   |                87.9 |        32.505 |                       7 | Arsénico                    |
|  19_74_1633 | CARUMAS       |           79 |         68 | Muy alto       |       94.9 |                87.6 |         4.6   |                       5 | Arsénico                    |
| 18_104_1713 | CCOCHACCASA   |           27 |         19 | Muy alto       |      100   |                87.5 |        10.205 |                       6 | Arsénico                    |
| 18_128_1666 | CHUMPI        |           26 |         25 | Muy alto       |      100   |                87.1 |         7.58  |                       5 | Arsénico                    |

### 11.3 Puntos críticos

| PUNTO_NORMALIZADO      | distrito           |   n_muestras |   PLI_mediano |   PLI_max | nivel    |   pct_excede_pel | metal_dominante_normativo   |
|:-----------------------|:-------------------|-------------:|--------------:|----------:|:---------|-----------------:|:----------------------------|
| SD-02-ESP-SX           | MARCONA            |            1 |       198.114 |   198.114 | Muy alto |              100 | Zinc                        |
| SD-03-ESP-SX           | MARCONA            |            1 |       195.509 |   195.509 | Muy alto |              100 | Zinc                        |
| SD-01-ESP-SX           | MARCONA            |            1 |       167.349 |   167.349 | Muy alto |              100 | Zinc                        |
| ESP-SU-33              | SAN PEDRO DE CORIS |            1 |       153.378 |   153.378 | Muy alto |              100 | Cobre                       |
| SUE-2                  | AIJA               |            1 |       141.991 |   141.991 | Muy alto |              100 | Arsénico                    |
| ESP3SD                 | CAJAMARCA          |            1 |       125.038 |   125.038 | Muy alto |              100 | Arsénico                    |
| ESP-11 (SED)           | SAN FRANCISCO      |            1 |       116.488 |   116.488 | Muy alto |              100 | Arsénico                    |
| SED-2-1                | AIJA               |            1 |       111.551 |   111.551 | Muy alto |              100 | Arsénico                    |
| ESP-SED-3 (09/01/2024) | VICCO              |            1 |       106.058 |   106.058 | Muy alto |              100 | Zinc                        |
| SUE-4                  | AIJA               |            1 |       105.325 |   105.325 | Muy alto |              100 | Arsénico                    |

### 11.4 Mapa de focos

El mapa nacional está en [`reports/peru/mapa_focos.html`](mapa_focos.html). 
El envoltorio con el botón Moquegua/Perú está en 
[`reports/mapa_focos.html`](../mapa_focos.html).

---

## 12. Tablero, pruebas y reproducibilidad

### 12.1 Tablero

El tablero de Streamlit sigue leyendo los artefactos de Moquegua. Para el 
alcance nacional se puede apuntar a `data/processed/peru/` y 
`reports/peru/tables/` cambiando las constantes de `app/streamlit_app.py`.

### 12.2 Pruebas

```bash
python -m pytest -q
```

### 12.3 Reproducibilidad

```bash
# 1. Activar entorno
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 2. Pipeline nacional
python run_pipeline.py --alcance peru

# 3. Informe nacional
python reports/build_informe_peru.py
```

El archivo `config/peru/run_config.json` guarda versiones, semillas, hash del 
CSV y parámetros del alcance.

---

## 13. Limitaciones

1. **Fondo nacional vs local.** El PLI nacional usa el P25 de todo el país. 
   Moquegua usa su propio P25. Los valores no son directamente comparables.
2. **Cobertura desigual.** Las regiones con más monitoreo (Loreto, Piura, Junín, 
   Amazonas, Cajamarca) pesan más en el entrenamiento y en el fondo.
3. **Datos históricos heterogéneos.** Los límites de detección, laboratorios y 
   campañas cambian entre años y regiones.
4. **Asociación, no causalidad.** Los patrones y SHAP sugieren procesos; no 
   prueban fuentes.
5. **Escala espacial.** Una celda de 5 × 5 km puede mezclar ambientes distintos 
   (río, quebrada, laguna).
6. **El modelo no sustituye monitoreo.** Es una herramienta de priorización.
7. **Autocorrelación espacial.** La validación agrupa por punto de muestreo,    no por distrito o cuenca. Puntos cercanos pueden quedar en entrenamiento y    prueba, por lo que el R² y la importancia de COORD_NORTE pueden estar    inflados. Una validación leave-one-district-out queda como extensión.

---

## 14. Conclusiones

1. El OEFA contiene **6,385** muestras de sedimento útiles en **23** 
   regiones y **205** distritos, entre 2011 y 2026.
2. El **52.2 %** de las muestras excede al menos un PEL, y el 
   **52.2 %** se clasifica como Alto o Muy alto.
3. El riesgo no se reparte de forma homogénea: se concentra en un conjunto 
   acotado de regiones, cuencas y celdas de 5 km.
4. Los modelos predicen el PLI y la excedencia del PEL con validación agrupada 
   y temporal, usando variables que no componen el índice.
5. SHAP confirma que el modelo se apoya en el contexto geoquímico y 
   fisicoquímico, no en los metales objetivo.
6. Moquegua es un subconjunto del universo nacional; su informe y su mapa se 
   conservan separados para no mezclar escalas ni fondos.

---

## 15. Glosario breve

| Término | Significado |
|---|---|
| **ISQG** | Interim Sediment Quality Guidelines (CCME): umbral de efecto posible. |
| **PEL** | Probable Effect Level (CCME): umbral de efecto probable. |
| **CF** | Factor de contaminación: concentración / fondo. |
| **Igeo** | Índice de geoacumulación: log2(CF / 1.5). |
| **PLI** | Pollution Load Index: media geométrica de los CF. |
| **RI** | Riesgo ecológico: suma ponderada de CF por toxicidad. |
| **OOF** | Out-of-fold: predicción de una muestra por un modelo que no la vio. |
| **SHAP** | Atribución de la predicción a cada variable. |
| **UTM** | Proyección cartográfica; el Perú usa las zonas 17S, 18S y 19S. |

---

## 16. Anexo: figuras y archivos

### 16.1 Figuras incluidas

- `figures/01_cobertura_parametros.png`
- `figures/02_censura_parametros.png`
- `figures/03_distribuciones.png`
- `figures/04_correlaciones.png`
- `figures/05_pli_por_distrito.png`
- `figures/06_serie_temporal.png`
- `figures/07_mapa_pli.png`
- `figures/07_mapa_nivel_riesgo.png`
- `figures/08_mapa_anomalias.png`
- `figures/09_pca_clusters.png`
- `figures/10_seleccion_k.png`
- `figures/11_perfil_clusters.png`
- `figures/12_comparacion_modelos_regresion.png`
- `figures/12_comparacion_modelos_clasificacion.png`
- `figures/13_predicho_vs_real.png`
- `figures/14_curva_roc.png`
- `figures/15_importancia_permutacion.png`
- `figures/16_shap_summary_regresion_pli.png`
- `figures/17_shap_bar_regresion_pli.png`
- `figures/18_shap_dependence_regresion_pli.png`
- `figures/19_excedencias.png`
- `figures/20_nivel_riesgo.png`

### 16.2 Tablas y datos

- `tables/metricas_cv_regresion_pli.csv`
- `tables/metricas_cv_clasificacion_riesgo.csv`
- `tables/holdout_regresion_pli.csv`
- `tables/holdout_clasificacion_riesgo.csv`
- `tables/zonas_criticas.csv`
- `tables/ranking_puntos_criticos.csv`
- `tables/shap_importancia_regresion_pli.csv`
- `data/processed/peru/dataset_ancho.csv` (datos limpios, una fila por muestra)
- `data/processed/peru/dataset_riesgo.csv` (**insumo del ML**: índices, riesgo y variables de modelado)
- `data/processed/peru/dataset_final.csv` (dataset de riesgo + clusters + predicciones)

### 16.3 Comparación rápida con Moquegua

| Aspecto | Moquegua | Perú |
|---|---|---|
| Muestras | 394 | 6,385 |
| Fondo geoquímico | P25 local | P25 nacional |
| Filtro | Departamento Moquegua | Toda la matriz sedimento |
| Mapa | `reports/mapa_focos_moquegua.html` | `reports/peru/mapa_focos.html` |
| Informe | `reports/INFORME_PROYECTO.html` | `reports/peru/INFORME_PROYECTO.html` |
