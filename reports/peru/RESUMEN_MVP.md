# MVP – Modelo de ML para contaminación de sedimentos en Perú

Resumen generado automáticamente por `run_pipeline.py`. Todas las cifras provienen de `reports/tables/`.

## 1. Dataset

- **Muestras**: 6385 (una fila por muestra, formato ancho)
- **Puntos de muestreo**: 3381
- **Periodo**: 2011–2026
- **Parámetros con cobertura ≥ 60 %**: 39
- **Parámetros con cobertura ≥ 10 %**: 73
- **Regiones**: 23 · **Distritos**: 205

## 2. Riesgo

- **PLI mediano**: 3.20
- **Muestras con PLI > 1** (sedimento deteriorado): 76.9 %
- **Muestras que exceden el PEL** de al menos un metal: 52.2 %

**Nivel de riesgo normativo** (anclado en guías CCME ISQG/PEL, no en un umbral arbitrario de PLI):

| Nivel | Criterio | Muestras | % |
|---|---|---:|---:|
| Bajo | ningún metal > ISQG | 1045 | 16.4 % |
| Medio | ≥1 metal > ISQG | 1434 | 22.5 % |
| Alto | ≥1 metal > PEL | 1534 | 24.0 % |
| Muy alto | ≥3 metales > PEL | 1802 | 28.2 % |
| Sin dato | sin metales del índice | 570 | 8.9 % |

## 3. Modelos supervisados

### regresion_pli

- Target: `PLI_log` — log1p(PLI) de 8 metales con guía CCME, predicho con variables que no componen el índice
- Mejor modelo: **XGBoost**
- n = 5731, 54 variables, 2815 grupos espaciales

| modelo           |   r2_log_media |   r2_log_sd |   rmse_log_media |   mae_log_media |   r2_pli_media |   rmse_pli_media |
|:-----------------|---------------:|------------:|-----------------:|----------------:|---------------:|-----------------:|
| XGBoost          |          0.879 |       0.012 |            0.382 |           0.269 |          0.674 |           12.354 |
| RandomForest     |          0.871 |       0.012 |            0.395 |           0.271 |          0.632 |           13.187 |
| Ridge            |          0.692 |       0.021 |            0.61  |           0.468 |          0.38  |           17.029 |
| Media (baseline) |         -0.035 |       0.051 |            1.118 |           0.904 |         -0.088 |           22.608 |

### clasificacion_riesgo

- Target: `excede_pel` — La muestra supera el PEL (nivel de efecto probable, CCME) de al menos un metal del índice; mismas entradas sin fuga
- Mejor modelo: **RandomForest**
- n = 5732, 54 variables, 2816 grupos espaciales

| modelo              |   f1_media |   f1_sd |   roc_auc_media |   roc_auc_sd |   pr_auc_media |   balanced_accuracy_media |
|:--------------------|-----------:|--------:|----------------:|-------------:|---------------:|--------------------------:|
| RandomForest        |      0.936 |   0.008 |           0.978 |        0.004 |          0.984 |                     0.922 |
| XGBoost             |      0.935 |   0.007 |           0.975 |        0.004 |          0.982 |                     0.923 |
| Regresión logística |      0.89  |   0.007 |           0.942 |        0.006 |          0.956 |                     0.875 |
| Prior (baseline)    |      0.728 |   0     |           0.5   |        0     |          0.573 |                     0.5   |

## 4. Patrones

- Clusters K-Means: 3 (PC1+PC2 explican 43.0 % de la varianza)
- Componentes GMM: 8
- Muestras anómalas (Isolation Forest, p95): 320

|   cluster |   n_muestras | elementos_dominantes                   |   z_max | elementos_depletados      |   z_min |   mediana_global_mg_kg |
|----------:|-------------:|:---------------------------------------|--------:|:--------------------------|--------:|-----------------------:|
|         0 |         4171 | Vanadio, Titanio, Sodio, Aluminio      |    0.29 | Plata, Plomo, Cadmio      |   -0.42 |                13.0375 |
|         1 |          765 | Antimonio, Estaño, Mercurio, Molibdeno |   -0.1  | Magnesio, Potasio, Calcio |   -1.75 |                 5.21   |
|         2 |         1449 | Plomo, Zinc, Cadmio, Plata             |    1.31 | Titanio, Vanadio, Sodio   |   -0.26 |                45.525  |

## 5. Zonas críticas (celdas de 5 × 5 km)

Zonas agregadas por celda UTM de 5 km, ordenadas por severidad normativa. Responden al objetivo de localizar zonas críticas y no solo puntos aislados.

|   celda_5km | distrito      |   n_muestras |   n_puntos | nivel_riesgo   |   %_alto_muy_alto |   %_alto_IC95_inf |   PLI_mediano |   max_metales_PEL | metal_dominante   |
|------------:|:--------------|-------------:|-----------:|:---------------|------------------:|------------------:|--------------:|------------------:|:------------------|
| 17_153_1850 | HUALGAYOC     |           87 |         25 | Muy alto       |             100   |              95.8 |      42.4494  |                 6 | Arsénico          |
| 17_151_1851 | HUALGAYOC     |           54 |         29 | Muy alto       |             100   |              93.4 |      23.877   |                 6 | Arsénico          |
| 17_154_1845 | CAJAMARCA     |           49 |         44 | Muy alto       |             100   |              92.7 |       6.5353  |                 6 | Arsénico          |
| 18_100_1716 | HUANCAVELICA  |           71 |         34 | Muy alto       |              98.6 |              92.5 |      17.6317  |                 6 | Mercurio          |
|  18_72_1758 | SIMON BOLIVAR |           46 |         26 | Muy alto       |             100   |              92.3 |      52.419   |                 6 | Mercurio          |
|  18_44_1784 | AIJA          |           45 |         33 | Muy alto       |             100   |              92.1 |      27.5872  |                 6 | Arsénico          |
|  18_68_1756 | HUAYLLAY      |           38 |         27 | Muy alto       |             100   |              90.8 |      26.6848  |                 7 | Plomo             |
|  18_43_1783 | AIJA          |           35 |         30 | Muy alto       |             100   |              90.1 |      44.9686  |                 6 | Arsénico          |
|  18_71_1761 | TINYAHUARCO   |           35 |         22 | Muy alto       |             100   |              90.1 |      37.6413  |                 6 | Arsénico          |
|  18_71_1763 | SIMON BOLIVAR |           53 |         30 | Muy alto       |              98.1 |              90   |      44.0631  |                 6 | Mercurio          |
|  18_96_1708 | SANTA ANA     |           45 |         30 | Muy alto       |              97.8 |              88.5 |       8.40304 |                 6 | Plomo             |
|  18_77_1740 | HUAY-HUAY     |           28 |         23 | Muy alto       |             100   |              87.9 |      32.505   |                 7 | Arsénico          |
|  19_74_1633 | CARUMAS       |           79 |         68 | Muy alto       |              94.9 |              87.6 |       4.59978 |                 5 | Arsénico          |
| 18_104_1713 | CCOCHACCASA   |           27 |         19 | Muy alto       |             100   |              87.5 |      10.2051  |                 6 | Arsénico          |
| 18_128_1666 | CHUMPI        |           26 |         25 | Muy alto       |             100   |              87.1 |       7.57966 |                 5 | Arsénico          |

## 6. Checklist de aceptación

| criterio                                                           | cumplido   | evidencia                                      |
|:-------------------------------------------------------------------|:-----------|:-----------------------------------------------|
| El CSV crudo se transforma en un dataset ancho con un solo comando | ✔          | python run_pipeline.py                         |
| Existe un log con el número de filas eliminadas por cada regla     | ✔          | reports/tables/log_limpieza.csv                |
| El porcentaje de datos censurados por parámetro está documentado   | ✔          | reports/tables/censura_por_parametro.csv       |
| No hay fuga de datos: el target no depende de las entradas         | ✔          | tests/test_no_leakage.py + verificar_no_fuga() |
| Validación agrupada por punto o cuenca                             | ✔          | GroupKFold por PUNTO_NORMALIZADO               |
| Al menos 3 modelos comparados con R², RMSE y MAE                   | ✔          | reports/tables/metricas_cv_regresion_pli.csv   |
| SHAP generado y los 5 factores principales interpretados           | ✔          | reports/figures/16_shap_summary_*.png          |
| Mapa con zonas y focos críticos                                    | ✔          | reports/mapa_focos.html                        |
| Tablero ejecutable localmente                                      | ✔          | streamlit run app/streamlit_app.py             |
| README con instrucciones para reproducir todo                      | ✔          | README.md                                      |

## 7. Notas metodológicas

- **Tamaño muestral**: el alcance Perú reúne todas las muestras de sedimento del OEFA (6385 útiles, 73 parámetros con cobertura suficiente). Moquegua es un subconjunto de este mismo universo y se reporta por separado.
- **Anti-fuga**: los 8 metales que componen el PLI/Igeo/RI (As, Cd, Cr, Cu, Hg, Ni, Pb, Zn) están prohibidos como entradas; el modelo usa litogénicos no normados, fisicoquímicos, granulometría, hidrocarburos, ubicación y tiempo.
- **Validación**: GroupKFold repetido (5 semillas) por punto normalizado, más hold-out temporal (entrena ≤2023, prueba 2024-2026) e IC bootstrap 95 %.
- **Fondo geoquímico**: P25 nacional (todas las muestras del Perú) como escenario principal, con sensibilidad a P10/P25/P50 y a la corteza de Turekian & Wedepohl. El fondo es distinto del usado en Moquegua, por lo que los PLI de ambos alcances no deben compararse valor a valor, sino por su distribución y su nivel normativo.
- **Guías**: CCME ISQG/PEL para 8 metales; Ni se complementa con NOAA ERL/ERM porque CCME no publica valor para ese metal.
