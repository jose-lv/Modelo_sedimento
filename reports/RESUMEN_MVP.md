# Resumen del MVP – Plataforma de priorización de monitoreo de sedimentos en Moquegua

Resumen de resultados del MVP. Las cifras provienen de `reports/tables/` y de la ejecución del pipeline registrada en `config/run_config.json`. La explicación completa está en `reports/INFORME_PROYECTO.md`.

## 1. Dataset

- **Muestras**: 394 (una fila por muestra, formato ancho)
- **Puntos de muestreo normalizados**: 193
- **Expedientes de supervisión**: 53
- **Periodo**: 2013–2026
- **Parámetros con cobertura ≥ 60 %**: 39
- **Parámetros con cobertura ≥ 10 %**: 47
- **Distritos**: Carumas (288), Torata (78), Ichuña (12), Pacocha (7), El Algarrobal (4), Chojata (3), Ilo (2)

## 2. Riesgo

- **PLI mediano**: 2.44
- **Muestras con PLI > 1** (sedimento deteriorado): 79.7 %
- **Muestras que exceden el PEL** de al menos un metal: 66.5 % (262/394)

**Nivel de riesgo normativo** (anclado en guías CCME ISQG/PEL, no en un umbral arbitrario de PLI):

| Nivel | Criterio | Muestras | % |
|---|---|---:|---:|
| Bajo | ningún metal > ISQG | 19 | 4.8 % |
| Medio | ≥1 metal > ISQG | 89 | 22.6 % |
| Alto | ≥1 metal > PEL | 199 | 50.5 % |
| Muy alto | ≥3 metales > PEL | 63 | 16.0 % |
| Sin dato | sin metales del índice | 24 | 6.1 % |

**Sensibilidad sin arsénico**: el PLI mediano baja de 2.445 a 2.134, la excedencia de PEL baja de 66.5 % a 41.4 %, las muestras *Muy alto* pasan de 63 a 20 (**43 salen de esa categoría**) y 178 cambian de nivel (Spearman = 0.970).

## 3. Modelos supervisados

### Regresión de `PLI_log`

- Target: `PLI_log` — log1p(PLI) de 8 metales con guía CCME, predicho con variables que no componen el índice
- Mejor modelo: **XGBoost**
- n = 357, 45 variables, 170 grupos espaciales, 25 evaluaciones (5 folds × 5 semillas)

| modelo | r2_log_media | r2_log_sd | rmse_log_media | mae_log_media | r2_pli_media | rmse_pli_media |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost | 0.823 | 0.043 | 0.262 | 0.197 | 0.774 | 1.702 |
| RandomForest | 0.781 | 0.046 | 0.292 | 0.222 | 0.689 | 2.020 |
| Ridge | 0.675 | 0.087 | 0.354 | 0.279 | 0.606 | 2.259 |
| Media (baseline) | -0.031 | 0.050 | 0.640 | 0.535 | -0.085 | 3.821 |

- **Diagnóstico fuera de fold**: R²(log) = 0.843
- **Hold-out temporal (2024–2026)**: XGBoost R²(log) = 0.513, RMSE(log) = 0.354, MAE(log) = 0.257; Ridge R²(log) = 0.570; media bootstrap = 0.503 [0.232, 0.724]; n train/test = 308/49

### Clasificación de `excede_pel` (priorización pre-laboratorio)

- Target: `excede_pel` — probabilidad de exceder el PEL de al menos un metal, estimada con variables previas al análisis de laboratorio e historial de la unidad espacial
- Mejor modelo: **RandomForest**
- n = 394, 20 variables (19 base + `hist_unidad` calculado por pliegue), 193 grupos espaciales, 25 evaluaciones

| modelo | f1_media | f1_sd | roc_auc_media | roc_auc_sd | pr_auc_media | balanced_accuracy_media |
|---|---:|---:|---:|---:|---:|---:|
| RandomForest | 0.922 | 0.030 | 0.939 | 0.023 | 0.965 | 0.898 |
| XGBoost | 0.916 | 0.024 | 0.937 | 0.019 | 0.967 | 0.882 |
| Regresión logística | 0.904 | 0.032 | 0.918 | 0.036 | 0.950 | 0.893 |
| Prior (baseline) | 0.800 | 0.018 | 0.500 | 0.000 | 0.666 | 0.500 |

- **Fuera de fold**: ROC-AUC = 0.938
- **Hold-out temporal (2024–2026)**: regresión logística ROC-AUC = 0.824; RandomForest ROC-AUC = 0.798 [0.679, 0.909]; n train/test = 331/63

## 4. Patrones

- Clusters K-Means: 6 (PC1 + PC2 explican 34.9 % de la varianza)
- Componentes GMM: 8
- Muestras anómalas (Isolation Forest, p95): 20
- **Pendiente**: cuantificar estabilidad de clusters con bootstrap/subsampling y ARI/AMI.

| cluster | n_muestras | elementos_dominantes | z_max | elementos_depletados | z_min | mediana_global_mg_kg |
|---:|---:|---|---:|---|---:|---:|
| 0 | 22 | Antimonio, Plomo, Arsénico, Molibdeno | 0.62 | Aluminio, Hierro, Potasio | -3.58 | 6.768 |
| 1 | 178 | Manganeso, Titanio, Magnesio, Calcio | 0.55 | Talio, Antimonio, Arsénico | -0.76 | 10.688 |
| 2 | 111 | Plomo, Arsénico, Hierro, Bario | 1.02 | Manganeso, Titanio, Cobalto | -0.93 | 40.725 |
| 3 | 24 | Zinc, Cobre, Cadmio, Níquel | 2.46 | Mercurio, Bario, Arsénico | -0.24 | 42.450 |
| 4 | 36 | Estaño, Talio, Titanio, Antimonio | 1.47 | Arsénico, Bario, Plomo | -0.98 | 9.450 |
| 5 | 23 | Boro, Mercurio, Sodio, Cobre | 2.76 | Titanio, Plomo, Antimonio | -0.72 | 58.250 |

## 5. Zonas críticas (celdas de 5 × 5 km)

Zonas agregadas por celda UTM de 5 km, ordenadas por severidad normativa, límite inferior del IC 95 % de Wilson, número de puntos y PLI mediano. Las 15 celdas del ranking son *Muy alto* y cubren 230 muestras (58 %): 12 en Carumas y 3 en Torata.

| celda_5km | distrito | n_muestras | n_puntos | nivel_riesgo | %_alto_muy_alto | %_alto_IC95_inf | PLI_mediano | max_metales_PEL | metal_dominante |
|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| 74_1633 | CARUMAS | 79 | 68 | Muy alto | 94.9 | 87.6 | 3.859 | 5 | Arsénico |
| 73_1633 | CARUMAS | 37 | 33 | Muy alto | 97.3 | 86.2 | 3.786 | 4 | Arsénico |
| 70_1634 | CARUMAS | 24 | 14 | Muy alto | 100.0 | 86.2 | 4.114 | 3 | Arsénico |
| 72_1632 | CARUMAS | 19 | 10 | Muy alto | 100.0 | 83.2 | 3.690 | 3 | Arsénico |
| 70_1633 | CARUMAS | 9 | 6 | Muy alto | 100.0 | 70.1 | 4.254 | 3 | Arsénico |
| 71_1634 | CARUMAS | 8 | 4 | Muy alto | 100.0 | 67.6 | 1.194 | 3 | Arsénico |
| 61_1636 | CARUMAS | 6 | 6 | Muy alto | 100.0 | 61.0 | 4.701 | 3 | Arsénico |
| 64_1633 | CARUMAS | 6 | 4 | Muy alto | 100.0 | 61.0 | 5.208 | 3 | Arsénico |
| 63_1634 | CARUMAS | 3 | 3 | Muy alto | 100.0 | 43.8 | 3.636 | 3 | Arsénico |
| 69_1633 | CARUMAS | 2 | 2 | Muy alto | 100.0 | 34.2 | 2.494 | 3 | Arsénico |
| 61_1633 | CARUMAS | 2 | 1 | Muy alto | 100.0 | 34.2 | 11.748 | 5 | Arsénico |
| 63_1622 | TORATA | 6 | 6 | Muy alto | 66.7 | 30.0 | 1.700 | 5 | Plomo |
| 62_1622 | TORATA | 11 | 9 | Muy alto | 54.5 | 28.0 | 3.242 | 4 | Cobre |
| 64_1621 | TORATA | 17 | 14 | Muy alto | 41.2 | 21.6 | 1.544 | 4 | Cobre |
| 62_1636 | CARUMAS | 1 | 1 | Muy alto | 100.0 | 20.7 | 14.294 | 4 | Arsénico |

## 6. Checklist de aceptación del MVP

| criterio | cumplido | evidencia |
|---|---|---|
| El CSV crudo se transforma en un dataset ancho con un solo comando | ✔ | python run_pipeline.py |
| Existe un log con el número de filas eliminadas por cada regla | ✔ | reports/tables/log_limpieza.csv |
| El porcentaje de datos censurados por parámetro está documentado | ✔ | reports/tables/censura_por_parametro.csv |
| No hay fuga de datos: el target no depende de las entradas | ✔ | tests/test_no_leakage.py + verificar_no_fuga() |
| Validación agrupada por punto | ✔ | GroupKFold por PUNTO_NORMALIZADO |
| Al menos 3 modelos comparados con R², RMSE y MAE | ✔ | reports/tables/metricas_cv_regresion_pli.csv |
| SHAP generado y los 5 factores principales interpretados | ✔ | reports/figures/16_shap_summary_*.png |
| Mapa con zonas y focos críticos | ✔ | reports/mapa_focos.html |
| Tablero ejecutable localmente | ✔ | streamlit run app/streamlit_app.py |
| README con instrucciones para reproducir todo | ✔ | README.md |

## 7. Notas metodológicas y estado frente al plan

- **Tamaño muestral**: el plan vigente y el dataset coinciden en **394 muestras** de sedimento de Moquegua (2013–2026), 193 puntos y 53 expedientes. Los parámetros homologados con cobertura suficiente son 47 (≥ 10 %) y 39 (≥ 60 %).
- **Anti-fuga**: los 8 metales que componen el PLI/Igeo/RI (As, Cd, Cr, Cu, Hg, Ni, Pb, Zn) están prohibidos como entradas. La regresión del PLI usa litogénicos no normados, fisicoquímicos, granulometría, hidrocarburos, ratios y ubicación/tiempo. La clasificación de priorización usa **solo 20 variables pre-laboratorio**: 19 base (coordenadas, año, mes, distrito, provincia, tipo de punto, origen del registro y dummies territoriales) más `hist_unidad`, calculado dentro de cada pliegue.
- **Validación**: GroupKFold repetido (5 semillas) por punto normalizado, más hold-out temporal (entrena ≤ 2023, prueba 2024–2026) e IC bootstrap al 95 %. **Pendiente**: validación por `EXPEDIENTE` y por unidad espacial definida empíricamente, contraste con validación aleatoria y baseline de frecuencia histórica por pliegue.
- **Fondo geoquímico**: el MVP usa el **P25 local** como escenario principal, con sensibilidad a P10/P25/P50, a la corteza de Turekian & Wedepohl y a la mediana regional de **541 sedimentos de quebrada del INGEMMET** (GEOCATMIN, capa Sedimentos de Quebrada, `REGION='Moquegua'`; valores `<LD` sustituidos por LD/2; 278 muestras del año 2000 y 263 de 2013). El escenario `INGEMMET_mediana` (As 13, Cd 1, Cr 22, Cu 36.5, Hg 0.04, Ni 11, Pb 13.3, Zn 66 mg/kg) da PLI mediano 0.876 y 43.4 % con PLI > 1, frente a 2.445 y 79.7 % del P25 local (Spearman 0.9997). Es una referencia externa de prospección, no monitoreo OEFA, y no entra como variable de los modelos. **Pendiente del plan**: promover el fondo publicado a escenario principal justificando comparabilidad metodológica, contrastar los umbrales del INGEMMET Boletín Serie B N.° 43 (Cuadro 6.1) y asignar dominio litológico con GEOCATMIN.
- **Guías**: CCME ISQG/PEL para 8 metales; Ni se complementa con NOAA ERL/ERM porque CCME no publica valor para ese metal.
- **Pendientes adicionales del plan**: variables de contexto cuenca y distancia a componentes mineros; SHAP/permutación del clasificador; calibración (Brier/curva de confiabilidad); etiqueta `excede_pel` faltante en las 24 muestras sin metales; método formal para datos censurados (Helsel, 2012); estabilidad de clusters; documentos de requisitos/arquitectura/diccionario; evaluación ISO/IEC 25010 con cobertura ≥ 70 %; despliegue del visor; validez externa; tesis y artículo.
