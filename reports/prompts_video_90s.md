# Guion de generación — videodocumental 90 s
### Tesis: plataforma de priorización de monitoreo de sedimentos · Moquegua · OEFA

Documento de producción para generar el video por tomas. Cada ficha trae el
prompt de generación, los parámetros técnicos, el rótulo exacto en pantalla, la
locución y la transición.

- **Duración total:** 90 s
- **Formato:** 16:9 · 1920×1080 · 24 fps
- **Idioma de locución:** español neutro
- **Salida:** H.264 + AAC

---

## 0. Reglas globales (aplican a todas las tomas)

### 0.1 Estilo visual

| Atributo | Definición |
|---|---|
| Género | Documental científico corporativo, fotografía real, no ilustración |
| Cámara | Movimiento lento: push-in, descenso vertical, paneo suave. Nunca cámara rápida |
| Óptica | 35 mm para contexto, 85 mm macro para detalle |
| Luz | Difusa, natural, fría. Sin destellos artificiales |
| Profundidad de campo | Baja en detalle, media en contexto |
| Grano | Sutil, cinematográfico |
| Saturación | Baja (0.55–0.70) |

### 0.2 Paleta

```
#0e2233  azul marino      fondo base
#0b6e99  azul petróleo    acentos y líneas
#eaf4f9  blanco frío      tarjetas y texto secundario
#ffffff  blanco           texto principal
#9fb0bd  gris azulado     texto terciario
#d99b2b  ámbar            SOLO alertas y partículas contaminantes
```

### 0.3 Prohibiciones (incluir al final de cada prompt)

```
No text, no letters, no numbers, no logos, no watermarks, no subtitles,
no charts, no user interface, no people, no faces, no hands,
no cartoon, no illustration, no 3D render, no video game aesthetic,
no fast camera movement, no zoom snap, no lens flare, no saturated colors.
```

### 0.4 Regla de oro del texto

**Ningún dato, cifra o rótulo se genera con el modelo de video.** Los modelos
deforman números y letras. Todo texto se superpone en edición sobre un fondo
limpio. Por eso las tomas 2, 3, 4, 6, 7, 8 y 9 piden *plate* sin texto y
espacio negativo reservado.

### 0.5 Advertencia de contenido

Ninguna toma atribuye la contaminación a la minería, a una empresa ni a una
actividad económica. No se usan expresiones como «zona minera» ni «pasivo
ambiental». El video describe datos y métodos, no responsabilidades.

### 0.6 Estrategia de dos pasos: imagen base → video

Generar primero una **imagen fija** y luego animarla es más barato y más
controlable que generar el video a ciegas:

1. Se revisa el encuadre, la paleta y la composición en segundos.
2. Si la imagen no sirve, se descarta sin haber gastado créditos de video.
3. La animación parte de una referencia real, así que el estilo no se dispersa.

**Flujo por toma generada:**

```
prompt de imagen  →  imagen base aprobada  →  prompt de video con --ref
```

Modelo de imagen sin VIP en esta cuenta: **Seedream 5.0 Flash** a 1.5K o 2K.

---

## 1. Resumen de tomas

| # | Entrada | Salida | Dur. | Tipo | Fondo generado | Texto superpuesto |
|---|---|---|---|---|---|---|
| T1 | 00:00 | 00:08 | 8 s | Video IA | Sí | Sí |
| T2 | 00:08 | 00:16 | 8 s | Video IA + overlay | Sí | Sí |
| T3 | 00:16 | 00:25 | 9 s | Gráfico | No | Sí |
| T4 | 00:25 | 00:35 | 10 s | Gráfico | No | Sí |
| T5 | 00:35 | 00:45 | 10 s | Gráfico | No | Sí |
| T6 | 00:45 | 00:59 | 14 s | Gráfico | No | Sí |
| T7 | 00:59 | 01:09 | 10 s | Captura real | No | Sí |
| T8 | 01:09 | 01:17 | 8 s | Gráfico | No | Sí |
| T9 | 01:17 | 01:25 | 8 s | Captura real | No | Sí |
| T10 | 01:25 | 01:30 | 5 s | Gráfico | No | Sí |

Solo T1 y T2 requieren generación de video. El resto son gráficos y capturas
del sistema real, que es lo que da credibilidad técnica ante un jurado.
Las imágenes base de T1 y T2 están en el **Anexo F** (F1 y F3); las figuras
reales que se reutilizan están en el **Anexo G**.

---

## TOMA 1 · 00:00 – 00:08 · 8 s
### Agua frente a sedimento

**Función narrativa.** Instalar la idea física central: el agua transporta y
diluye; el sedimento acumula y conserva. Sin esta idea, el resto del video no
se entiende.

**Prompt de generación (copiar tal cual):**

```
Photorealistic underwater documentary cinematography, extreme close-up.
A vertical cross-section of a slow river: in the upper half, clear water with
soft caustic light patterns on the surface and a faint suspended plume that
drifts and disperses with the current. In the lower half, a dark compacted
sediment bed with visible horizontal strata of mud, silt and fine sand.
Very fine amber-tinted mineral particles detach from the water column, sink
slowly and settle onto the sediment surface, becoming buried in thin layers.
Camera: slow vertical descent from the water surface toward the sediment bed,
ending as a static macro shot. Lens 85 mm, shallow depth of field,
natural diffused light from above.
Palette: deep navy, desaturated teal, wet grey-brown mud, soft amber particles.
Mood: calm, scientific, premium documentary.
No text, no letters, no numbers, no logos, no watermarks, no subtitles,
no charts, no user interface, no people, no faces, no hands,
no cartoon, no illustration, no 3D render, no video game aesthetic,
no fast camera movement, no zoom snap, no lens flare, no saturated colors.
```

**Parámetros:**

| Campo | Valor |
|---|---|
| Modelo | Dreamina Seedance 2.5 (30 s máx.) · sin VIP: Seedance 1.0 Fast a 720p |
| Modo | `t2v` |
| Duración solicitada | 8 s |
| Ratio / resolución | 16:9 · 1080p |
| Count | 1 |

**Imagen base (F1 del Anexo F).** Se genera primero; si convence, se anima.

```powershell
dreamina-canvas node create image `
  --project-id '<CANVAS_ID>' --mode t2i --model 'seedream_5.0_flash' `
  --ratio '16:9' --resolution '2K' --count 1 `
  --prompt '<PROMPT_F1>' --title 'T1 base agua y sedimento' `
  --run --non-interactive --format json
```

**Video a partir de la imagen (recomendado).** Se anima el still aprobado:

```powershell
dreamina-canvas node create video `
  --project-id '<CANVAS_ID>' --mode first_last_frame --model 'seedance_2.5' `
  --ratio '16:9' --resolution '1080p' --duration 8 --count 1 `
  --ref 'node:<NODE_ID_DE_LA_IMAGEN>' `
  --prompt 'Slow vertical descent from the water surface down to the sediment bed. Fine amber particles sink and settle into the mud. No text, no people, no logos.' `
  --title 'T1 agua y sedimento' --run --non-interactive --format json
```

**Alternativa directa sin imagen base (t2v):**

```powershell
dreamina-canvas node create video `
  --project-id '<CANVAS_ID>' --mode t2v --model 'seedance_2.5' `
  --ratio '16:9' --resolution '1080p' --duration 8 --count 1 `
  --prompt '<PROMPT_DE_ARRIBA>' --title 'T1 agua y sedimento' `
  --run --non-interactive --format json
```

**Rótulos (superponer, no generar):**

```
Agua: se transporta y diluye
Sedimento: acumula y conserva
```
Alineados a la izquierda, x = 100 px, primera línea y = 96 px, cuerpo 52 px
blanco con sombra suave. Scrim degradado navy al 60 % en la esquina superior
izquierda para garantizar contraste.

**Locución (0:00 – 0:08, ~22 palabras):**

> «En el agua los contaminantes se diluyen; en el sedimento del fondo se
> acumulan y quedan como memoria de largo plazo.»

**Transición.** Corte directo al fundido del mapa. Sin barrido.

---

## TOMA 2 · 00:08 – 00:16 · 8 s
### El dato existe: OEFA publica sedimento

**Función narrativa.** Pasar del fenómeno físico al dato disponible. Aquí entra
la fuente y la escala del corpus.

**Prompt de generación:**

```
Photorealistic aerial documentary plate, top-down view of a dry Andean
mountain valley at 3500 meters altitude. Arid ochre and grey terrain with
deep eroded ravines, a thin winding river with shallow water, scattered
low vegetation, distant ridgelines in atmospheric haze.
Very slow forward drone push, subtle parallax, no camera rotation.
Diffused high-altitude daylight, cool cast, desaturated colors, fine grain.
The lower-left third of the frame is intentionally empty and uniform
(dark ground or shadow) to leave negative space for typography.
Palette: deep navy shadows, desaturated teal water, muted ochre and grey rock.
Mood: sober, cartographic, premium documentary.
No text, no letters, no numbers, no logos, no watermarks, no subtitles,
no charts, no user interface, no people, no faces, no hands, no roads with
vehicles, no towns, no cartoon, no illustration, no 3D render,
no video game aesthetic, no fast camera movement, no lens flare.
```

**Parámetros:** igual que T1, `--duration 8`.

**Imagen base (F3 del Anexo F).**

```powershell
dreamina-canvas node create image `
  --project-id '<CANVAS_ID>' --mode t2i --model 'seedream_5.0_flash' `
  --ratio '16:9' --resolution '2K' --count 1 `
  --prompt '<PROMPT_F3>' --title 'T2 base valle' `
  --run --non-interactive --format json
```

**Rótulos:**

```
257 092 registros nacionales

394 muestras · 193 puntos · 53 expedientes
```
Cifra principal 64 px bold; segunda línea 34 px; separador ámbar de 6 px entre
ambas. Alineado a la izquierda sobre el tercio vacío.

**Nota de honestidad.** «257 092» es el total de registros del conjunto abierto
nacional; «394 / 193 / 53» es lo que corresponde a Moquegua tras el filtrado.
No mezclar ambas escalas en una sola frase hablada sin aclararlo.

**Locución (0:08 – 0:16, ~18 palabras):**

> «El OEFA publica 257 mil registros; en Moquegua quedan 394 muestras,
> 193 puntos y 53 expedientes.»

**Transición.** La cifra se desvanece; corte a gráfico.

---

## TOMA 3 · 00:16 – 00:25 · 9 s
### Uso actual: comparación puntual

**Función narrativa.** Mostrar el estado del arte sin descalificarlo: los datos
se usan, pero de a un valor contra una guía.

**Realización.** Gráfico, sin generación. Fondo navy `#0e2233`.

**Composición:**

- Tabla de 5 columnas × 7 filas, líneas `#35566b` de 2 px, celdas vacías.
- Una lupa circular de 260 px de diámetro, contorno `#0b6e99` 10 px, que recorre
  lentamente de izquierda a derecha.
- Al pasar, una celda se resalta en ámbar y aparece una línea de umbral
  horizontal punteada.

**Rótulos:**

```
Los datos se usan sobre todo en comparaciones puntuales
```
y, al final de la toma, en gris:
```
Un valor · una guía · una decisión aislada
```

**Locución (0:16 – 0:25, ~19 palabras):**

> «Pero ese potencial se usa sobre todo para comparar cada resultado con una
> guía, sin convertirlo en decisiones.»

**Transición.** La tabla se desordena: fundido a T4.

---

## TOMA 4 · 00:25 – 00:35 · 10 s
### La brecha

**Función narrativa.** Nombrar el problema con precisión: no es solo
estadístico, es de ingeniería de software.

**Realización.** Gráfico animado.

**Composición:**

1. Rejilla de 6×8 celdas que entran en desorden.
2. Tres celdas muestran, en ámbar, los defectos concretos:
   - `12,5` interpretado como `12500` (separador decimal)
   - `mg/kg` junto a `ppm` (unidades mezcladas)
   - `ND` y `<LDM` (valores censurados)
3. Las celdas se desvanecen y queda un vacío central.
4. En el vacío entra una tarjeta navy con borde `#0b6e99`.

**Rótulos:**

```
Brecha: no hay una plataforma reproducible
que depure, integre y priorice
```
Texto centrado vertical y horizontalmente dentro de la tarjeta, 34 px.

**Locución (0:25 – 0:35, ~21 palabras):**

> «El problema no es solo estadístico: es de ingeniería de software. Falta un
> flujo reproducible que depure, integre y priorice.»

**Transición.** La tarjeta se expande y se convierte en la plataforma de T5.

---

## TOMA 5 · 00:35 – 00:45 · 10 s
### La respuesta: artefacto de software

**Función narrativa.** Presentar la solución como lo que es: un artefacto de
ingeniería construido y evaluado con Ciencia del Diseño.

**Realización.** Gráfico de seis fases.

**Composición.** Seis tarjetas de 268 × 240 px, separadas 22 px, centradas:

```
1  Identificación del problema
2  Objetivos de la solución
3  Diseño y desarrollo      ← resaltada en ámbar, con etiqueta «CRISP-DM»
4  Demostración
5  Evaluación
6  Comunicación
```

Las tarjetas entran escalonadas de izquierda a derecha, 80 ms entre cada una.

**Rótulo superior:**

```
Plataforma web · Ciencia del diseño
```

**Locución (0:35 – 0:45, ~17 palabras):**

> «Esta tesis construye y evalúa una plataforma web, con CRISP-DM dentro de la
> fase de construcción.»

**Transición.** Las tarjetas se pliegan en una línea horizontal que se convierte
en el flujo de T6.

---

## TOMA 6 · 00:45 – 00:59 · 14 s
### El flujo completo

**Función narrativa.** Mostrar la trazabilidad de punta a punta. Es la toma que
un jurado de ingeniería de software va a mirar con más atención.

**Realización.** Gráfico de proceso, seis nodos unidos por flechas ámbar.

**Composición:**

```
CSV crudo → Calidad → Riesgo ISQG/PEL → Patrones → Priorización → Visor
```

Cada nodo entra en secuencia con 700 ms de separación y un destello breve al
activarse. Debajo de cada nodo, en gris de 20 px, una línea de apoyo:

```
CSV crudo           257 092 → 394
Calidad             decimales · unidades · censura
Riesgo ISQG/PEL     CCME · 4 niveles
Patrones            K-Means · GMM · Isolation Forest
Priorización        20 variables previas al laboratorio
Visor               mapa · observado ≠ estimado
```

**Locución (0:45 – 00:59, ~22 palabras):**

> «Del CSV crudo al control de calidad, al riesgo normativo ISQG/PEL, a los
> patrones químicos y a un modelo de priorización.»

**Transición.** El último nodo se abre a pantalla completa: T7.

---

## TOMA 7 · 00:59 – 01:09 · 10 s
### El visor: observado y estimado, separados

**Función narrativa.** Mostrar el producto real. Nada de maquetas: captura del
sistema construido.

**Realización.** Captura de `reports/mapa_focos_moquegua.html` con paneo lento
y dos llamadas de atención.

**Composición:**

1. Paneo horizontal lento sobre el mapa real.
2. Se enciende la capa «riesgo observado»: puntos coloreados por nivel.
3. Se apaga y se enciende la capa «probabilidad estimada»: puntos en escala de
   azul.
4. Leyenda con dos bloques visualmente separados.

**Rótulos:**

```
Riesgo observado          Probabilidad estimada
20 entradas, ninguna de laboratorio

Observado ≠ estimado
```

**Locución (0:59 – 01:09, ~20 palabras):**

> «El visor muestra el riesgo observado y, por separado, la probabilidad
> estimada, calculada sin ninguna concentración de laboratorio.»

**Transición.** Los puntos se agrupan por color: T8.

---

## TOMA 8 · 01:09 – 01:17 · 8 s
### Seis firmas químicas

**Función narrativa.** Mostrar que el aprendizaje no supervisado encontró
estructura real, no ruido.

**Realización.** Gráfico de seis tarjetas 520 × 170 px, rejilla 3×2.

**Rótulos:**

```
6 patrones químicos

Sb–Pb–As–Mo     Mn–Ti–Mg–Ca     Pb–As–Fe–Ba
Zn–Cu–Cd–Ni     Sn–Tl–Ti–Sb     B–Hg–Na–Cu
```

**Locución (01:09 – 01:17, ~10 palabras):**

> «El aprendizaje no supervisado encuentra seis firmas químicas recurrentes.»

Los nombres de los elementos quedan en pantalla; no se leen en voz alta para no
exceder el tiempo.

**Transición.** Las tarjetas se desvanecen; vuelve el mapa: T9.

---

## TOMA 9 · 01:17 – 01:25 · 8 s
### La estimación previa al laboratorio

**Función narrativa.** Cerrar la brecha técnica: el modelo anticipa sin usar el
dato que aún no existe.

**Realización.** Captura del visor con la capa de probabilidad activa.

**Rótulos:**

```
Probabilidad de exceder ≥ 1 PEL

Estimada con 20 variables previas al laboratorio
Ubicación · época · tipo de punto · historial de la unidad
```

Debajo, en gris pequeño y sin énfasis:

```
Estimación de apoyo a la priorización. No sustituye el muestreo ni el análisis de laboratorio.
```

Esa línea es obligatoria: protege la tesis frente a la pregunta «¿esto decide
solo?».

**Locución (01:17 – 01:25, ~22 palabras):**

> «El modelo estima, antes del laboratorio, la probabilidad de superar el PEL de
> al menos un metal, con 20 variables previas.»

**Transición.** Fundido a navy: T10.

---

## TOMA 10 · 01:25 – 01:30 · 5 s
### Cierre

**Función narrativa.** Una sola frase que resume el aporte.

**Realización.** Gráfico tipográfico.

**Composición.** Regla ámbar de 6 px de 110 a 1810 px, y=352. Texto debajo,
alineado a x=110.

**Rótulos:**

```
De datos abiertos a prioridades de monitoreo verificables

Moquegua · OEFA
```

**Locución (01:25 – 01:30, ~11 palabras):**

> «La plataforma convierte datos abiertos en prioridades verificables de
> monitoreo.»

**Transición.** Fin. Sin logo, sin créditos animados.

---

## Anexo A · Locución completa

| Toma | Entrada | Texto | Palabras |
|---|---|---|---|
| T1 | 00:00 | En el agua los contaminantes se diluyen; en el sedimento del fondo se acumulan y quedan como memoria de largo plazo. | 22 |
| T2 | 00:08 | El OEFA publica 257 mil registros; en Moquegua quedan 394 muestras, 193 puntos y 53 expedientes. | 18 |
| T3 | 00:16 | Pero ese potencial se usa sobre todo para comparar cada resultado con una guía, sin convertirlo en decisiones. | 19 |
| T4 | 00:25 | El problema no es solo estadístico: es de ingeniería de software. Falta un flujo reproducible que depure, integre y priorice. | 21 |
| T5 | 00:35 | Esta tesis construye y evalúa una plataforma web, con CRISP-DM dentro de la fase de construcción. | 17 |
| T6 | 00:45 | Del CSV crudo al control de calidad, al riesgo normativo ISQG/PEL, a los patrones químicos y a un modelo de priorización. | 22 |
| T7 | 00:59 | El visor muestra el riesgo observado y, por separado, la probabilidad estimada, calculada sin ninguna concentración de laboratorio. | 20 |
| T8 | 01:09 | El aprendizaje no supervisado encuentra seis firmas químicas recurrentes. | 10 |
| T9 | 01:17 | El modelo estima, antes del laboratorio, la probabilidad de superar el PEL de al menos un metal, con 20 variables previas. | 22 |
| T10 | 01:25 | La plataforma convierte datos abiertos en prioridades verificables de monitoreo. | 11 |

**Total:** 192 palabras. A 2,6 palabras/s son ~74 s de voz, con 16 s de aire
distribuidos en las pausas. Ritmo recomendado: 150 palabras/minuto, sin
acelerar.

---

## Anexo B · Cifras exactas verificadas

Usar solo estas; no recalcular a mano ni redondear distinto.

| Dato | Valor |
|---|---|
| Registros nacionales del conjunto abierto | 257 092 |
| Muestras en Moquegua | 394 |
| Puntos de muestreo | 193 |
| Expedientes de supervisión | 53 |
| Periodo cubierto | 2013–2026 |
| Concentración en una sola provincia | 73,1 % Carumas |
| Nivel Bajo | 19 |
| Nivel Medio | 89 |
| Nivel Alto | 199 |
| Nivel Muy alto | 63 |
| Sin dato | 24 |
| PLI mediano | 2,445 |
| Muestras con PLI > 1 | 79,7 % |
| Exceden al menos un PEL | 66,5 % |
| Exceden al menos un PEL, sin arsénico | 41,4 % |
| Celdas críticas de 5 km | 15 (12 Carumas, 3 Torata) |
| Patrones químicos | 6 |
| Variables de entrada del modelo | 20 |
| AUC validación agrupada | 0,939 ± 0,023 |
| AUC fuera de bolsa | 0,938 |
| AUC hold-out 2024–2026 (RF) | 0,798 [0,679 – 0,909] |
| R²(log) regresión, CV / hold-out | 0,823 / 0,513 |

**Nunca decir en el video:** que el modelo decide, que la priorización está
validada, que la muestra es representativa o probabilística, ni atribuir la
contaminación a una actividad.

---

## Anexo C · Costo y orden de generación

Tarifa medida en esta cuenta: **30 créditos por cada 6 s a 720p** en Seedance
1.0 Fast (el único modelo sin VIP en el momento de la prueba).

| Escenario | Tomas generadas | Duración | Créditos aprox. |
|---|---|---|---|
| Mínimo | T1 | 8 s | 40 |
| Recomendado | T1 + T2 | 16 s | 80 |
| Completo | T1 a T9 con metraje | 85 s | ~430 |

**Orden sugerido si el saldo es limitado:**

1. Generar T1. Es la que más aporta y la que peor se resuelve con gráficos.
2. Revisar un fotograma antes de gastar en T2.
3. Si T1 convence, generar T2.
4. Nunca generar dos tomas en paralelo: si el estilo sale distinto, se
   desperdicia el doble.

---

## Anexo D · Montaje

```powershell
# 1. Unir tomas en orden
ffmpeg -f concat -safe 0 -i lista.txt -c copy video_sin_audio.mp4

# 2. Mezclar locución
ffmpeg -i video_sin_audio.mp4 -i locucion.wav `
  -map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -b:a 160k -shortest final.mp4
```

`lista.txt` con una línea `file 'T01.mp4'` por toma, en orden.

**Ajustes finales en la cadena de filtros:**

```
delogo        quitar marca de agua del modelo (esquinas)
eq            saturation=0.55 : contrast=1.12 : brightness=-0.07 : gamma=0.92
colorbalance  rs=-0.07 : gs=-0.03 : bs=0.15
vignette      viñeta suave en las cuatro esquinas
```

---

## Anexo E · Qué no generar con IA

| Elemento | Motivo | Alternativa |
|---|---|---|
| Cifras y rótulos | Los modelos deforman números | Superponer en edición |
| Mapas con coordenadas | Invención de geografía | Figura real del proyecto |
| Gráficos de barras o líneas | Ejes y escalas falsos | Matplotlib del repositorio |
| Capturas del visor | Deben ser el sistema real | `mapa_focos_moquegua.html` |
| Diagrama DSR | Riesgo de texto corrupto | Gráfico vectorial |
| Logos institucionales | Uso no autorizado | Texto plano |

---

## Anexo F · Prompts de imagen

Stills de referencia. Se generan con **Seedream 5.0 Flash**, `--mode t2i`,
`--ratio 16:9`, `--resolution 2K`, `--count 1`.

Un still aprobado sirve para dos cosas: revisar el encuadre antes de gastar en
video, y alimentar la animación con `--ref`.

---

### F1 · Corte transversal agua / sedimento
**Uso:** imagen base de T1.

```
Photorealistic underwater cross-section, documentary still frame.
Vertical composition divided by the water surface line: above it, clear water
seen edge-on; below it, the water column and the sediment bed.
The sediment bed occupies the lower third: dark compacted mud with clearly
visible horizontal strata of silt, clay and fine sand in grey-brown tones.
In the water column, a sparse cloud of very fine amber mineral particles
suspended at different depths, some of them touching the mud surface.
Soft caustic light patterns on the surface, diffused daylight from above,
deep shadows at the bottom.
Lens 85 mm macro, shallow depth of field, crisp detail on the sediment strata,
fine natural grain.
Palette: deep navy, desaturated teal, wet grey-brown, muted amber highlights.
Mood: calm, scientific, premium documentary still.
No text, no letters, no numbers, no logos, no watermarks,
no people, no animals, no fish, no plants, no algae, no coral,
no cartoon, no illustration, no 3D render, no infographic.
```

---

### F2 · Fondo de río con estratos
**Uso:** plano cerrado para el cierre de T1 o fondo de transición.

```
Photorealistic macro still of a river sediment bed seen from just above,
at a very low angle almost parallel to the bottom.
Compacted wet mud with thin alternating layers of silt and sand, small pebbles
partially buried, faint ripple marks on the surface, a thin film of clear water
flowing over it.
Very fine amber dust settles onto the surface in a soft diagonal sweep.
Cold diffused light, deep shadows in the depressions, high micro-texture detail.
Lens 100 mm macro, shallow depth of field, natural grain.
Palette: dark navy shadows, grey-brown mud, muted teal water film.
No text, no letters, no numbers, no logos, no watermarks,
no people, no animals, no plants, no algae, no footprints, no tools,
no cartoon, no illustration, no 3D render.
```

---

### F3 · Valle andino, vista aérea
**Uso:** imagen base de T2.

```
Photorealistic aerial documentary still, top-down view of a dry Andean valley
at 3500 meters altitude.
Arid ochre and grey terrain, deeply eroded ravines, a thin winding river with
shallow braided water, scattered low shrubs, distant ridgelines fading into
atmospheric haze.
The lower-left third of the frame is uniform and dark (ground in shadow),
deliberately empty to leave negative space for typography.
Diffused high-altitude daylight, cool cast, desaturated colors, fine grain.
Palette: deep navy shadows, desaturated teal water, muted ochre and grey rock.
Mood: sober, cartographic, premium documentary.
No text, no letters, no numbers, no logos, no watermarks,
no people, no vehicles, no roads, no buildings, no towns, no livestock,
no cartoon, no illustration, no 3D render, no satellite UI overlay.
```

---

### F4 · Textura de lodo y limo
**Uso:** fondo de la toma 4 y de cualquier transición.

```
Photorealistic extreme macro still of wet river mud and fine silt.
Uneven surface with small ridges, cracks and grains of sand, a thin sheen of
water reflecting a cold grey sky, tiny air bubbles trapped in the mud.
Very shallow depth of field, only a narrow band in the centre is sharp.
Cold diffused light, high micro-contrast, natural grain.
Palette: grey-brown, deep navy shadows, muted teal reflections.
No text, no letters, no numbers, no logos, no watermarks,
no people, no animals, no plants, no algae,
no cartoon, no illustration, no 3D render.
```

---

### F5 · Superficie de agua turbia
**Uso:** opcional, apertura alternativa o fondo del cierre.

```
Photorealistic still of the surface of a slow turbid river, shot at a very low
angle so the water fills the frame.
Fine ripples and gentle concentric disturbances, suspended sediment giving the
water a milky grey-teal opacity, soft reflections of an overcast sky.
Cold diffused light, no direct sun, subtle grain.
Palette: desaturated teal, slate grey, deep navy in the troughs.
No text, no letters, no numbers, no logos, no watermarks,
no people, no boats, no animals, no plants, no debris,
no cartoon, no illustration, no 3D render.
```

---

### F6 · Muestras de sedimento
**Uso:** opcional, apoyo de T5 (fase de construcción).

```
Photorealistic still of sediment samples on a brushed stainless steel table.
Four clear glass jars filled with grey-brown wet sediment, white labels with no
legible writing, a small steel scoop, a folded nitrile glove, soft reflections
on the metal.
Overhead diffused laboratory light, cool white balance, shallow depth of field.
Palette: cool greys, steel, muted brown, one small amber accent.
No text, no letters, no numbers, no readable labels, no logos, no watermarks,
no people, no faces, no hands, no equipment brand marks,
no cartoon, no illustration, no 3D render.
```

---

### Costo y control de las imágenes

- Las imágenes se generan en segundos y cuestan mucho menos que el video.
- **Aprobar F1 antes de generar T1.** Si F1 no convence, cambiar el prompt y
  repetir la imagen; nunca pasar directo al video.
- Guardar el `nodeId` de la imagen aprobada: es la referencia que usa el video.
- No generar F5 ni F6 salvo que sobre tiempo de edición.

---

## Anexo G · Figuras reales del proyecto

Estas imágenes ya existen en `reports/figures/` y son las que deben aparecer en
el video. No se generan: se reutilizan tal cual, porque son el resultado real
del análisis.

### G1 · Mapa de nivel de riesgo
**Usa en:** T2, T7, T9.

![Mapa de nivel de riesgo](figures/07_mapa_nivel_riesgo.png)

- Autor: pipeline del proyecto (`run_pipeline.py`).
- Contenido: 193 puntos en UTM 19S, coloreados por nivel CCME.
- Formato: 719 × 814 px, vertical. Requiere tarjeta contenedora, no recorte.

### G2 · Distribución de niveles
**Usa en:** T2 o T3, como apoyo de la cifra «394 muestras».

![Distribución de nivel de riesgo](figures/20_nivel_riesgo.png)

- Contenido: Bajo 19 · Medio 89 · Alto 199 · Muy alto 63 · Sin dato 24.
- Formato: 805 × 487 px, horizontal.

### G3 · Perfil de los seis patrones químicos
**Usa en:** T8.

![Perfil de clusters](figures/11_perfil_clusters.png)

- Contenido: elementos dominantes por cluster.
- Formato: 1234 × 713 px, horizontal.

### G4 · Proyección PCA con clusters
**Usa en:** T8, como plano de detalle.

![PCA y clusters](figures/09_pca_clusters.png)

- Formato: 1378 × 665 px, horizontal.

### G5 · Excedencias por metal
**Usa en:** T3, para justificar por qué se compara contra guías.

![Excedencias](figures/19_excedencias.png)

- Formato: 1189 × 1254 px, vertical. Requiere tarjeta contenedora, igual que G1.

### G6 · Serie temporal
**Usa en:** T2, si se quiere mostrar el periodo 2013–2026.

![Serie temporal](figures/06_serie_temporal.png)

### G7 · PLI por distrito
**Usa en:** T3 o como refuerzo del nivel Alto.

![PLI por distrito](figures/05_pli_por_distrito.png)

### Figuras que NO deben usarse en el video

| Figura | Motivo |
|---|---|
| `14_curva_roc.png` | Demasiado técnica para 90 s; invita preguntas que el video no responde |
| `16_shap_summary_regresion_pli.png` | Densidad ilegible en pantalla |
| `18_shap_dependence_regresion_pli.png` | Ídem |
| `12_comparacion_modelos_*.png` | Tablas pequeñas, no se leen en video |
| `01_cobertura_parametros.png` | Diagnóstico interno, no aporta al relato |

---

## Anexo H · Lista de verificación antes de publicar

- [ ] Ninguna toma dice «zona minera», «pasivo ambiental» ni atribuye
      responsabilidad a una empresa o actividad.
- [ ] Ningún rótulo afirma que el modelo decide o que la priorización está
      validada.
- [ ] Aparece la línea «Estimación de apoyo a la priorización. No sustituye el
      muestreo ni el análisis de laboratorio.»
- [ ] Las cifras coinciden con el Anexo B.
- [ ] No se afirma que el muestreo sea probabilístico ni representativo.
- [ ] El video dice «fondo de masas de agua», no «zonas supervisadas».
- [ ] Locución entre 2,4 y 2,8 palabras por segundo.
- [ ] Duración exacta de 90 s.
- [ ] Sin marcas de agua de las herramientas generativas.
