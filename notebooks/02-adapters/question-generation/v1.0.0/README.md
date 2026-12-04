# LoRA-QA v1.0.0 — sub-preguntas humanas reales de AVeriTeC, multi-etiqueta

**Esta carpeta se reutiliza.** Originalmente `v1.0.0` fue el intento de QA sobre
`google/gemma-4-E4B-it` con preguntas sintéticas de Gemini. **Ese notebook y su README quedaron
archivados en [`legacy/`](legacy/).**

Lo que hay ahora en `qa_adapter.ipynb` es una reescritura completa: entrena sobre
`google/gemma-4-E2B-it` (el modelo que sigue en producción) con las sub-preguntas **humanas
reales** de AVeriTeC, y cambia la formulación a **multi-etiqueta** (heredando la lista de
`claim_types` de CLF, ya reformulado a multi-etiqueta).

## Defecto 1: QA nunca entrenó con las sub-preguntas humanas reales

Todas las versiones anteriores (v0.1.0–v1.0.0, incluido el intento E4B) entrenaron con
sub-preguntas **generadas por `gemini-3.1-flash-lite`** (`databases/muestra.sqlite`), pese a que
AVeriTeC ya trae sub-preguntas escritas por los propios verificadores humanos que armaron el
dataset — el mismo dato que la propuesta declara como fuente de entrenamiento ("AVeriTeC Q&A
pairs") y que el paper de AVeriTeC reivindica como su aporte distintivo ("the first AFC dataset to
provide both question-answer decomposition and justifications"). Es el mismo error de origen que
tenían CW (check-worthiness) y CLF (`claim_types`) antes de corregirlo.

## ⚠️ Defecto 2: el truncamiento silencioso más severo de los tres adaptadores

Medido localmente con el tokenizer real de `google/gemma-4-E2B-it` (calibrado: reproduce
exactamente las longitudes que CW v1.0.0 midió en Colab), sobre el pool sintético real de QA
(`muestra.sqlite`, 7,440 anotaciones de `gemini-3.1-flash-lite`) usando el prompt de producción
`prompts/qa.md`:

| `MAX_SEQ_LEN` histórico | Versiones | Prompt SOLO ya excede el límite | Conversación completa excede |
|---|---|---:|---:|
| 512 | v0.1.0, v0.2.0, v0.2.1, v1.0.0 | **100.0%** | 100.0% |
| 768 | v0.2.2 | 0% (cabe) | 36.0% |

La parte fija de `prompts/qa.md` mide **636 tokens**. Con `MAX_SEQ_LEN=512`, ni siquiera la
instrucción completa entraba — antes de sumar el claim o la respuesta. Es el peor caso de
truncamiento medido en el proyecto (peor que CW: 512 tok vs límite 384; y que CLF: 655 tok vs
límite 384/640, donde al menos parte de la instrucción cabía). `SFTTrainer` trunca por defecto
conservando el inicio (`truncation_mode="keep_start"`); la respuesta va al final: **ninguna versión
anterior de QA entrenó de forma confiable sobre su propia etiqueta.**

El notebook nuevo lo previene dos veces: mide la conversación completa con el chat template real
sobre el 100% del train y falla si no cabe, y verifica sobre el dataset ya tokenizado por
`SFTTrainer` que ningún ejemplo llegue al límite.

## Prompt calibrado con el EDA real de AVeriTeC

El prompt inline de este notebook (no toca `prompts/qa.md`) traduce como guía — no como regla
rígida — los patrones reales medidos en `data/datasets/AVeriTeC/README.md` (sección "QA
(subpreguntas)"): Numerical Claim tiene la mayor proporción de respuestas Abstractive (32.3%,
"una cifra rara vez se responde con sí/no") y Quote Verification la mayor de Boolean (24.3%,
"verificar una cita suele reducirse a si la dijo o no"); las combinaciones multi-tipo piden más
preguntas que cualquier tipo puro (p. ej. Numerical+Quote, media 3.56).

## Qué cambia frente al intento E4B (archivado)

| Aspecto | v1.0.0 E4B (legacy) | v1.0.0 reescrito |
|---|---|---|
| Modelo base | `google/gemma-4-E4B-it` | **`google/gemma-4-E2B-it`** (producción) |
| Preguntas de entrenamiento | Sintéticas (`gemini-3.1-flash-lite`) | **Humanas reales de AVeriTeC** |
| Tipo de afirmación | Un solo `claim_type` | **Lista `claim_types`** (multi-etiqueta) |
| Train / Eval | Mezcla propia sin split oficial | **Split oficial `train`/`dev`** de AVeriTeC, sin fuga |
| Prompt | `prompts/qa.md` sin calibrar | Variante inline calibrada con el EDA real; **no toca `qa.md`** |
| `MAX_SEQ_LEN` | 512 (100% del prompt no cabía) | **1216**, medido (máx. real 1142) y verificado dos veces |
| Métrica de evaluación | — (no se evaluó con rigor) | **Similitud EmbeddingGemma + matching húngaro** |

## Por qué la métrica no es exact-match ni METEOR léxico

QA es generación abierta: no hay una única redacción correcta para una sub-pregunta. El propio
baseline oficial de AVeriTeC usa METEOR con matching húngaro (asignación óptima predicha↔real)
para no penalizar una sub-pregunta válida solo por estar redactada distinto — la misma lección que
llevó a descartar hu-METEOR para Suficiencia
([`hallazgo_fase2_suficiencia_no_implementable`](../../../../backlog/semana-03_07-13-sep/investigacion-fase-2.md)).
Aquí se reemplaza el solapamiento léxico por **similitud semántica de EmbeddingGemma** (ya
validado en Fase 2 con AUC=0.900 en una tarea estructuralmente similar), usando el prefijo de
**similitud simétrica** confirmado en la ficha del modelo
(`"task: sentence similarity | query: {content}"`, igual en ambos lados — distinto del prefijo
asimétrico query/documento que usa el factor de Dominio):

1. Embeber las sub-preguntas generadas y las reales (mismo prefijo simétrico en ambos lados).
2. Matriz de similitud coseno entre todas las parejas generada↔real.
3. `scipy.optimize.linear_sum_assignment` (maximize) — asignación óptima uno a uno.
4. Sumar las similitudes emparejadas y dividir por el número de preguntas **reales** (misma
   convención de reponderación del `metric.py` oficial de AVeriTeC): las reales sin pareja cuentan
   como 0.
5. Promediar ese score por claim sobre todo el eval.

## Criterio de aceptación

Dos condiciones, ambas contra el **mismo modelo base con `disable_adapter()`** (mismos pesos, mismo
prompt, misma decodificación — igual metodología que CW y CLF):

| # | Condición | Umbral |
|---|---|---|
| 1 | **F1** de la similitud emparejada | adaptador **>** base |
| 2 | Fracción de preguntas **únicas** entre claims | **≥ 0.90** (`GATE_MIN_UNICAS`) |

La condición 1 sustituye al gate original, que era **recall puro** y premiaba generar de más (ver
el diagnóstico de la 1ª corrida más abajo). La condición 2 es una guarda explícita contra el
colapso a plantillas: en la 1ª corrida solo el 56.7% de las preguntas del adaptador eran únicas,
contra 98.6% de las humanas — un modelo que repite la misma pregunta no debería pasar un gate
aunque el F1 salga bien.

Se reporta además, sin decidir el gate: IC 95% bootstrap de la diferencia en recall, precisión y F1
(si incluye 0, repetir con otra seed antes de decidir — la lección de CW y CLF), y el **perfil de la
generación** (preguntas por claim, palabras por pregunta, % de ≤5 palabras, % de preguntas "meta",
solapamiento léxico con el claim y distribución de `answer_type`).

## Archivos de esta carpeta

| Archivo | Para qué |
|---|---|
| `qa_adapter.ipynb` | Entrenamiento + evaluación + gate. Se corre en Colab con GPU |
| `diagnostico_corrida.ipynb` | **No entrena ni genera:** re-puntúa en Colab (CPU) las predicciones ya guardadas en Drive, con las 4 variantes de la métrica. Sirve para re-juzgar una corrida sin repetirla |
| `diagnostico_local.py` | La versión de escritorio del anterior: sin GPU, sin torch, solo stdlib. Da el diagnóstico estructural (conteos, diversidad, anclaje) bajando los dos `*_parcial.jsonl` de Drive a `tmp_diag/`. Es el que resolvió el caso de la 1ª corrida |
| `legacy/` | El intento anterior con `gemma-4-E4B-it` y preguntas sintéticas, archivado |

## Requiere en Google Drive (`ltv-LoRa-adapters/`)

- `databases/qa/train_multilabel_v1.jsonl` (2,139 claims)
- `databases/qa/eval_multilabel_averitec_dev.jsonl` (360 claims, **reservado**)

Generados con `py data/datasets/preparar_qa_multilabel.py`; detalle de construcción, limpieza y
distribuciones en [`databases/qa/README.md`](../../../../databases/qa/README.md).

## Verificación hecha antes de entregar

- **Todas las celdas de código compilan** (salvo la celda `%pip install`, que es una magic de
  Jupyter y no Python válido fuera de un notebook — mismo caso que CW y CLF).
- Las celdas de datos se **ejecutaron de verdad** contra los JSONL reales de
  `databases/qa/`: prompt y parser (con autoverificación cruzada contra 200 respuestas humanas
  reales, 200/200 parseadas y exactas), carga y sanity checks (taxonomías válidas, 2-4
  preguntas/claim, 0 fuga train/eval), construcción de ejemplos, split estratificado.
- Las celdas que necesitan GPU (modelo, entrenamiento, generación, EmbeddingGemma) solo se
  pudieron compilar — no hay entorno CUDA local; se corren en Colab.
- El `MAX_SEQ_LEN=1216` viene de medir la conversación completa (prompt + respuesta) con el
  tokenizer real sobre el 100% de los 2,139 claims de train: máximo observado 1142 tokens + 64 de
  margen, redondeado al múltiplo de 64 más cercano.

## Resultado de la 1ª corrida (seed=42, r=8) y su diagnóstico

Resultado tal como salió del gate original (que usaba **solo recall**):

| Métrica | Base | Adaptador | Delta |
|---|---:|---:|---:|
| Recall de similitud emparejada | 0.750 | 0.610 | −0.140 (IC95% [−0.156, −0.124]) |

Parecía una regresión concluyente. Al diagnosticar las predicciones guardadas
(`diagnostico_corrida.ipynb`, que re-puntúa sin reentrenar) aparecieron **dos cosas distintas**, y
la primera invalida esa lectura.

### (a) El gate estaba sesgado: el recall premia generar de más

| | Real | Base | Adaptador |
|---|---:|---:|---:|
| Preguntas por claim | 2.78 | **3.93** (emite 4 en 331/360 claims) | 2.66 |
| Preguntas reales sin pareja posible (de 1,002) | — | 8 (0.8%) | **168 (16.8%)** |
| Claims donde puede "elegir la mejor de 4" | — | 72.2% | 29.4% |

Como el score era `suma(emparejadas) / nº reales`, esas 168 preguntas puntúan 0 por construcción.
Descomposición del gap: **~−0.121 atribuible al conteo, solo ~−0.023 a calidad**. Con proxy léxico,
la **precisión favorecía al adaptador (+0.044)** y el **F1 quedaba en empate (−0.007)**: el
adaptador generaba *la cantidad correcta* (2.66 vs 2.78 real, contra 3.93 del base) y la métrica lo
castigaba por eso. Por eso el gate de esta versión es **F1**.

### (b) El problema real: colapso a plantillas (no el `answer_type`)

| | Real (humano) | Base | Adaptador |
|---|---:|---:|---:|
| Preguntas únicas | 98.6% | 99.4% | **56.7%** |
| Palabras por pregunta | 10.4 | 15.4 | **7.5** |
| Preguntas de ≤5 palabras | 11.3% | 1.0% | **30.6%** |
| Preguntas "meta" (*what is the claim / date of the claim*) | 2.3% | **0.0%** | **10.5%** |
| Solapamiento léxico con el claim | 0.440 | 0.550 | **0.678** |
| `answer_type` Extractive | 50.8% | 63.9% | **98.9%** |

`"what is the claim?"` ×45, `"what is the date of the claim?"` ×37: **43% de las preguntas del
adaptador son duplicados**. Esas preguntas meta **sí existen en el train humano (1.7%)** — el
modelo las **amplificó ~6x**. El colapso de `answer_type` es *síntoma* de esto, no la causa (una
pregunta como "what is the claim?" es Extractive por defecto). Nota de producción: esas preguntas
son inútiles en el pipeline real, porque el claim ya llega con su fecha y su URL de origen.

**Causa probable:** la loss cubría **toda** la secuencia. Con el prompt fijo de 777 tokens contra
respuestas de ~75, **~91% del gradiente se gastaba en reproducir un prompt idéntico** en los 1,925
ejemplos — misma familia de problema que el truncamiento: un default silencioso de TRL.

## Qué cambió en la 2ª corrida (una sola variable) — y por qué NO alcanzó

1. **`COMPLETION_ONLY_LOSS=True`** — el dataset se construyó en formato `prompt`/`completion` para
   que TRL enmascare el prompt, verificado en tiempo real (9.9% de tokens supervisados, dentro del
   rango esperado; ningún ejemplo se perdió por quedar totalmente enmascarado). `OVERSAMPLE_ANSWER_TYPES`
   se mantuvo apagado. `RUN_SEED=42` sin cambios, `OUTPUT_DIR` con sufijo `_completion`.
2. **Gate nuevo:** F1 del adaptador > F1 del base, **y** fracción de preguntas únicas ≥ 0.90.

Resultado real (EmbeddingGemma), gate sobre n=360:

| Métrica | Base | Adaptador | Delta |
|---|---:|---:|---:|
| Recall | 0.750 | 0.658 | −0.092 (IC95% [−0.106, −0.079]) |
| Precisión | 0.526 | 0.547 | +0.021 (IC95% [+0.002, +0.039]) |
| **F1** | 0.605 | 0.577 | **−0.027** (IC95% [−0.043, −0.013]) |

Gate ❌ NO PASA, concluyente en las tres métricas. Y el colapso a plantillas **empeoró** en vez de
mejorar:

| Indicador | 1ª corrida | 2ª corrida |
|---|---:|---:|
| Preguntas únicas | 56.7% | **50.6%** |
| Preguntas de ≤5 palabras | 30.6% | **36.2%** |
| Preguntas "meta" | 10.5% | **14.9%** |
| Boolean | 1.1% | **0.3%** |

**La hipótesis causal de la sección anterior era incompleta.** El prompt es texto copiado en los
1,925 ejemplos: el modelo lo predice casi perfecto muy rápido y su pérdida individual cae a ~0
incluso sin máscara, así que no diluía tanto gradiente como se pensó. Lo que sí hace la máscara es
cambiar el denominador del promedio de la loss: pasa a calcularse **solo** sobre los ~75 tokens
difíciles de la respuesta, subiendo la magnitud efectiva del gradiente por paso — equivalente a
subir el LR sin cambiarlo en el papel. Con el mismo `LR=2e-4` y 1 época, eso aceleró la
convergencia hacia el atajo de menor pérdida en vez de corregirlo. Es un efecto documentado al
pasar a *completion-only loss*: normalmente hace falta bajar el LR junto con el cambio.

## Qué cambia en la 3ª corrida (una sola variable frente a la 2ª)

**`LR: 2e-4 → 5e-5`** (4x menor), manteniendo `COMPLETION_ONLY_LOSS=True` — sigue siendo la
práctica correcta, la corrección es compensar el gradiente concentrado, no revertirla.
`OUTPUT_DIR` con sufijo `_completion_lr5e-05` para no pisar ninguna corrida anterior. Verificado
por compilación y prueba de la lógica del sufijo.

## Resultado de la 3ª corrida (`LR=5e-5`): el LR bajo revierte el retroceso, pero el colapso persiste

| Métrica | Base | Adaptador | Delta |
|---|---:|---:|---:|
| Recall | 0.750 | 0.617 | −0.134 (IC95% [−0.148, −0.119]) |
| Precisión | 0.526 | 0.648 | +0.121 (IC95% [+0.101, +0.141]) |
| **F1** | 0.605 | 0.610 | **+0.006** (IC95% [−0.012, +0.022], no concluyente) |

Gate ❌ NO PASA solo por diversidad (preguntas distintas 56.7% < 90%); el F1 empata con el base.

| | Real | Base | 1ª (LR 2e-4, loss completa) | 2ª (LR 2e-4, enmascarada) | 3ª (LR 5e-5, enmascarada) |
|---|---:|---:|---:|---:|---:|
| Preguntas por afirmación | 2.78 | 3.93 | 2.66 | 3.45 | **2.73** |
| Preguntas distintas entre sí | 98.6% | 99.4% | 56.7% | 50.6% | **56.7%** |
| Preguntas ≤5 palabras | 11.3% | 1.0% | 30.6% | 36.2% | 32.3% |
| Preguntas "meta" | 2.3% | 0.0% | 10.5% | 14.9% | 10.0% |
| Boolean / Extractive | 21.4% / 50.8% | 10.1% / 63.9% | 1.1% / 98.9% | 0.3% / 99.7% | 1.1% / 98.7% |

- **Confirma** que con la loss enmascarada hay que bajar el LR en el mismo cambio: revirtió el
  retroceso (F1 0.577→0.610; preguntas/claim 3.45→2.73, real 2.78).
- **No corrige el colapso:** 56.7% de preguntas distintas, idéntico a la 1ª corrida. Con tres
  configuraciones de loss/LR (56.7% / 50.6% / 56.7%), ni la máscara ni el LR son la causa.
  `answer_type` sigue colapsado a Extractive (98.7% vs 50.8% real).
- **Hipótesis (no verificada): subentrenamiento.** Decodificación voraz (`do_sample=False`) + 1 época
  con lote efectivo 16 ≈ 120 pasos: un modelo que solo aprendió la distribución marginal emite
  siempre la moda (pregunta genérica, Extractive).

## Qué cambia en la 4ª corrida (una sola variable frente a la 3ª)

**`EPOCHS: 1 → 3`**, con `LR=5e-5`, `COMPLETION_ONLY_LOSS=True` y `RUN_SEED=42` sin cambios
(`OUTPUT_DIR` ya incluye `ep{EPOCHS}`, no pisa nada). Cómo leerla, en este orden: perfil de la
generación (preguntas distintas y `answer_type`) → F1 → `eval_loss` por época (si sube de la 2ª a
la 3ª, hay sobreajuste). Si las preguntas distintas suben hacia 90% y aparecen Boolean/Abstractive,
el subentrenamiento queda confirmado; si el colapso persiste o empeora, la cantidad de
entrenamiento no es la causa.

## Pendientes conocidos

- Cuarta corrida (`EPOCHS=3`) pendiente de ejecutar.
- Si el colapso persiste con más épocas, las siguientes variables candidatas son: filtrar del
  train las preguntas "meta" y muy cortas, y/o cambiar la decodificación (muestreo en vez de
  voraz; cambia el protocolo de evaluación de base y adaptador por igual).
- Si el adaptador supera el gate y se decide promoverlo: `src/ltv/annotation_schemas.py`
  (`Task3SubQuestions`) sigue sin soportar `"Unanswerable"`, y `src/graphs/triaje/nodes.py` /
  `data/prompts/qa.md` consumen un solo `claim_type`. No se tocaron: solo importan en producción.
- Tiempo de evaluación: generación secuencial sobre 360 claims (dos pasadas, base + adaptador) más
  el embebido con EmbeddingGemma. La pasada del modelo base queda cacheada en Drive.
- Con CLF y QA reconstruidos por separado, queda pendiente decidir cómo el pipeline de producción
  encadena ambos (CLF produce la lista de tipos que QA consume) — hoy cada uno se verifica solo
  contra el eval reservado de AVeriTeC, no de punta a punta.
