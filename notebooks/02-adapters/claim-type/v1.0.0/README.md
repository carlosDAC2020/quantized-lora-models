# LoRA-CLF v1.0.0 — multi-etiqueta sobre etiquetas humanas

**Esta carpeta se reutiliza.** Originalmente `v1.0.0` fue el intento de CLF sobre
`google/gemma-4-E4B-it` con etiquetas sintéticas de Gemini (reportado como regresión, nunca
desplegado). **Ese notebook y su README quedaron archivados en [`legacy/`](legacy/).**

Lo que hay ahora en `clf_adapter.ipynb` es una reescritura completa: entrena sobre
`google/gemma-4-E2B-it` (el modelo que sigue en producción) con las etiquetas **humanas** de
AVeriTeC, y cambia la formulación de la tarea a **multi-etiqueta**.

## Por qué multi-etiqueta

La guía de anotación de AVeriTeC (`references/AVeriTeC.pdf`, Apéndice J.3.8) define el tipo de
afirmación como una elección **no excluyente** — los anotadores eligen *"one or several from the
list"*. Las versiones anteriores forzaban un único tipo. En train, `Causal Claim` aparece sola solo
el 39% de las veces y `Position Statement` el 57%: justo las dos clases que peor funcionaban son las
que más supervisión contradictoria recibían al obligar a elegir una.

## ⚠️ Hallazgo crítico: ninguna versión anterior de CLF entrenó sobre la etiqueta

Medido localmente con el tokenizer real de `google/gemma-4-E2B-it` (calibrado: reproduce exactamente
las longitudes que CW v1.0.0 midió en Colab):

| | Tokens |
|---|---:|
| Parte fija de `prompts/clf.md` | **655** |
| Conversación de entrenamiento completa (3,567 claims) | min 688 · p50 704 · max 780 |
| `MAX_SEQ_LEN` usado en v0.1.0, v0.2.0, v0.2.1, v0.3.0 y el intento E4B | **384** |
| `MAX_SEQ_LEN` usado en v0.2.2 | 640 |

`SFTTrainer` trunca por defecto conservando el inicio (`truncation_mode="keep_start"`) y calcula la
loss sobre toda la secuencia (`assistant_only_loss=False`); la respuesta del asistente va al final.
Con esos límites, **la respuesta con el tipo de afirmación se cortó por completo en el 100% de los
ejemplos de entrenamiento de todas las versiones anteriores**. Esos adaptadores aprendieron a
continuar el texto del prompt, nunca a clasificar, y lo hicieron sin ningún error ni advertencia.

Implicancia: las conclusiones previas sobre CLF ("el adaptador pierde contra su propio maestro",
"el techo son las etiquetas sintéticas") no midieron un adaptador entrenado en la tarea. El mismo
problema afecta a CW v0.1.0–v0.2.1 (parte fija de `cw.md`: 512 tokens, límite 384) y a QA hasta
v0.2.1 y v1.0.0 (parte fija de `qa.md`: 636 tokens, límite 512). La serie actual de CW v1.0.0
(`MAX_SEQ_LEN = 768`, máximo medido 655 + respuesta) **no** está afectada.

El notebook nuevo lo previene dos veces: mide la conversación completa con el chat template real
sobre el 100% del train y falla si no cabe, y verifica sobre el dataset ya tokenizado por
`SFTTrainer` que ningún ejemplo llegue al límite.

## Qué cambia frente a v0.3.0

| Aspecto | v0.3.0 | v1.0.0 multi-etiqueta |
|---|---|---|
| Formulación | Un solo tipo (descarta el 19% multi-tipo) | **Multi-etiqueta** |
| Insumos | `clf_v0.3.0_gold_humano.jsonl` | `databases/clf/train_multilabel_v1.jsonl` + `eval_multilabel_averitec_dev.jsonl` |
| Train | 85% aleatorio de 2,882 claims (train+dev mezclados) | **2,992 claims** del split oficial `train`, sin duplicados ni fuga |
| Eval | 15% aleatorio (n=433), cambia con la seed | **Split oficial `dev` (n=491)**, fijo y reservado |
| Prompt | `prompts/clf.md` | Variante multi-etiqueta inline (mismas definiciones); **no toca `clf.md`** |
| Salida | `{"claim_type": ..., "confidence": 5}` | `{"claim_types": [...]}` |
| `MAX_SEQ_LEN` | 384 (respuesta truncada en el 100%) | **832**, medido (máx. 713) y verificado dos veces en el notebook |
| Referencia | Maestro sintético de un solo tipo | **El mismo modelo base sin LoRA**, mismo prompt, mismo eval |
| Hiperparámetros | 1 epoch · LoRA r=8/α=16 · LR 2e-4 · batch 4×4 | **Idénticos** |

La variable nueva es la formulación multi-etiqueta. `OVERSAMPLE_MINORITARIAS` existe pero está
apagado: es la segunda variable si el gate falla por clases minoritarias.

## Criterio de aceptación

Medido sobre el eval reservado (AVeriTeC `dev`, n=491), comparando el adaptador contra **el mismo
modelo base con el adaptador desactivado** (mismos pesos, prompt y decodificación). Deben cumplirse
las tres a la vez:

| Condición | Umbral |
|---|---|
| F1 macro | adaptador **>** modelo base |
| F1 micro | adaptador **≥** modelo base |
| F1 de cada clase | no cae más de **0.10** frente al modelo base |

- **F1 macro** es la métrica principal porque pesa igual a las clases minoritarias, que son donde
  CLF fallaba.
- **F1 micro** evita ganar en las clases chicas sacrificando el total.
- **La tolerancia por clase** impide que una clase colapse (en el intento E4B, `Causal` cayó de 0.53
  a 0.06). Es 0.10 y no 0 porque `Position Statement` solo tiene 29 ejemplos en el eval.

Se reportan además, sin decidir el gate: **intervalo de confianza bootstrap** de la diferencia en
F1 macro (si incluye 0, repetir con otra seed antes de decidir — la lección de CW), exact match,
Hamming loss, Jaccard, fallos de parseo y **tipos por claim predichos vs reales** (1.159 en el
eval): detecta si el modelo infla la cobertura marcando tipos de más, el análogo multi-etiqueta del
sobre-marcado de CW.

El modelo base se evalúa una sola vez y queda cacheado en Drive; las corridas posteriores (otra
seed, oversampling) solo evalúan el adaptador.

## Requiere en Google Drive (`ltv-LoRa-adapters/`)

- `databases/clf/train_multilabel_v1.jsonl`
- `databases/clf/eval_multilabel_averitec_dev.jsonl`

Generados con `py data/datasets/preparar_clf_multilabel.py`; detalle de construcción, limpieza y
distribuciones en [`databases/clf/README.md`](../../../../databases/clf/README.md).

## Verificación hecha antes de entregar

- **Todas las celdas de código compilan.**
- Las celdas de datos se **ejecutaron de verdad** contra los JSONL reales: configuración, prompt y
  parser (con autoverificación de casos), carga y sanity checks (0 fuga train/eval), construcción de
  ejemplos, split estratificado con y sin oversampling.
- La celda de métricas y gate se ejecutó con predicciones sintéticas de base y adaptador.
- Las celdas que necesitan GPU (modelo, entrenamiento, generación) solo se pudieron compilar.

## Resultado de la 1ª corrida (seed=42, r=8) — primera vez que CLF muestra señal real

| Métrica | Base | Adaptador | Delta |
|---|---:|---:|---:|
| F1 macro | 0.520 | 0.532 | +0.011 (IC95% bootstrap [-0.031, +0.056] — **no concluyente**) |
| F1 micro | 0.637 | 0.749 | +0.112 |
| Exact match | 0.356 | 0.678 | **+0.322** |
| Jaccard | 0.542 | 0.744 | +0.202 |
| Fallos de parseo JSON | 77 (15.7%) | **0** | — |

A diferencia de todo el historial anterior (truncado, nunca vio la etiqueta — sección de arriba),
esta es la **primera corrida de CLF con evidencia real de aprendizaje**: el modelo base zero-shot
falla el formato JSON en 15.7% de los casos (falla dura, sin predicción); el adaptador nunca falla.
Exact match y Jaccard mejoran con margen amplio.

**Por qué el gate NO PASA:** `Position Statement` colapsa de F1=0.25 (base) a **F1=0.00**
(adaptador — 0 aciertos en los 29 casos reales del eval), violando la condición de tolerancia por
clase (0.10). Es la misma "categoría de escape" de siempre (v0.2.1 la volcaba ahí, el intento E4B en
`Quote`, v0.3.0 en `Causal`), ahora como "nunca predecirla" en vez de confundirla con otra.
`Causal` también retrocede levemente (F1 0.38→0.36: sube la precisión, cae fuerte el recall). Las
tres clases grandes mejoran con margen (`Event/Property` +0.07, `Numerical` +0.08, `Quote` +0.17).

**Por qué el F1 macro casi no se mueve:** pesa las 5 clases por igual — el colapso de `Position`
(chica, n=29) cancela casi toda la ganancia real de las clases grandes. El IC95% bootstrap de la
diferencia incluye 0: no es concluyente con este eval.

**Decisión (misma lección que CW):** antes de aceptar o descartar el colapso de `Position` como
real, verificar con otra seed. Notebook actualizado: `RUN_SEED=7` (antes 42), resto de la
configuración idéntica.

## Resultado de la 2ª corrida (seed=7): el colapso se confirma, no era ruido

| Métrica | Base | Adaptador | Delta |
|---|---:|---:|---:|
| F1 macro | 0.520 | 0.503 | −0.017 (IC95% bootstrap [-0.061, +0.026] — no concluyente) |
| F1 micro | 0.637 | 0.754 | +0.118 |
| Exact match | 0.356 | 0.672 | +0.316 |
| Jaccard | 0.542 | 0.741 | +0.200 |
| Fallos de parseo JSON | 77 (15.7%) | **0** | — |

Por clase, comparado con la 1ª corrida:

| Tipo | n | ΔF1 seed=42 | ΔF1 seed=7 |
|---|---:|---:|---:|
| Event/Property Claim | 307 | +0.07 | +0.08 |
| Numerical Claim | 110 | +0.08 | +0.10 |
| Causal Claim | 54 | −0.02 (recall 0.54→0.26) | **−0.24** (recall 0.54→**0.07**) |
| Quote Verification | 69 | +0.17 | +0.17 |
| Position Statement | 29 | **−0.25** (F1 0.25→0.00) | −0.19 (F1 0.25→**0.06**, recall 0.45→0.03) |

**El patrón es idéntico en las dos semillas**: las tres clases mayoritarias mejoran de forma
consistente en ambas corridas; las dos clases minoritarias (`Causal`, `Position`) colapsan en
recall mientras su precisión sube, en las dos. Con dos semillas distintas mostrando el mismo
comportamiento, esto ya no es atribuible a la particularidad de una corrida: es un problema
real de desbalance de clases. Gate ❌ NO PASA en ambas corridas.

**Siguiente paso:** se activa `OVERSAMPLE_MINORITARIAS=True` (sube `Causal`, `Quote` y
`Position` a 400 ejemplos en train) y se vuelve a `RUN_SEED=42` (la seed de la 1ª corrida, para
que el único cambio frente a ella sea el oversampling).

## Resultado de la 3ª corrida (seed=42, `OVERSAMPLE_MINORITARIAS=True`): gate PASA, pero no concluyente

| Métrica | Base | Adaptador | Delta |
|---|---:|---:|---:|
| F1 macro | 0.520 | 0.545 | +0.024 (IC95% bootstrap [-0.028, +0.074] — **no concluyente, incluye 0**) |
| F1 micro | 0.637 | 0.746 | +0.109 |
| Exact match | 0.356 | 0.664 | +0.308 |
| Jaccard | 0.542 | 0.736 | +0.194 |
| Fallos de parseo JSON | 77 (15.7%) | **0** | — |

**Las 3 condiciones del gate pasan.** El sobremuestreo corrigió exactamente lo que lo rompía en
las dos corridas anteriores:

| Clase | seed=42 sin oversample | seed=7 sin oversample | **seed=42 con oversample** |
|---|---:|---:|---:|
| Causal Claim | F1 0.36 (−0.02) | F1 0.14 (**−0.24**, colapso) | F1 0.32 (**−0.06**, dentro de tolerancia) |
| Position Statement | F1 0.00 (**−0.25**, colapso) | F1 0.06 (**−0.19**) | F1 0.17 (**−0.08**, dentro de tolerancia) |

**Efecto secundario a vigilar:** `Numerical Claim` casi no mejora con oversampling (F1 delta
+0.01, contra +0.08/+0.10 en las corridas anteriores) — precisión sube fuerte (0.68→0.92) pero
recall cae (0.78→0.62). No se sobremuestreó (969 ejemplos, ya por encima del objetivo de 400),
pero el train creció ~300 claims duplicados de las clases chicas y su peso relativo se diluyó un
poco. No rompe el gate, es la contrapartida del arreglo.

**Igual que en CW: el gate pasa pero el intervalo de confianza del F1 macro incluye 0.** Antes de
aceptar, se repite con otra seed manteniendo `OVERSAMPLE_MINORITARIAS=True` (único cambio:
`RUN_SEED` de 42 a 7). Notebook actualizado; el resultado de esa cuarta corrida sigue abajo.

## Resultado de la 4ª corrida (seed=7, `OVERSAMPLE_MINORITARIAS=True`): gate PASA y es concluyente

| Métrica | Base | Adaptador | Delta |
|---|---:|---:|---:|
| F1 macro | 0.520 | 0.588 | +0.068 (IC95% bootstrap [+0.026, +0.111] — **concluyente, excluye 0**) |
| F1 micro | 0.637 | 0.754 | +0.117 |
| Exact match | 0.356 | 0.609 | +0.253 |
| Jaccard | 0.542 | 0.731 | +0.190 |
| Hamming loss (menor = mejor) | 0.183 | 0.119 | −0.064 |
| Fallos de parseo JSON | 77 (15.7%) | **0** | — |

| Tipo | n | Base (P/R/F1) | Adaptador (P/R/F1) | ΔF1 |
|---|---:|---|---|---:|
| Event/Property Claim | 307 | 0.73/0.78/0.75 | 0.73/0.96/0.83 | +0.08 |
| Numerical Claim | 110 | 0.68/0.78/0.73 | 0.79/0.83/0.81 | +0.08 |
| Causal Claim | 54 | 0.30/0.54/0.38 | 0.42/0.35/0.38 | +0.00 |
| Quote Verification | 69 | 0.68/0.39/0.50 | 0.83/0.55/0.66 | +0.17 |
| Position Statement | 29 | 0.17/0.45/0.25 | 0.50/0.17/0.26 | +0.01 |

Las 3 condiciones del gate pasan y el intervalo de confianza excluye el cero por primera vez en CLF.
Con dos semillas que pasan el gate con sobremuestreo (promedio de F1 macro 0.567 vs 0.520), **CLF
queda aceptado por el gate**. El efecto secundario visto con seed=42 (`Numerical Claim` casi sin
mejora) no se reprodujo: era específico de esa semilla.

**Reservas:** en `Causal Claim` y `Position Statement` el adaptador empata al base en F1 ganando
precisión pero con menos recall (0.35 vs 0.54 y 0.17 vs 0.45); `Position Statement` tiene solo 29
ejemplos en el eval; y el exact match bajó de ~0.67 a 0.609 (hipótesis no verificada: el modelo
ahora predice más las clases chicas). Adaptador de esta corrida en Drive:
`adapters/clf/v1.0.0/outputs_multilabel_v1_seed7_ep1_r8_oversample`. Publicarlo requiere completar la
Model Card (el notebook bloquea la publicación mientras diga `PENDIENTE_COMPLETAR`).

## Publicar el adaptador (decisión del 30 de septiembre)

Se decidió publicar el adaptador de la 4ª corrida (la configuración que pasó el gate). El notebook
`publicar_adaptador.ipynb` lo sube **desde Drive, sin reentrenar y sin GPU**:

1. Verifica, sin subir nada, que la carpeta es la corrida correcta, que el gate pasó con intervalo
   concluyente y que el archivo de pesos tiene el mismo SHA-1 que el que se evaluó
   (`8fe916935c96860f32efc1404ea6cb06b6afb1e5`).
2. Revisa el repo remoto: exige que exista el tag `v0.2.1` y que no exista `v1.0.0`.
3. Arma la Model Card con las cifras reales de `metricas_gate.json` y pide escribir `PUBLICAR`.
4. Sube en **un solo commit** (con `parent_commit`, para no pisar un cambio concurrente) y crea el tag
   `v1.0.0`. Después descarga el adaptador desde el tag y compara el hash.

`DRY_RUN = True` en la celda de configuración muestra el plan sin subir nada.

**Dataset y licencia.** `publicar_dataset.ipynb` sube `databases/clf/` (los archivos exactos del entrenamiento,
sin modificar) a `CarlosAGDev/ltv-averitec-claim-types`; **se corre primero**, porque la Model Card del
adaptador lo enlaza. AVeriTeC es **CC BY-NC 4.0**, así que el dataset hereda esa licencia y la card del
adaptador declara también CC BY-NC 4.0 (variable `LICENCIA_ADAPTADOR`). Las cards se pueden revisar antes en
`MODEL_CARD_v1.0.0.md` y `DATASET_CARD_v1.0.0.md`. Publicar reemplaza los
archivos de `main` (hoy v0.2.1, que sigue en su tag); **no** conecta el adaptador al pipeline.

## Pendientes conocidos

- Si el adaptador supera el gate y se decide promoverlo: `src/ltv/annotation_schemas.py`
  (`Task2ClaimType`) sigue siendo de un solo tipo, y `src/graphs/triaje/nodes.py` guarda un único
  `claim_type` que además pasa al prompt de LoRA-QA. No se tocaron: solo importan en producción.
- Tiempo de evaluación: ~50 min por pasada (491 claims, generación secuencial). La primera corrida
  hace dos pasadas (base + adaptador).

**Publicación en dos etapas (agregado el 30 de septiembre).** `publicar_dataset.ipynb` crea el dataset **privado** y
su última celda lo hace público cuando ya lo revisaste. `publicar_adaptador.ipynb` tiene `ETAPA = "staging"` por
defecto: sube a `CarlosAGDev/ltv-lora-clf-staging` (privado) para revisar; con `ETAPA = "publico"` sube al
repositorio público, y exige que el dataset ya sea público.
