# LoRA-CW v1.0.0 (ARCHIVADO — intento sobre E4B)

> **Archivado el 8 de septiembre de 2026.** Este notebook (E4B + anotación sintética) no
> se despliega — regresionó frente a E2B (recall 0.67→0.39). La carpeta `v1.0.0/` se
> reutilizó para una reescritura sobre `google/gemma-4-E2B-it` con pool de etiqueta
> humana; ver `../README.md` y `../cw_adapter.ipynb`. Este archivo queda como registro
> histórico del intento original.

## Que cambia respecto a v0.2.1

v1.0.0 es un salto **mayor** de version: cambia el **modelo base** de entrenamiento, de
`google/gemma-4-E2B-it` a **`google/gemma-4-E4B-it`** — sigue siendo familia Gemma 4
(arquitectura elastica con altup/laurel/PLE), solo que la variante "Effective 4B" (~8B
parametros reales, no 4B — el nombre "E4B" es la nomenclatura elastica de Google, no el
tamano real). Ya existe como `gemma-4-e4b` en `src/ltv/models.yaml`.

**No es una re-anotacion ni un cambio de prompt** — el dataset y `data/prompts/cw.md`
siguen siendo los de v0.2.1 salvo que se decida lo contrario. Ver
[[feedback_versioning_base_model_change]] en memoria para el porque del numero v1.0.0
(no v0.3.0 ni v0.5.0).

## Motivacion y riesgo aceptado

E4B-it **no resuelve** el riesgo de `target_modules` no estandar documentado para E2B
(`per_layer_projection`, `input_proj`, `output_proj`, `relative_k_proj`, etc.) — es la
misma arquitectura elastica, solo mas grande. Se eligio sobre la alternativa evaluada
(`gemma-3-4b-it`, familia Gemma 3 sin ese riesgo) porque el usuario prioriza quedarse
dentro de la familia Gemma 4. El riesgo se mitiga igual que en v0.1.0: correr
`hf_jobs_smoke_test.py` antes de escalar a un server completo (ver
[[infra_vllm_hf_jobs]] — en E2B los 282 warnings de Punica resultaron ser 100% ruido de
encoders multimodales, ningun modulo de texto se ignoro; falta confirmar lo mismo para
E4B).

## Pendiente antes de entrenar (no hecho todavia)

- [ ] Partir de `cw_adapter.ipynb` de v0.2.1 (la ultima version JSON-directo probada en
      produccion, no de v0.2.2 que quedo con resultados sin completar) y cambiar solo la
      celda de `MODEL_ID`/`base_model` a `gemma-4-e4b`.
- [ ] Correr el smoke test de `infra/serving/hf_jobs_smoke_test.py` contra el adaptador
      resultante para confirmar que los `target_modules` no estandar cargan sin warnings
      relevantes en vLLM, igual que se confirmo para E2B.
- [ ] Vigilar VRAM/costo: E4B (~8B reales) es mas pesado que E2B (~5B) — revisar el
      flavor de HF Jobs usado en `hf_jobs_server.py` (l40sx1 48GB elegido para E2B con
      8 combinaciones; puede necesitar ajuste).
- [ ] Definir si v1.0.0 reentrena sobre el mismo dataset v0.2.1 (`gemini-3.5-flash`) o si
      se aprovecha el cambio para incorporar CLEF CheckThat! — **ver nota de abajo**.

## Nota: CLEF CheckThat! ya esta descargado (2026-08-30)

`data/datasets/download_cw_datasets.py` bajo y normalizo los datasets de
check-worthiness a `data/datasets/CheckThat/` (88,376 filas). Dato relevante para CW,
medido sobre los datos reales (ver `data/datasets/CheckThat/RESUMEN.md`):

| Dataset | Genero real | Filas | % check-worthy | Palabras (media) |
|---|---|---:|---:|---:|
| `clef2024_task1_en` | **oraciones de debates** | 23,851 | 24.1% | **17.8** |
| `clef2023_task1b_en` | **oraciones de debates** | 23,738 | 24.2% | **17.9** |
| AVeriTeC (corpus actual) | — | 3,483 | — | **17.1** |

El split ingles **no son tweets** (como sugeria el survey `references/2401.11969v3.pdf`)
sino oraciones de transcripciones de debates politicos, con distribucion de longitud casi
identica a AVeriTeC. Es decir: es augmentacion real de **datos con etiqueta humana** de
check-worthiness, en el mismo dominio y sin cambio de idioma — justo lo que la propuesta
de tesis (Tabla 4) designaba para LoRA-CW.

**Decision pendiente:** si v1.0.0 debe ser (a) solo cambio de modelo base sobre el dataset
sintetico v0.2.1 — la comparativa mas limpia — o (b) cambio de modelo base + augmentacion
con `clef2024_task1_en`, que mezcla dos variables a la vez. Recomendacion: hacer (a)
primero para aislar el efecto del modelo base, y dejar la augmentacion para v1.1.0.

## RESULTADOS (corrido 2026-08-30) — REGRESION, no desplegar

| Metrica | v0.2.0 (E2B) | v0.2.1 (E2B) | **v1.0.0 (E4B)** |
|---|---:|---:|---:|
| Accuracy | 0.548 | 0.595 | 0.675 |
| F1 (check-worthy) | 0.557 | 0.599 | **0.518** |
| Recall (check-worthy) | 0.43 | 0.67 | **0.39** ← peor que v0.2.0 |
| Precision (check-worthy) | 0.78 | 0.54 | **0.79** |

Matriz [[TN,FP],[FN,TP]], eval n=744: v0.2.1 = 218/189/112/225 — **v1.0.0 = 372/35/207/130**.

**CW se queda en v0.2.1 como produccion.** v1.0.0 revierte al sesgo conservador de v0.2.0
(sub-predice check-worthy: solo 22.2% de las predicciones son positivas vs 45.3% real) y
su recall queda **por debajo** de la version mas vieja de todas. Para un filtro de Triage
de primera pasada donde perder claims check-worthy (FN) es mas costoso que sobre-marcar,
esto es un retroceso claro pese a que la accuracy sube.

**Analisis completo + sintesis con CLF y QA (misma causa comun sospechada):**
[`reportes/2026-08-30_cw_qa_v1.0.0_resultados.md`](../../../../reportes/2026-08-30_cw_qa_v1.0.0_resultados.md)

### Hipotesis de trabajo

CLF y QA v1.0.0 tambien regresionaron con el mismo recipe (1 epoch, LoRA r=8). Sospecha:
1 epoch no alcanza para que el LoRA domine el comportamiento base de un modelo ~60% mas
grande. No confirmado — requeriria una corrida con mas epochs o rank mas alto antes de
seguir invirtiendo en E4B.

---

## Notebook — LISTO

`cw_adapter.ipynb` ya existe (31 celdas, generado desde el de v0.2.1). El cambio es
**minimo a proposito** (pedido explicito). **24 de las 31 celdas quedaron intactas.**

| Celda | Cambio |
|---|---|
| 0 | Cabecera: v1.0.0, E4B, riesgo aceptado, instrucciones tras OOM |
| 2 | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` antes de importar torch |
| 7 | URL del modelo gated -> E4B |
| 10 | `MODEL_ID`, `VERSION`, y el bloque de ajuste de memoria (batch 2 / accum 8) |
| 20 | `gradient_checkpointing=True`, batch cableado a `BATCH_SIZE` |
| 29 | Model Card v1.0.0 comparativa con placeholders |
| 30 | Siguientes pasos |

**Sin tocar:** celdas 12-14 (dataset y split), 16 (carga del modelo), 18 (LoRA config),
26-27 (bucle de evaluacion y metricas).

### Historial: OOM en el primer intento (2026-08-30)

La primera version de este notebook dejaba los hiperparametros exactamente como v0.2.1
(batch 4, grad accum 4, sin gradient checkpointing) para que la comparativa fuera de una
sola variable. **Fallo con `CUDA out of memory` en una L4 de 22 GB** durante
`trainer.train()`: E4B (~8B) simplemente no cabe donde cabia E2B (~5B) — murio intentando
reservar 12 MiB con 21.56 GB ya ocupados.

Arreglo aplicado (mismo patron que resolvio el OOM de v0.2.2):

| | v0.2.1 | v1.0.0 |
|---|---|---|
| `per_device_train_batch_size` | 4 | **2** |
| `gradient_accumulation_steps` | 4 | **8** |
| **batch efectivo** | **16** | **16** (sin cambio) |
| `gradient_checkpointing` | False | **True** |
| `per_device_eval_batch_size` | 2 | **1** |

El batch efectivo se mantiene en 16, asi que **la dinamica de entrenamiento no cambia**:
mismo numero de muestras por paso de optimizacion, mismo LR, mismo scheduler. Lo unico
que cambia es el consumo de VRAM y el tiempo (~30% mas lento por el checkpointing). La
comparativa v0.2.1 vs v1.0.0 sigue siendo valida como "solo cambio el modelo base".

De paso se corrigio un bug latente que venia de v0.2.1: la celda 20 tenia
`per_device_train_batch_size=4` **hardcodeado**, ignorando la variable `BATCH_SIZE` de la
celda 10. Ahora se lee de verdad, y hay un `assert` que verifica que el batch efectivo
siga siendo 16 si se tocan los valores.

### Lo que este notebook NO tiene (a diferencia de CLF y QA v1.0.0)

1. **Eval con checkpoint reanudable.** La eval de CW v0.2.1 tomo **136 minutos**
   (10.98 s/ejemplo x 744) y con E4B sera mas. Si Colab corta la sesion, se pierde todo.
   Se puede agregar; es un cambio contenido a la celda 26.
2. **Guard de Model Card incompleta.** La celda 29 tiene marcadores
   `PENDIENTE_COMPLETAR` pero **no** lanza error si se publica sin llenarlos.

### Pregunta que esta version debe responder

v0.2.1 arreglo el recall (0.43 -> 0.67) pero perdio precision (0.78 -> 0.54). La
hipotesis de su model card fue **perdida de senal en la destilacion**: el maestro
`gemini-3.5-flash` rechaza los triviales con claridad (FEVER-family ~85-91% no-CW) pero
un adaptador chico de 1 epoch no la imita. Si es correcta, E4B deberia recuperar
precision sin perder recall. Si la precision sigue en ~0.54, el problema es del dataset o
del prompt, no de capacidad.

## Pendiente antes de entrenar

- [ ] Verificar que Drive tenga `databases/muestra.sqlite` (7,440 claims, ~45%
      check-worthy con `gemini-3.5-flash`) y `prompts/cw.md` v2.
- [ ] Usar GPU **L4 o A100** (T4 probablemente no alcance con E4B).
- [ ] Tras entrenar: smoke test (`infra/serving/hf_jobs_smoke_test.py`).
