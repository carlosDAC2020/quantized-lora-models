# LoRA-QA v1.0.0 — LEGACY (intento E4B con preguntas sintéticas)

> **Archivado el 2026-09-16.** La carpeta `v1.0.0` se reutilizó para QA con sub-preguntas humanas
> reales de AVeriTeC y multi-etiqueta, sobre `google/gemma-4-E2B-it` (ver `../README.md`). Este
> README y `qa_adapter.ipynb` son el registro del intento anterior tal como quedó, sin cambios.
>
> ⚠️ **Revisión posterior:** este notebook entrenó con `MAX_SEQ_LEN = 512` y el prompt
> `prompts/qa.md`, cuya parte fija mide 636 tokens con el tokenizer real — **el prompt solo, sin
> sumar el claim ni la respuesta, ya no cabía en el 100% de los ejemplos**. La corrección del bug
> de `Literal` (más abajo, "RESULTADOS — la caída original era un BUG DE EVALUACIÓN") sigue siendo
> válida en sí misma (es un problema de parseo, no de truncamiento), pero el 99.6% de validez que
> reporta tampoco mide un adaptador que haya visto su etiqueta de entrenamiento completa: incluso
> la corrida "corregida" entrenó truncada. Además, este intento entrenó con preguntas **sintéticas**
> de `gemini-3.1-flash-lite`, no con las sub-preguntas humanas reales de AVeriTeC.

## Que cambia respecto a v0.2.0

v1.0.0 es un salto **mayor** de version: cambia el **modelo base** de entrenamiento, de
`google/gemma-4-E2B-it` a **`google/gemma-4-E4B-it`** — sigue siendo familia Gemma 4
(arquitectura elastica con altup/laurel/PLE), solo que la variante "Effective 4B" (~8B
parametros reales, no 4B). Ya existe como `gemma-4-e4b` en `src/ltv/models.yaml`.

**No es una re-anotacion ni un cambio de prompt** — el dataset y `data/prompts/qa.md`
siguen siendo los de v0.2.0 (produccion actual, ver [[project_ltv_state]]: QA es el
adaptador con menos iteracion, v0.2.1 y v0.2.2 existen como notebooks pero nunca
llegaron a resultados completos). Ver [[feedback_versioning_base_model_change]] en
memoria para el porque del numero v1.0.0 (no v0.3.0 ni v0.5.0).

## Motivacion y riesgo aceptado

E4B-it **no resuelve** el riesgo de `target_modules` no estandar de E2B — es la misma
arquitectura elastica, solo mas grande. Se prioriza quedarse dentro de la familia
Gemma 4 sobre la alternativa evaluada (`gemma-3-4b-it`). Mitigacion: correr
`hf_jobs_smoke_test.py` antes de escalar a un server completo (ver
[[infra_vllm_hf_jobs]]).

## RESULTADOS — la caida original era un BUG DE EVALUACION, no del modelo

**Corrido 2026-08-30, diagnosticado con los datos reales el 2026-08-31.** La primera
lectura parecia un colapso (91.0% -> 27.7% de validez). **No lo era.** Se bajo el
`eval_parcial.jsonl` real de Drive (via MCP de Google Drive, sin re-correr Colab) y se
re-parsearon los 732 registros normalizando el casing de `answer_type`:

| Metrica | v0.2.0 (E2B) | v1.0.0 (bug de parseo) | **v1.0.0 (corregido)** |
|---|---:|---:|---:|
| Validez JSON+schema | 91.0% | 27.7% | **99.6% (729/732)** |
| Boolean | 3.9% | 34.6% (sesgado) | **17.2%** (ref: 31.4%) |
| Extractive | 76.9% | 25.2% (sesgado) | **56.3%** (ref: 54.9%) |
| Abstractive | 19.3% | 40.2% (sesgado) | **26.5%** (ref: 13.7%) |

**Causa: `data/prompts/qa.md` exige `Extractive`/`Abstractive`/`Boolean` con mayuscula
inicial, pero E4B genero `"extractive"` en minuscula en el 90.0% de los fallos** (476 de
529). El esquema Pydantic (`Literal[...]`) es sensible a mayusculas y los rechazaba todos
como "schema invalido". El resto: 9.6% array pelado `[...]` en vez de
`{"questions": [...]}`, y 1 caso donde el modelo emitio su razonamiento en texto libre y
se quedo sin `max_new_tokens` antes de llegar al JSON.

**QA v1.0.0 probablemente es MEJOR que v0.2.0** una vez arreglado el parseo: mas validez
(99.6% vs 91.0%) y `Extractive` casi identico a la referencia humana (56.3% vs 54.9%,
contra el 76.9% sobre-representado de v0.2.0). Validez por claim_type corregida:
Causal 100%, Event/Property 99.5%, Numerical 99.5%, Position 100%, Quote 100% — nada que
ver con el "6% de Numerical" que parecia catastrofe en la lectura original.

**Antes de considerar esto produccion**, arreglar el `Literal` case-sensitive de
`src/ltv/annotation_schemas.py` (no solo del notebook) — la misma fragilidad rompe
cualquier modelo, no solo E4B, si alguna vez genera el casing distinto.

**Analisis completo (desglose de causas, ejemplos crudos, comparativa con CW y CLF):**
[`reportes/2026-08-30_cw_qa_v1.0.0_resultados.md`](../../../../reportes/2026-08-30_cw_qa_v1.0.0_resultados.md)

---

## Notebook — LISTO

`qa_adapter.ipynb` ya existe (31 celdas, generado desde el de v0.2.0). Cambios aplicados:

| Celda | Cambio |
|---|---|
| 0, 7, 9 | Documentacion: E4B, riesgo aceptado, GPU L4/A100, aviso de eval larga |
| 10 | `MODEL_ID = "google/gemma-4-E4B-it"`, `VERSION = "v1.0.0"`, `BATCH_SIZE=2`, `GRAD_ACCUM=8`, nuevo `EVAL_MAX_EJEMPLOS` |
| 20 | `gradient_checkpointing=True`, batch cableado a `BATCH_SIZE` (antes hardcodeado en 4) |
| 23 | Liberacion de memoria robusta + reporta VRAM (v0.2.0 tenia `del trainer` comentado, desperdiciando VRAM) |
| 24, 26 | **Eval con checkpoint incremental y reanudable** + guarda salidas crudas de los fallos |
| 27 | **Diagnostico de fallos por causa** (truncamiento / JSON malformado / schema invalido) |
| 29 | Model Card v1.0.0 comparativa + **guard que impide publicar con resultados sin llenar** |
| 30 | Siguientes pasos concretos |

Todo lo demas (dataset, maestro `gemini-3.1-flash-lite`, prompts v2, split seed 42, LoRA
r=8/alpha=16, LR) es identico a v0.2.0 a proposito.

### Por que importa tanto el checkpointing aqui

La eval de QA v0.2.0 tomo **331 minutos** (~27 s/ejemplo x 732 ejemplos) y E4B es mas
lento aun. Con Colab eso es varias sesiones. Ahora cada prediccion se persiste con
`fsync` en `eval_parcial.jsonl`: si la sesion cae, re-correr la celda reanuda donde iba
en vez de tirar horas de computo.

Ademas hay `EVAL_MAX_EJEMPLOS` (celda 10): ponlo en `30` para validar el pipeline
completo en minutos antes de lanzar las ~6 horas reales. `None` = evaluacion completa.

### Dos mejoras pendientes de v0.2.0 que ya quedaron implementadas

- **#3 "Inspeccionar los 66 fallos de parseo":** la celda 27 ahora clasifica cada fallo
  por causa y muestra un ejemplo de salida cruda. v0.2.0 nunca supo si sus 66 fallos eran
  truncamiento por `max_new_tokens=300`, JSON malformado o schema invalido.
- **Guard de card incompleta:** justamente QA v0.2.1 y v0.2.2 quedaron sin llenar.

### Sobre el guard de la Model Card

La celda 29 lanza `RuntimeError` si la card todavia contiene `PENDIENTE_COMPLETAR`.
Para saltarlo conscientemente: `PERMITIR_CARD_INCOMPLETA = True`.

## Pendiente antes de entrenar

- [ ] Verificar que Drive tenga `databases/muestra.sqlite` y `prompts/qa.md` v2
      (dos placeholders: `{claim}` y `{claim_type}`).
- [ ] Usar GPU **L4 o A100**.
- [ ] Correr primero con `EVAL_MAX_EJEMPLOS = 30` antes de la eval completa.
- [ ] Tras entrenar: smoke test (`infra/serving/hf_jobs_smoke_test.py`).
