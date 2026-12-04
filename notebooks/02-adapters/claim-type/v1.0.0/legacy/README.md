# LoRA-CLF v1.0.0 — LEGACY (intento E4B con etiquetas sintéticas)

> **Archivado el 2026-09-13.** La carpeta `v1.0.0` se reutilizó para CLF multi-etiqueta sobre
> `google/gemma-4-E2B-it` (ver `../README.md`). Este README y `clf_adapter.ipynb` son el registro
> del intento anterior tal como quedó, sin cambios.
>
> ⚠️ **Revisión posterior:** este notebook entrenó con `MAX_SEQ_LEN = 384` y el prompt
> `prompts/clf.md`, cuya parte fija mide 655 tokens con el tokenizer real. La respuesta objetivo
> quedó truncada en el 100% de los ejemplos, así que la "regresión" reportada abajo no mide un
> adaptador que haya aprendido la tarea. Las mediciones del maestro contra el gold humano sí siguen
> siendo válidas.

## Que cambia respecto a v0.2.1

v1.0.0 es un salto **mayor** de version: cambia el **modelo base** de entrenamiento, de
`google/gemma-4-E2B-it` a **`google/gemma-4-E4B-it`** — sigue siendo familia Gemma 4
(arquitectura elastica con altup/laurel/PLE), solo que la variante "Effective 4B" (~8B
parametros reales, no 4B). Ya existe como `gemma-4-e4b` en `src/ltv/models.yaml`.

**No es una re-anotacion ni un cambio de prompt** — el dataset y `data/prompts/clf.md`
siguen siendo los de v0.2.1 (Acc 0.728, F1 macro 0.65, produccion actual) salvo que se
decida lo contrario. Ver [[feedback_versioning_base_model_change]] en memoria para el
porque del numero v1.0.0 (no v0.3.0 ni v0.5.0).

## Motivacion y riesgo aceptado

E4B-it **no resuelve** el riesgo de `target_modules` no estandar de E2B — es la misma
arquitectura elastica, solo mas grande. Se prioriza quedarse dentro de la familia
Gemma 4 sobre la alternativa evaluada (`gemma-3-4b-it`). Mitigacion: correr
`hf_jobs_smoke_test.py` antes de escalar a un server completo (ver
[[infra_vllm_hf_jobs]]).

## RESULTADOS (corrido 2026-08-30) — REGRESION, no desplegar

| Metrica | v0.2.1 (E2B) | **v1.0.0 (E4B)** | Δ |
|---|---:|---:|---:|
| Accuracy | 0.728 | **0.671** | −0.057 |
| F1 macro | 0.651 | **0.470** | −0.181 |
| F1 weighted | 0.745 | **0.651** | −0.094 |
| Fallos JSON | 0 | 0 | = |

**CLF se queda en v0.2.1 como produccion.** v1.0.0 NO se publica como version recomendada.

### El patron: la "categoria de escape" se mudo

| Clase | reales | pred. v0.2.1 | pred. v1.0.0 | F1 v0.2.1 → v1.0.0 |
|---|---:|---:|---:|---|
| Event/Property | 159 | 153 | 178 | 0.76 → 0.76 |
| Numerical | 101 | 88 | 76 | 0.87 → 0.78 |
| **Causal** | 33 | 16 | **1** | 0.53 → **0.06** |
| **Quote** | 29 | 21 | **76** | 0.68 → 0.48 |
| **Position** | 16 | **60** | 6 | 0.42 → 0.27 |

v0.2.1 volcaba lo dudoso en Position; v1.0.0 lo volca en Quote. **No aprendio mejores
fronteras, cambio de basurero.** Causal se predijo 1 sola vez en 338 ejemplos.

### Diagnostico: el problema son las etiquetas, no el modelo

Midiendo el maestro sintetico contra los `claim_types` **humanos** de AVeriTeC (3,483
claims comparables, ya en disco):

- `gemini-3.5-flash` acierta el tipo humano exacto solo el **73.8%** de las veces
  (`gemini-3.1-flash-lite`: 72.6% — por eso cambiar de maestro en v0.2.1 no movio la
  frontera E/P-vs-Position).
- En **`Position Statement` el maestro se equivoca mas de lo que acierta**: dice
  Event/Property el 41% y Position el 37%. El adaptador no podia superar su techo.
- La unica clase donde el maestro es solido es `Numerical` (90%) — y es la unica que el
  adaptador clasifica bien de forma consistente.
- Ademas, **19% de los claims son multi-tipo** y el esquema actual fuerza uno solo.
  `Causal` aparece sola solo el 40% de las veces, `Position` el 59%.

**Analisis completo, opciones de dataset y busqueda de fuentes externas:**
[`reportes/2026-08-30_clf_v1.0.0_diagnostico_dataset.md`](../../../../reportes/2026-08-30_clf_v1.0.0_diagnostico_dataset.md)

### Siguiente paso recomendado

Re-entrenar CLF con las etiquetas humanas de `data/datasets/AVeriTeC/` (2,883 claims sin
ambiguedad, o 3,568 en multi-etiqueta) en vez de las sinteticas. Coste ~0, ya estan en
disco. **No invertir en modelos base mas grandes: v1.0.0 ya demostro que por ahi no es.**

---

## Notebook — LISTO

`clf_adapter.ipynb` ya existe (31 celdas, generado desde el de v0.2.1). Cambios aplicados:

| Celda | Cambio |
|---|---|
| 0, 7 | Documentacion: E4B, riesgo aceptado, requisito de GPU L4/A100 |
| 10 | `MODEL_ID = "google/gemma-4-E4B-it"`, `VERSION = "v1.0.0"`, `BATCH_SIZE=2`, `GRAD_ACCUM=8` |
| 20 | `gradient_checkpointing=True`, batch cableado a `BATCH_SIZE` (antes estaba hardcodeado en 4) |
| 23 | Liberacion de memoria robusta (no falla si la variable ya no existe) + reporta VRAM |
| 24, 26 | **Eval con checkpoint incremental y reanudable** (`eval_parcial.jsonl`, con `fsync`) |
| 29 | Model Card v1.0.0 comparativa + **guard que impide publicar con resultados sin llenar** |
| 30 | Siguientes pasos concretos |

Todo lo demas (dataset, prompts, split seed 42, LoRA r=8/alpha=16, LR) es identico a
v0.2.1 a proposito: la comparativa debe aislar el efecto del modelo base.

### Sobre el checkpointing de la evaluacion

La eval de v0.2.1 tomo ~35 min y E4B es mas lento. Cada prediccion se escribe a disco
apenas se calcula, asi que una desconexion de Colab ya no obliga a re-evaluar desde cero:
al re-correr la celda, reanuda. Para re-evaluar limpio hay que borrar
`eval_parcial.jsonl` del `OUTPUT_DIR`.

### Sobre el guard de la Model Card

La celda 29 lanza `RuntimeError` si la card todavia contiene `PENDIENTE_COMPLETAR`.
Es deliberado: CW v0.2.2, QA v0.2.1 y QA v0.2.2 quedaron con la seccion de resultados
en placeholder y eso hizo perder tiempo despues al no saber que se habia evaluado de
verdad. Para saltarlo conscientemente: `PERMITIR_CARD_INCOMPLETA = True`.

## Pendiente antes de entrenar

- [ ] Verificar que Drive tenga `databases/muestra.sqlite` con anotaciones de
      `gemini-3.5-flash` y `prompts/clf.md` v2.
- [ ] Usar GPU **L4 o A100** (T4 puede quedarse corta con E4B incluso en 4-bit).
- [ ] Tras entrenar: smoke test (`infra/serving/hf_jobs_smoke_test.py`) para confirmar
      que vLLM aplica los `target_modules` no estandar de la arquitectura E4B.
- [ ] Confirmar que las 5 categorias canonicas de AVeriTeC siguen intactas en la salida.
