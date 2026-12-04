# LoRA-CW v1.0.0 — reescrito sobre pool humano

**Esta carpeta se reutiliza.** Originalmente `v1.0.0` fue el primer (y único) intento de
CW sobre el modelo base `google/gemma-4-E4B-it` con anotación sintética — ver
`hallazgo_e4b_undertrained` en memoria: esa versión regresionó (recall 0.67→0.39) y nunca
se desplegó. **Ese notebook y su README quedaron archivados en [`legacy/`](legacy/).**

## ⚠️ Segundo intento en curso: `pool_v1` falló el gate, se usa `pool_v3`

El primer intento con pool humano (`databases/cw/train_pool_v1.jsonl`, 8,476 filas, solo
positivos de AVeriTeC) **no pasó el gate**: recall 0.500 en held-out (n=212) contra un
umbral de 0.836, con precisión casi perfecta (0.968). Diagnóstico confirmado con datos: el
100% de los positivos de entrenamiento eran de AVeriTeC (afirmaciones redactadas de
fact-checking, ~17 palabras) y el 100% de los positivos del eval son de CheckThat!
(debates hablados, ~22-24 palabras) — el adaptador nunca vio un positivo con la forma de lo
que el gate exige. La clase negativa (el foco de toda la semana 2) nunca fue el problema.

`databases/cw/train_pool_v3.jsonl` (9,419 filas, 47.0% positivo) corrige esto agregando 943
positivos de CheckThat! (debates, split `train`, excluidos los del eval) sin tocar la clase
negativa. El notebook actual (`cw_adapter.ipynb`) ya apunta a `pool_v3` — ver
`POOL_TAG` en la celda de configuración y `OUTPUT_DIR` separado por tag para no pisar los
resultados del intento con `pool_v1`.

Lo que hay ahora en esta carpeta (`cw_adapter.ipynb`) es una reescritura completa: entrena
sobre `google/gemma-4-E2B-it` (el modelo que sigue en producción) usando el pool de
**etiqueta humana** construido en la semana 2 del cronograma —
`backlog/semana-02_31ago-06sep/rev-2/candidatos-clase-negativa.md`— en vez de anotación
sintética de Gemini.

## Por qué E2B y no E4B

E4B ya demostró que empeora CW (y CLF) con el recipe actual — la decisión documentada fue
quedarse en E2B para producción y no seguir invirtiendo en E4B sin cambiar el recipe. Reusar
el pool nuevo sobre E4B habría mezclado dos variables (dataset + modelo base) en el mismo
experimento, sin forma limpia de saber cuál explicaría el resultado.

## Qué cambia frente a todas las versiones anteriores (v0.1.0-v0.2.2)

| Aspecto | v0.1.0-v0.2.2 | Esta versión |
|---|---|---|
| Fuente de etiquetas | Sintética (Gemini sobre AVeriTeC+FEVER) | **Humana** (AVeriTeC + CheckThat!/ClaimBuster/LESA/MultiCW) |
| Clase negativa | Inestable (hasta 6x de discrepancia entre versiones del maestro sintético) | Estable, balanceada |
| Prevalencia positiva del pool | ~65-95% según versión | 47.0% (`pool_v3`, objetivo 46.6%) |
| Insumos | `databases/muestra.sqlite` | `databases/cw/train_pool_v3.jsonl` + `databases/cw/eval_humano_checkthat.jsonl` |
| Salida del modelo | `check_worthy` + `confidence` + `reason` | Solo `check_worthy` — el pool no trae confianza/razón por ejemplo |
| Prompt | `prompts/cw.md` (pide los 3 campos) | Variante simplificada inline en el notebook — no toca `cw.md`, que hoy es la política de producción viva y el baseline del gate |
| Eval de aceptación | 90/10 del propio pool sintético | Eval humano reservado, nunca tocado en entrenamiento (`held_out=true`, n=212) |

## Criterio de aceptación

Definido en `backlog/semana-02_31ago-06sep/rev-2/reporte-avance.md`, sección 8 — deben
cumplirse las 3 a la vez sobre el corte `held_out` (n=212):

| Métrica | Umbral |
|---|---|
| Recall (check-worthy) | ≥ 0.836 |
| Precision (check-worthy) | ≥ 0.895 |
| F1 (check-worthy) | > 0.864 |

Estos umbrales son el modelo base sin LoRA (zero-shot, `cw.md`) contra el mismo eval humano
— no se usan las métricas de v0.1.0-v0.2.2 como referencia porque se entrenaron con datos
sintéticos que ya se demostraron inestables.

## Pendiente conocido

Si esta versión supera el gate y se promueve a producción, falta decidir cómo se concilia
la ausencia de `confidence` con `src/ltv/annotation_schemas.py` (`Task1CheckWorthy` sigue
exigiéndolo) — no se tocó ese archivo en esta ronda porque solo importa en producción
(`src/graphs/triaje/nodes.py`), no en entrenamiento/evaluación.

## Requiere en Google Drive

- `databases/cw/train_pool_v3.jsonl` y `databases/cw/eval_humano_checkthat.jsonl` (ver
  `databases/cw/README.md` local para cómo se construyeron)
- Términos de MultiCW: el pool incluye 3,130 filas derivadas de ese dataset (acceso
  académico) — mantener privada cualquier copia subida a Drive/HF.

## Publicación de la opción A (rev-4, 30 de septiembre)

Decisión de la revisión 4: publicar la **opción A** (pool v3, rank 8, semilla 42, 1 época), priorizando no perder
afirmaciones verificables. Sus pesos están en Drive en `adapters/cw/v1.0.0/outputs_pool_v3` (la carpeta anterior a
los sufijos de semilla y épocas; ninguna corrida posterior escribió en ella).

| Notebook | Qué hace |
| --- | --- |
| `publicar_dataset_cw.ipynb` | Publica **solo las fuentes redistribuibles** del pool (AVeriTeC, CheckThat!, ClaimBuster: 5,586 de 9,419 filas) y el eval completo, un archivo por licencia, en `CarlosAGDev/ltv-cw-check-worthiness`. **Excluye LESA** (sin licencia) y **MultiCW** (acceso restringido) y verifica que no se cuele ninguna fila suya. Crea el repo privado. |
| `publicar_adaptador_cw.ipynb` | **Necesita GPU.** El notebook de entrenamiento de entonces no guardó métricas ni el hash de los pesos, así que **re-evalúa** el held-out (con y sin adaptador, mismo prompt) y se detiene si no reproduce 0.861 / 0.890 / 0.875. Guarda predicciones y métricas en `outputs_pool_v3/publicacion_v1.0.0/`. Publica primero en un repo staging privado; licencia de solo investigación, no comercial. |

Orden: dataset (privado → público) y después el adaptador (staging → público). Detalle de licencias, citas y
decisiones pendientes en `backlog/semana-02_31ago-06sep/rev-4/reporte-avance.md`.
