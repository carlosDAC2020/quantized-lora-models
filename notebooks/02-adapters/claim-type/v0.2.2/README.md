# LoRA-CLF v0.2.2 — entrenamiento con razonamiento

## ⚠️ Resultado del experimento (2026-07-11): hallazgo negativo, NO desplegado

Entrenado (1 epoch, LoRA r=8, gradient_checkpointing activado tras fix de OOM) y
evaluado. **El modelo no converge a JSON usable en la mayoría de los casos.**

En el warm-up y en la muestra evaluada, el modelo genera un bloque de pensamiento
**verboso al estilo nativo de Gemma 4** ("Thinking Process:", pasos con encabezados en
negrita, sub-preguntas exploratorias del tipo "Is the claim about ACTIONS? Is it about
POSITION?...") en vez del checklist compacto que se le enseño por fine-tuning
("1. Quote Verification: Rejected because..."). Con `max_new_tokens=280` el modelo
agota el presupuesto **sin llegar al JSON** (280/280 tokens generados, `None` extraido).

**Diagnostico:** 1 epoch + LoRA rank=8 no bastan para que el patron de razonamiento
fine-tuneado domine sobre el prior nativo del modelo base para el modo `<|think|>`.
El modelo "sabe" razonar de forma extensa (asi fue entrenado originalmente) y esa
tendencia gana sobre los ~3,374 ejemplos de una sola pasada que le mostramos.

**Decision tomada:** no se despliega v0.2.2 de CLF. **CLF se queda en v0.2.1** (JSON
directo, maestro `gemini-3.5-flash`) como version de produccion — ver
`Notebooks/_colab/clf/v0.2.1/README.md` y la card real en
[`CarlosAGDev/ltv-lora-clf`](https://huggingface.co/CarlosAGDev/ltv-lora-clf) tag
`v0.2.1` (Accuracy 0.728, F1 macro 0.65).

**Caminos no explorados, si se retoma en el futuro:**
- Mas epochs (2-3) y/o LoRA rank mas alto (16-32) para dar mas "fuerza" al patron
  fine-tuneado sobre el prior nativo del modelo.
- `max_new_tokens` mucho mas generoso (600-700+) solo para confirmar si el modelo
  eventualmente converge a JSON dado suficiente espacio (no probado).
- Entrenar con una version mas corta/parafraseada de `task2_reasoning` (el checklist
  completo del maestro es largo; un resumen de 1-2 frases podria ser mas facil de
  aprender a reproducir de forma consistente).

Este hallazgo tambien aplica como advertencia para CW y QA v0.2.2 — sus `task1_reasoning`
y `task3_reasoning` son mas cortos que el checklist de 5 pasos de CLF, asi que podrian
converger mejor, pero **corre el warm-up de 1 ejemplo antes de comprometerte al eval
completo** (ver la celda de warm-up con diagnostico automatico).

---

## Que es esta versión

Primera versión del adaptador CLF que **recorre el checklist en un bloque de
pensamiento** antes de clasificar, usando el modo thinking de Gemma 4 y las trazas
del maestro `gemini-3.5-flash` (columna `task2_reasoning`).

Esta es la versión donde el razonamiento tiene la hipótesis más fuerte: las trazas del
maestro recorren explícitamente el checklist ("1. Quote: rejected because... 2. Position:
rejected because...") — exactamente el proceso que debería reducir la confusión
E/P vs Position (precision 0.12 en v0.2.0).

## Cadena de versiones

| Versión | Maestro | Formato del asistente |
|---|---|---|
| v0.2.0 | gemini-3.1-flash-lite | JSON directo |
| v0.2.1 | gemini-3.5-flash | JSON directo |
| **v0.2.2** | gemini-3.5-flash | **checklist verbalizado + JSON** |

## Formato de cada ejemplo de entrenamiento

```
system   : <|think|>
user     : clf.md (v2) + claim
assistant: <|channel>thought
           1. Quote Verification: Rejected because...
           2. Position Statement: Rejected because...
           ...
           <channel|>
           {"claim_type": "...", "confidence": ...}
```

## Cambios técnicos vs v0.2.1

- `MAX_SEQ_LEN` 384 → **640**
- SQL filtra `task2_reasoning IS NOT NULL`
- Evaluación: `max_new_tokens=280`, system prompt `<|think|>`, parseo descarta el
  bloque de pensamiento antes de extraer el JSON

## Requiere

- `muestra.sqlite` en Drive con el batch de `gemini-3.5-flash` (idealmente completo —
  con batch parcial las clases minoritarias quedan muy delgadas: Quote ~4, Causal ~13)
- `prompts/clf.md` v2 (sin cambios)

## Criterio de decisión post-entrenamiento

| Resultado | Decisión |
|---|---|
| Precision de Position sube claramente (>0.4) | El razonamiento funciona — v0.2.2 al pipeline |
| F1 macro mejora pero latencia 3-4x | Razonamiento condicional: solo claims donde el modelo directo duda |
| Sin mejora | El problema es de datos (pocas Position/Quote), no de proceso — esperar batch completo o anotación humana |
