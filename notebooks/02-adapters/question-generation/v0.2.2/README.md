# LoRA-QA v0.2.2 — entrenamiento con razonamiento

## Que es esta versión

Primera versión del adaptador QA que **planifica antes de generar**: en un bloque de
pensamiento decide cuántas y qué tipo de preguntas necesita el claim, usando las trazas
del maestro `gemini-3.5-flash` (columna `task3_reasoning`).

## Cadena de versiones

| Versión | Maestro | Formato del asistente |
|---|---|---|
| v0.2.0 | gemini-3.1-flash-lite | JSON directo |
| v0.2.1 | gemini-3.5-flash | JSON directo |
| **v0.2.2** | gemini-3.5-flash | **plan de preguntas + JSON** |

## Formato de cada ejemplo de entrenamiento

```
system   : <|think|>
user     : qa.md (v2) + claim + claim_type
assistant: <|channel>thought
           To verify this claim we need to... -> one Extractive; ...
           <channel|>
           {"questions": [{"question": "...", "answer_type": "..."}, ...]}
```

## Hipótesis específica de QA

El colapso de Boolean en v0.2.0 (31.4% ref → 3.9% generado) fue un conflicto
instrucción-vs-demostración. Con el plan verbalizado ("verify the quoted words ->
one Boolean"), el modelo tiene una razón explícita para elegir cada answer_type en
lugar de seguir la instrucción genérica del prompt. Se espera que la distribución
generada siga mejor a la referencia.

## Cambios técnicos vs v0.2.1

- `MAX_SEQ_LEN` 512 → **768**
- SQL filtra `task3_reasoning IS NOT NULL`
- Evaluación: `max_new_tokens=550` (pensamiento + JSON de hasta 4 preguntas), parseo
  descarta el bloque de pensamiento; las referencias se leen de `target_json` (el
  turno del asistente ya no es JSON puro)

## Advertencia de latencia

QA ya era el adaptador más lento (~27 s/claim en eval v0.2.0 con max_new_tokens=300).
Con pensamiento (550 tokens) la evaluación puede tardar 1.5-2x más. Considera evaluar
sobre una muestra del eval set si el tiempo es prohibitivo.

## Requiere

- `muestra.sqlite` en Drive con el batch de `gemini-3.5-flash` (idealmente completo)
- `prompts/qa.md` v2 (sin cambios; usa `{claim}` y `{claim_type}`)

## Criterio de decisión post-entrenamiento

| Resultado | Decisión |
|---|---|
| Boolean generado se acerca a la referencia y validez ≥90% | v0.2.2 al pipeline |
| Distribuciones mejoran pero validez JSON cae | Ajustar max_new_tokens/parseo antes de descartar |
| Sin mejora sobre v0.2.1 | JSON directo basta; razonamiento queda documentado como experimento |
