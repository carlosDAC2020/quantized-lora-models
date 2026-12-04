# LoRA-CW v0.2.2 — entrenamiento con razonamiento

## Que es esta versión

Primera versión del adaptador CW que **razona antes de responder**, usando el modo
thinking de Gemma 4 y las trazas capturadas por el maestro `gemini-3.5-flash`
(columna `task1_reasoning` de `journalist_annotations`).

## Cadena de versiones

| Versión | Maestro | Formato del asistente |
|---|---|---|
| v0.2.0 | gemini-3.1-flash-lite | JSON directo |
| v0.2.1 | gemini-3.5-flash | JSON directo |
| **v0.2.2** | gemini-3.5-flash | **pensamiento + JSON** |

v0.2.1 vs v0.2.2 usan el mismo maestro y los mismos hiperparámetros — la comparación
entre ambos tags aísla exactamente el efecto del razonamiento.

## Formato de cada ejemplo de entrenamiento

```
system   : <|think|>
user     : cw.md (v2) + claim
assistant: <|channel>thought
           {task1_reasoning del maestro}
           <channel|>
           {"check_worthy": ..., "confidence": ..., "reason": "..."}
```

## Cambios técnicos vs v0.2.1

- `MAX_SEQ_LEN` 384 → **640** (el pensamiento agrega tokens)
- SQL filtra `task1_reasoning IS NOT NULL`
- Evaluación: `max_new_tokens=300`, system prompt `<|think|>`, y el parseo descarta
  el bloque de pensamiento (`raw.split("<channel|>")[-1]`) antes de extraer el JSON
- Los ejemplos guardan `target_json` aparte (el turno del asistente ya no es JSON puro)

## Requiere

- `muestra.sqlite` en Drive con el batch de `gemini-3.5-flash` (idealmente completo)
- `prompts/cw.md` v2 (el mismo de v0.2.0/v0.2.1 — sin cambios)

## Criterio de decisión post-entrenamiento

| Resultado | Decisión |
|---|---|
| v0.2.2 supera a v0.2.1 en recall/F1 con latencia aceptable | v0.2.2 al pipeline |
| Mejora marginal pero latencia 3-4x | v0.2.1 al pipeline; razonamiento solo para casos frontera |
| v0.2.2 no mejora | Confirma que el JSON directo basta para CW; documentar y cerrar |
