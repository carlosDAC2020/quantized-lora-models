# LoRA-CW v0.2.1

## Que cambia respecto a v0.2.0

v0.2.1 es la version re-anotada con el **segundo maestro** (`gemini-3.5-flash`) sobre el
mismo pool de 7,440 claims que ya anoto `gemini-3.1-flash-lite` para v0.2.0. Mismo repo
en Hugging Face (`CarlosAGDev/ltv-lora-cw`), nuevo tag `v0.2.1` encima de `v0.2.0`.

**Requiere haber corrido antes** `Notebooks/_datasets/03_anotacion_razonada_llm.ipynb`
para tener las anotaciones con `annotator_id='gemini-3.5-flash'` en la BD.

## Motivacion (problema concreto de v0.2.0)

v0.2.0 entreno con `gemini-3.1-flash-lite` + prompts v2, pero el recall de check-worthy
**cayo de 0.94 a 0.43** — el modelo perdio 277 de 488 claims check-worthy del eval, que
nunca llegan a CLF ni QA. Causa probable: el prompt v2 hizo al maestro mas selectivo, y
el adaptador lo imito en exceso.

v0.2.1 ataca esto re-anotando con un modelo frontera (`gemini-3.5-flash`, mucho mas capaz
que `flash-lite`) y midiendo el acuerdo inter-maestro: si el acuerdo es alto, las
discrepancias que quedan son los casos frontera y se pueden usar como filtro para
recuperar los claims que v0.2.0 rechazo.

## Diferencias tecnicas vs v0.2.0

| Aspecto | v0.2.0 | v0.2.1 |
|---|---|---|
| Maestro anotador | `gemini-3.1-flash-lite` | `gemini-3.5-flash` (frontera) |
| Reasoning en esquema | no | si (campo `reasoning` primero en cada tarea) |
| Tag HF | `v0.2.0` | `v0.2.1` |
| `annotator_id` en BD | `gemini-3.1-flash-lite` | `gemini-3.5-flash` |

El resto (modelo base, LoRA config, hiperparametros, prompt `cw.md`) es identico a v0.2.0
para que la comparativa entre tags sea limpia.

## Configuracion del notebook

La celda 10 lee dos env-vars:
- `ADAPTER_VERSION` (default `v0.2.1`)
- `ANNOTATOR_MODEL` (default `gemini-3.5-flash`)

Para correr v0.2.0 desde este mismo notebook:
```python
import os
os.environ["ADAPTER_VERSION"] = "v0.2.0"
os.environ["ANNOTATOR_MODEL"] = "gemini-3.1-flash-lite"
```
luego Run All desde la celda 10.

## Como correrlo

1. Confirmar que el pilot del notebook 03 dio acuerdo sustancial (kappa >0.6 ideal).
   Si kappa <0.4, NO escalar el batch v3 — los prompts v2 no producen anotaciones
   estables y entrenar sobre ellas amplificara ruido.
2. Si kappa >0.6, correr el batch completo en el notebook 03.
3. Subir el `muestra.sqlite` actualizado a Drive.
4. Copiar `prompts/cw.md` (sin cambios, el mismo v2).
5. Subir `cw_adapter.ipynb` v0.2.1 a Colab, Runtime > GPU > Run All.
6. La celda de deploy sube el adaptador al mismo repo HF con tag `v0.2.1`.

## Decision post-entrenamiento

| Metrica v0.2.0 | Decision |
| :--- | :--- |
| recall CW sube a >0.6 | v0.2.1 reemplaza a v0.2.0 como version recomendada |
| recall CW se queda en 0.4-0.6 | v0.2.1 como baseline secundario, abrir v0.3.0 con anotaciones humanas |
| recall CW empeora | conservar v0.2.0 como version recomendada, documentar v0.2.1 como experimento fallido |