# LoRA-QA v0.2.1

## Que cambia respecto a v0.2.0

v0.2.1 es la version re-anotada con el **segundo maestro** (`gemini-3.5-flash`) sobre el
mismo pool de 7,440 claims que ya anoto `gemini-3.1-flash-lite` para v0.2.0. Mismo repo
en Hugging Face (`CarlosAGDev/ltv-lora-qa`), nuevo tag `v0.2.1` encima de `v0.2.0`.

**Requiere haber corrido antes** `Notebooks/_datasets/03_anotacion_razonada_llm.ipynb`
para tener las anotaciones con `annotator_id='gemini-3.5-flash'` en la BD.

## Motivacion (problema concreto de v0.2.0)

El colapso mas diagnosticable de v0.2.0 fue **Boolean: 31.4% de la referencia, 3.9% del
generado**. El prompt v2 de `qa.md` instruye "use Boolean sparingly", pero el maestro
sintetico uso Boolean el 31% de las veces — y el adaptador de 2B se anclo a la
instruccion literal en lugar de imitar la conducta del maestro. Es un caso clasico de
conflicto instruccion-vs-demostracion.

v0.2.1 ataca esto directamente: las trazas de razonamiento del maestro frontera deberian
hacer explicito cuando elige Boolean a proposito, lo que permite reescribir el prompt de
entrenamiento para alinear la instruccion con la demostracion (o quitar la guia
cuantitativa del prompt de entrenamiento y dejar que los ejemplos hablen).

## Diferencias tecnicas vs v0.2.0

| Aspecto | v0.2.0 | v0.2.1 |
|---|---|---|
| Maestro anotador | `gemini-3.1-flash-lite` | `gemini-3.5-flash` (frontera) |
| Reasoning en esquema | no | si (campo `reasoning` primero en cada tarea) |
| Tag HF | `v0.2.0` | `v0.2.1` |
| `annotator_id` en BD | `gemini-3.1-flash-lite` | `gemini-3.5-flash` |

El resto (modelo base, LoRA config, hiperparametros, prompt `qa.md`) es identico a v0.2.0
en esta primera pasada. **Si el kappa y la inspeccion de trazas indican que conviene
revisar el prompt, ese cambio va a v0.2.2** — no a v0.2.1, para mantener una comparativa
limpia contra v0.2.0 que solo difiere en maestro anotador.

## Configuracion del notebook

Celda 10 lee env-vars: `ADAPTER_VERSION` (default `v0.2.1`) y `ANNOTATOR_MODEL`
(default `gemini-3.5-flash`). Para correr v0.2.0 desde este mismo notebook:
```python
import os
os.environ["ADAPTER_VERSION"] = "v0.2.0"
os.environ["ANNOTATOR_MODEL"] = "gemini-3.1-flash-lite"
```

## Como correrlo

1. Confirmar kappa >0.6 en el pilot del notebook 03 antes de escalar.
2. Correr batch completo v3 si el pilot lo avala.
3. Subir `muestra.sqlite` actualizado a Drive.
4. Subir `qa_adapter.ipynb` v0.2.1 a Colab, Runtime > GPU > Run All.
5. Deploy sube el adaptador al mismo repo HF con tag `v0.2.1`.

## Decision post-entrenamiento

| Metrica v0.2.0 | Decision |
| :--- | :--- |
| Boolean generado sube a >15% sin perder validez JSON | v0.2.1 reemplaza a v0.2.0 |
| Boolean sigue colapsado pese al maestro frontera | confirmar hipotesis del conflicto instruccion-demostracion; v0.2.2 con prompt reescrito, NO mas maestro |
| Boolean sube pero validez JSON cae a <85% | trade-off inaceptable; conservar v0.2.0 |