# LoRA-CLF v0.2.1

## Que cambia respecto a v0.2.0

v0.2.1 es la version re-anotada con el **segundo maestro** (`gemini-3.5-flash`) sobre el
mismo pool de 7,440 claims que ya anoto `gemini-3.1-flash-lite` para v0.2.0. Mismo repo
en Hugging Face (`CarlosAGDev/ltv-lora-clf`), nuevo tag `v0.2.1` encima de `v0.2.0`.

**Requiere haber corrido antes** `Notebooks/_datasets/03_anotacion_razonada_llm.ipynb`
para tener las anotaciones con `annotator_id='gemini-3.5-flash'` en la BD.

## Motivacion (problema concreto de v0.2.0)

v0.2.0 mejoro F1 macro de 0.39 a 0.56, pero dejo un sintoma claro: **Position Statement
tiene precision 0.12** — el modelo predice Position 103 veces en total pero solo 16 son
reales. El adaptador usa Position como "cajon de sastre" cuando duda entre E/P y otras
clases (53 claims de Event/Property se clasificaron mal como Position). Raiz probable:
~110 ejemplos de Position en train (~2.5% del pool) y una frontera E/P vs Position
inherentemente ambigua para el maestro lite.

v0.2.1 ataca esto con:
1. Un maestro frontera (`gemini-3.5-flash`) que deberia distinguir mejor la actitud de
   la accion.
2. Las trazas de razonamiento capturan cuando el modelo duda entre E/P y Position, lo
   que permite filtrar o ponderar esos ejemplos en el entrenamiento.

## Diferencias tecnicas vs v0.2.0

| Aspecto | v0.2.0 | v0.2.1 |
|---|---|---|
| Maestro anotador | `gemini-3.1-flash-lite` | `gemini-3.5-flash` (frontera) |
| Reasoning en esquema | no | si (campo `reasoning` primero en cada tarea) |
| Tag HF | `v0.2.0` | `v0.2.1` |
| `annotator_id` en BD | `gemini-3.1-flash-lite` | `gemini-3.5-flash` |

El resto (modelo base, LoRA config, hiperparametros, prompt `clf.md` con checklist
ordenado) es identico a v0.2.0.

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
4. Subir `clf_adapter.ipynb` v0.2.1 a Colab, Runtime > GPU > Run All.
5. Deploy sube el adaptador al mismo repo HF con tag `v0.2.1`.

## Decision post-entrenamiento

| Metrica v0.2.0 | Decision |
| :--- | :--- |
| precision Position sube a >0.4 y F1 macro mejora | v0.2.1 reemplaza a v0.2.0 |
| Position sigue con precision <0.2 | frontera ambigua en el problema mismo; abrir v0.3.0 con anotacion humana |
| F1 macro mejora pero Position empeora | filtro de entrenamiento por acuerdo: descartar los ejemplos donde los dos maestros discrepan en E/P vs Position |