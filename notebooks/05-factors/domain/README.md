# Factor de Dominio (D) — validación en Colab

Prueba de la semana 3 (fase 2): el Factor D no es un adaptador entrenado, es un modelo fijo
(`google/embeddinggemma-300m`) más similitud coseno. Este notebook valida que esa similitud
separa correctamente evidencia relevante de evidencia irrelevante, antes de confiar en el
factor dentro del pipeline. Contexto completo en
`backlog/semana-03_07-13-sep/investigacion-fase-2.md`.

No entrena nada, así que corre rápido incluso sin GPU, pero se dejó en **Colab** (igual que CW y
CLF) en vez de Docker local — así se puede correr en paralelo a esos dos notebooks sin depender
de tu Docker local.

## Dónde sube este notebook en Drive

`ltv-LoRa-adapters/factores/dominio/01_validacion_embeddinggemma.ipynb`

**No** en `adapters/dominio/`: Dominio es uno de los tres factores del Score V (Inferencia,
Dominio, Confianza — I/D/C), no uno de los 6 adaptadores LoRA del framework. `factores/` es una
carpeta hermana de `adapters/`, `databases/` y `prompts/` en la raíz de `ltv-LoRa-adapters/`.

## Requiere en Google Drive (`ltv-LoRa-adapters/`)

- `databases/dominio/validacion_dominio_v1.jsonl` — 2,720 pares (1,360 positivos + 1,360
  negativos), generado localmente con `py data/datasets/preparar_dominio_validacion.py`. Ver
  `databases/dominio/README.md` para el detalle de cómo se construyó.

## Requisito bloqueante: licencia de EmbeddingGemma

`google/embeddinggemma-300m` es un modelo **gated**. Antes de correr este notebook:

1. Entra a https://huggingface.co/google/embeddinggemma-300m con la cuenta de tu `HF_TOKEN`.
2. Pulsa *Agree/Accept* para aceptar la licencia.

Sin este paso, la celda que carga el modelo falla con un error 403.

## Qué hace el notebook

1. Carga el conjunto de validación desde Drive: pares (sub-pregunta, evidencia) reales de
   AVeriTeC como positivos, y pares cruzados (pregunta de una afirmación + evidencia de otra)
   como negativos.
2. Calcula similitud coseno con EmbeddingGemma (con los prefijos de prompt exactos que exige
   su tarjeta de modelo: `"task: search result | query: ..."` y `"title: none | text: ..."`).
3. Mide la separación con AUC (no depende de elegir un umbral de antemano).
4. Repite la misma medición con `cross-encoder/ms-marco-MiniLM-L6-v2` como punto de
   comparación externo.

## Qué NO hace

No entrena nada. No toca los adaptadores LoRA. Es una validación puntual para decidir si el
Factor D, tal como lo especifica la propuesta, es confiable antes de integrarlo al agente de
recuperación de evidencia (mes de octubre, según el cronograma).
