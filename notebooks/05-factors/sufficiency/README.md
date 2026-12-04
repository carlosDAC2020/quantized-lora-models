# Factor de Suficiencia — validación zero-shot en Colab

Este directorio contiene una prueba de modelos fijos; no entrena un adaptador LoRA. Su ubicación
replica `Notebooks/factores/dominio/`.

## Notebook

`01_validacion_embeddinggemma_qa.ipynb` compara sobre los mismos pares:

1. EmbeddingGemma con `task: search result | query:` — señal de recuperación usada por Dominio.
2. EmbeddingGemma con `task: question answering | query:` — candidato de answerability para S.
3. DeBERTa-MNLI con una hipótesis metalingüística fija — baseline exploratorio opcional.

El notebook deriva cada umbral exclusivamente en train, lo congela y evalúa dev. Reporta AUC y
PR-AUC por tipo de negativo, métricas en el umbral, bootstrap agrupado por claim y la diferencia
pareada QA menos retrieval en negativos difíciles.

## Ubicación en Drive

```text
MyDrive/ltv-LoRa-adapters/factores/suficiencia/01_validacion_embeddinggemma_qa.ipynb
```

Datos requeridos:

```text
MyDrive/ltv-LoRa-adapters/databases/suf/
```

Antes de ejecutar hay que aceptar la licencia en
<https://huggingface.co/google/embeddinggemma-300m> con la misma cuenta del `HF_TOKEN` guardado en
los secretos de Colab. El token se lee con `google.colab.userdata`; no se imprime ni se guarda en el
notebook.

## Criterio de interpretación

- Si el IC bootstrap de `AUC_QA - AUC_retrieval` en negativos difíciles queda por encima de cero,
  el prefijo QA aporta señal distinta de D.
- Si el intervalo incluye cero, el resultado es inconcluso.
- Si queda por debajo de cero, QA no mejora retrieval en este corpus.

Aunque QA mejore, la decisión claim-level debe seguir validándose contra los 410 casos
`all-Unanswerable` y los 317 NEI; answerability no equivale por sí sola a suficiencia del claim.
