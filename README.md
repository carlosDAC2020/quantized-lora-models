# Quantized LoRA Models

Modelos cuantizados y adaptadores LoRA (QLoRA) sobre `google/gemma-4-E2B-it`, entrenados en Google Colab con una
NVIDIA L4 (24 GB), para tres decisiones del triaje de afirmaciones. Incluye la presentación que lo explica y los
notebooks con los que se construyó.

## Presentación

**"Especializar sin reentrenar: LoRA y modelos cuantizados"** (en español, unos 120 minutos).

- **Verla en línea: <https://carlosdac2020.github.io/quantized-lora-models/>**
- [`presentation/index.html`](presentation/index.html): también se puede descargar y abrir en el navegador; funciona sin internet.
  Teclas: ← → avanzar, P presentador, T tema, O vista general, F pantalla completa.
- [`presentation/README.md`](presentation/README.md): guion diapositiva por diapositiva.
- [`presentation/PLAN.md`](presentation/PLAN.md): estructura, fuentes y reglas de contenido.
- [`presentation/variant-no-paper-refs/`](presentation/variant-no-paper-refs/): variante sin referencias al borrador del paper.
- Para reconstruirla: `python build.py` dentro de `presentation/_fuente/`.

![Vista de todas las diapositivas](presentation/preview.png)

## Las tres tareas

| Tarea | Qué decide | Veredicto | Modelo |
|---|---|---|---|
| Check-worthiness (CW) | ¿Merece verificarse? | Se adopta el adaptador | [ltv-lora-cw](https://huggingface.co/CarlosAGDev/ltv-lora-cw) |
| Claim type (CLF) | ¿De qué tipo es? | Se adopta el adaptador | [ltv-lora-clf](https://huggingface.co/CarlosAGDev/ltv-lora-clf) |
| Question generation (QA) | ¿Qué hay que averiguar? | No se adopta: modelo base con prompt | — |

Los repositorios de los adaptadores en Hugging Face son privados por ahora: sin acceso, el enlace da error 404.

## Notebooks

| Carpeta | Contenido |
|---|---|
| [`01-quantization-and-qlora`](notebooks/01-quantization-and-qlora/) | Cuantización y LoRA en la práctica; primeros QLoRA con Gemma 4 E2B |
| [`02-adapters`](notebooks/02-adapters/) | Entrenamiento por versión (v0.1.0 a v1.0.0), publicación y prompting del modelo base en QA |
| [`03-datasets`](notebooks/03-datasets/) | EDA, muestreo sintético y anotación |
| [`04-evaluation`](notebooks/04-evaluation/) | Subida de adaptadores para la evaluación |
| [`05-factors`](notebooks/05-factors/) | Validación de los factores de dominio y suficiencia |
| [`06-early-prototypes`](notebooks/06-early-prototypes/) | Primeras versiones, como registro |
| [`07-references`](notebooks/07-references/) | Notebook externo de Hugging Face usado como referencia |

El detalle de cada archivo está en [`notebooks/README.md`](notebooks/README.md). Las versiones antiguas se conservan como
historial: no todas sus cifras siguen siendo válidas; las vigentes son las de la presentación.

## Datasets

Enlaces a los datos en Google Drive, con filas, fuente y licencia: [`datasets/README.md`](datasets/README.md).

## Datos y licencias

Las salidas de los notebooks contienen texto de datasets de terceros, sujeto a la licencia de cada uno: AVeriTeC
(CC BY-NC 4.0, solo uso no comercial), CheckThat! 2024 (CC BY-SA 4.0) y FEVER, entre otros. Las atribuciones están en
[`datasets/README.md`](datasets/README.md). El 2026-12-04 se comprobó por coincidencia de texto que el repositorio no
incluye filas de MultiCW ni de LESA, cuyas condiciones no permiten redistribuirlas.

El notebook de `notebooks/07-references/` es de terceros (Hugging Face) y conserva su autoría.
