# LoRA-CW v0.1.0 — Genesis

Primera version del adaptador **LoRA-CW** (check-worthiness) del LTV Framework.
Clasifica si una afirmacion vale la pena verificar periodísticamente — el primer filtro
de la Etapa 1 (Triage) del pipeline, el más barato antes de los más costosos
(clasificación, descomposición, recuperación de evidencia, inferencia).

## Qué hace `cw_genesis.ipynb`

Notebook autocontenido para Google Colab. En un solo archivo:

1. Monta tu Google Drive (`ltv-LoRa-adapters/`).
2. Construye el dataset de entrenamiento desde las anotaciones **sintéticas** (LLM,
   `gemini-3.1-flash-lite`) en `databases/muestra.sqlite`, usando el mismo prompt de
   `prompts/cw.md` que se usó para generarlas.
3. Entrena QLoRA sobre `google/gemma-4-E2B-it` (~5B parámetros, 4-bit, LoRA r=8/alpha=16) —
   la misma variante validada en `gemma_4_e2b_qlora_colab.ipynb` del proyecto.
4. Evalúa el adaptador entrenado (accuracy, F1, matriz de confusión).
5. (Opcional) Publica en Hugging Face Hub con el tag `v0.1.0`.

## Prerrequisitos en Google Drive

Antes de correr el notebook, tu carpeta `ltv-LoRa-adapters/` en Drive debe tener:

```
ltv-LoRa-adapters/
├── databases/muestra.sqlite
└── prompts/cw.md
```

Ambos ya están subidos (verificado).

## Cómo correrlo

1. Abre `cw_genesis.ipynb` con Google Colab (clic derecho → Abrir con → Google Colaboratory).
2. **Runtime > Change runtime type > GPU** (T4 alcanza para `gemma-4-E2B-it`, ~5B
   parámetros — ya se probó en `gemma_4_e2b_qlora_colab.ipynb`).
3. Configura el secret `HF_TOKEN` en Colab (ícono de llave, barra lateral) con un token de
   Hugging Face que ya tenga aceptada la licencia de `google/gemma-4-E2B-it`.
4. Run All. El adaptador entrenado queda guardado en
   `ltv-LoRa-adapters/adapters/cw/v0.1.0/outputs/` dentro de tu Drive — persiste aunque se
   desconecte la sesión de Colab.

## Si Colab no te da GPU

**Ojo:** el fallback local en Docker (`Notebooks/adapters/cw/01_dataset.ipynb` +
`02_train.ipynb`) **no es un equivalente exacto** para este notebook — `gemma-4-E2B-it`
está marcado `fits_6gb: "NO"` en `src/ltv/models.yaml`, no entra en tu RTX 3050 de 6 GB.
El fallback local entrena `gemma-3-1b` en su lugar (sí cabe, licencia ya aceptada) — mismo
pipeline de LoRA-CW, pero un adaptador entrenado sobre un modelo base distinto y más chico,
no la misma versión.

## Limitaciones conocidas (honestas)

- **Dataset es un snapshot.** El batch sintético llegó a 3,008 de 7,440 claims posibles
  cuando se subió `muestra.sqlite` a Drive. Si retomas el batch, vuelve a subir el archivo
  actualizado y re-corre para una v0.2.0 con más datos.
- **La evaluación es contra el mismo modelo que generó las etiquetas** (`gemini-3.1-flash-lite`),
  no contra anotación humana real. Mide qué tan bien el adaptador aprendió a imitar a su
  maestro sintético, no calidad absoluta. El split `eval_adaptadores` (reservado, nunca
  tocado en este notebook) es donde debería correrse la evaluación real una vez exista
  anotación humana o sintética sobre esa porción.
- **`HF_REPO` y `hf_org`** siguen como placeholder — cámbialos por tu usuario/org real de
  Hugging Face antes del paso de publicación (Sección 11 del notebook).

## Resultados reales (v0.1.0 — entrenado 2026-06-26)

- **GPU:** NVIDIA L4, 23.7 GB VRAM, bf16 nativo
- **Dataset:** 3,008 claims → 2,707 train / 301 eval
- **Entrenamiento:** 170 pasos, 1 epoch, ~15 min
- **Train loss:** 0.1855 | **Val loss:** 0.1950 | **Mean Token Accuracy:** 96.0%

| Metrica generativa | Valor |
|---|---|
| Accuracy global | 0.565 |
| F1 (check_worthy=True) | 0.643 |
| Recall check_worthy=True | 0.94 (solo 7 FN) |
| Precision check_worthy=True | 0.49 (124 FP) |

El modelo tiene sesgo positivo: captura el 94% de los positivos reales pero genera
falsos positivos sobre negativos (recall=0.30 para la clase False). Esperado en v0.1
con dataset sintetico de un unico maestro y 1 epoch. Para v0.2: completar el batch
sintetico (7,440 total), usar class weights.

**Repositorio HF:** `CarlosAGDev/ltv-lora-cw` (tag `v0.1.0`)

## Cambios del usuario que funcionaron en Colab (L4)

Respecto al notebook original generado, el usuario ajusto:
- `attn_implementation="sdpa"` (entrenamiento) → mas rapido sin instalar Flash Attention
- `per_device_train_batch_size=4` (original: 1) → aprovecha los 23.7 GB de la L4
- `per_device_eval_batch_size=2` → agregado
- `gradient_checkpointing=False` → VRAM suficiente, maxima velocidad
- `packing=False` → evita contaminacion cruzada con SDPA
- Deteccion dinamica `max_length` vs `max_seq_length` → compatibilidad con versiones TRL
- Loop de eval con `tqdm` y metricas en tiempo real (Acc, F1, Velocidad)

Estos ajustes estan incorporados en `clf_genesis.ipynb` y siguientes.

## Siguiente en el pipeline

`clf_genesis.ipynb` (LoRA-CLF) y `qa_genesis.ipynb` (LoRA-QA), mismo patron, en sus
respectivas carpetas `adapters/clf/` y `adapters/qa/`.
