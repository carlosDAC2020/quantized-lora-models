# LoRA-CLF v0.1.0 — Genesis

Primera version del adaptador **LoRA-CLF** (clasificacion del tipo de afirmacion) del LTV Framework.
Clasifica las afirmaciones check-worthy en 5 categorias canonicas AVeriTeC — el segundo paso
del pipeline de Triage, despues de LoRA-CW.

## Que hace `clf_genesis.ipynb`

Notebook autocontenido para Google Colab. En un solo archivo:

1. Monta tu Google Drive (`ltv-LoRa-adapters/`).
2. Construye el dataset desde las anotaciones **sinteticas** (`gemini-3.1-flash-lite`) en
   `databases/muestra.sqlite`. Solo claims con `task1_check_worthy=True` y tipo anotado
   (`task2_claim_type IS NOT NULL`) — subconjunto del pool CW (~1,200 de los 3,008).
3. Entrena QLoRA sobre `google/gemma-4-E2B-it` (~5B, 4-bit, LoRA r=8/alpha=16).
4. Evalua con accuracy, F1 weighted y matriz de confusion 5x5.
5. (Opcional) Publica en Hugging Face Hub con el tag `v0.1.0`.

## Categorias

| Etiqueta canonica AVeriTeC | Descripcion |
|---|---|
| Event/Property Claim | Algo ocurrio o existe |
| Numerical Claim | Estadisticas o cantidades |
| Causal Claim | Relacion causa-efecto |
| Quote Verification | Cita textual atribuida |
| Position Statement | Opinion de un actor publico |

## Prerequisitos en Google Drive

Antes de correr el notebook, tu carpeta `ltv-LoRa-adapters/` en Drive debe tener:

```
ltv-LoRa-adapters/
├── databases/muestra.sqlite
└── prompts/clf.md
```

## Como correrlo

1. Abre `clf_genesis.ipynb` con Google Colab.
2. **Runtime > Change runtime type > GPU** (T4 alcanza para `gemma-4-E2B-it`).
3. Configura el secret `HF_TOKEN` en Colab con un token que tenga aceptada la licencia
   de `google/gemma-4-E2B-it`.
4. Run All. El adaptador queda en `ltv-LoRa-adapters/adapters/clf/v0.1.0/outputs/` en Drive.

## Hiperparametros (mismos que CW v0.1.0)

- `per_device_train_batch_size=4`, `per_device_eval_batch_size=2`
- `gradient_checkpointing=False` (L4 tiene VRAM suficiente)
- `attn_implementation="sdpa"` (entrenamiento), `"eager"` (evaluacion)
- `packing=False` (evita contaminacion cruzada con SDPA)
- Deteccion dinamica de `max_length` vs `max_seq_length` segun version de TRL

## Resultados reales (v0.1.0)

Corrido en **NVIDIA L4** (23.7 GB VRAM). Pool: 1,200 claims → 1,080 train / 120 eval (split 90/10 aleatorio).
Evaluacion: 120/120 ejemplos, 0 fallos de formato JSON, **6m 23s** (~3.20 s/ejemplo).

### Metricas globales

| Metrica | Valor |
|---|---|
| **Accuracy** | **0.967** |
| **F1 (weighted)** | **0.979** |
| F1 (macro) | 0.39 |
| Velocidad de inferencia | ~3.20 s/ejemplo |

### Reporte por clase

| Clase | Precision | Recall | F1 | Soporte |
|---|---|---|---|---|
| Event/Property Claim | 0.99 | 0.97 | 0.98 | 96 |
| Numerical Claim | 1.00 | 0.96 | 0.98 | 24 |
| Causal Claim | — | — | — | **0** |
| Quote Verification | — | — | — | **0** |
| Position Statement | — | — | — | **0** |

### Matriz de confusion

```
              Ev/Prop  Numerical  Causal  Quote  Position
  Ev/Prop          93          0       3      0         0
  Numerical         1         23       0      0         0
  Causal            0          0       0      0         0
  Quote             0          0       0      0         0
  Position          0          0       0      0         0
```

Los 3 errores de Event/Property fueron predichos como Causal Claim. El modelo nunca
predijo Quote Verification ni Position Statement (las clases ausentes del eval set).

## Limitaciones conocidas

- **3 de 5 clases sin soporte en eval.** El split 90/10 aleatorio sobre un pool dominado
  por Event/Property (81%) y Numerical (17%) deja Causal, Quote y Position con 0 ejemplos
  en eval. Las metricas globales (0.967/0.979) reflejan calidad en las 2 clases presentes,
  no cobertura completa. Para v0.2.0: split estratificado por clase.
- **Evaluacion contra el maestro sintetico.** La "verdad" es `gemini-3.1-flash-lite`, no
  anotacion humana. Mide consistencia del adaptador con su maestro, no calidad absoluta.
- **Dataset es un subconjunto.** Solo los ~1,200 claims check-worthy del batch sintetico
  de 3,008. Si el batch avanza, re-sube `muestra.sqlite` y re-corre para v0.2.0.

## Siguiente en el pipeline

Con CW y CLF completados, el tercer adaptador de Triage es `qa_genesis.ipynb` (LoRA-QA), en
`adapters/qa/v0.1.0/`.
