# LoRA-QA v0.1.0 — Genesis

Primera version del adaptador **LoRA-QA** (generador de sub-preguntas de verificacion)
del LTV Framework. Genera 2-4 preguntas atomicas y auto-contenidas para verificar una
afirmacion check-worthy — el tercer paso del pipeline de Triage, despues de LoRA-CW
y LoRA-CLF.

## Que hace `qa_genesis.ipynb`

Notebook autocontenido para Google Colab. En un solo archivo:

1. Monta tu Google Drive (`ltv-LoRa-adapters/`).
2. Carga el pool QA desde `databases/muestra.sqlite` (tabla `sub_questions`, que contiene
   las sub-preguntas de cada anotacion por separado). Solo claims con `task1_check_worthy=True`,
   `task2_claim_type` anotado y `task3_n_questions > 0`.
3. **Aplica balanceo:** capea Event/Property Claim a 500 (de 973 disponibles) para
   reducir dominancia del 81% al 69%. Split estratificado por claim_type (15% eval).
4. Entrena QLoRA sobre `google/gemma-4-E2B-it` (~5B, 4-bit, LoRA r=8/alpha=16).
5. Evalua con metricas generativas: % JSON valido, distribucion de n_questions,
   distribucion de answer_type, y desglose de validez por claim_type.
6. (Opcional) Publica en Hugging Face Hub con el tag `v0.1.0`.

## Distribucion del dataset (antes del balanceo)

| Claim type | Claims | % |
|---|---|---|
| Event/Property Claim | 973 | 81.1% |
| Numerical Claim | 207 | 17.2% |
| Causal Claim | 12 | 1.0% |
| Position Statement | 8 | 0.7% |
| **Quote Verification** | **0** | **0%** |
| **Total** | **1,200** | |

**Sub-preguntas:** 3,526 en total. answer_type: Extractive 43%, Boolean 42%, Abstractive 15%.
La mayoria de claims tiene 3 sub-preguntas (85%).

## Estrategia de balanceo

- **Cap Event/Property a 500:** reduce su peso del 81% al 69% sin descartar las clases raras.
- **Split estratificado (test_size=0.15):** garantiza que Causal y Position aparezcan en
  el eval set. Mayor fraction de eval que CW/CLF para cubrir clases minoritarias.
- **Pool final real (Colab):** 727 claims → 617 train / 110 eval.

### Distribucion del pool balanceado (confirmada en Colab)

| Claim type | Claims | % |
|---|---|---|
| Event/Property Claim | 500 (cap) | 68.8% |
| Numerical Claim | 207 | 28.5% |
| Causal Claim | 12 | 1.7% |
| Position Statement | 8 | 1.1% |
| **Total** | **727** | |

### Distribucion del eval set

| Claim type | Eval |
|---|---|
| Event/Property Claim | 76 |
| Numerical Claim | 31 |
| Causal Claim | 2 |
| Position Statement | 1 |
| **Total** | **110** |

## Prerequisitos en Google Drive

```
ltv-LoRa-adapters/
├── databases/muestra.sqlite
└── prompts/qa.md
```

## Como correrlo

1. Abre `qa_genesis.ipynb` con Google Colab.
2. **Runtime > Change runtime type > GPU** (T4 alcanza).
3. Configura el secret `HF_TOKEN` con un token que tenga aceptada la licencia de
   `google/gemma-4-E2B-it`.
4. Run All.

## Resultados reales (v0.1.0)

Corrido en **NVIDIA L4** (23.7 GB VRAM). Pool balanceado: 727 claims → 617 train / 110 eval.
Evaluacion: 110/110 ejemplos, **32m 6s** (~17.5 s/ejemplo).

### Validez del esquema de salida

| Metrica | Valor |
|---|---|
| **JSON valido + schema OK** | **110/110 (100%)** |
| Fallos de parseo/schema | 0 |

### Validez por claim_type

| Claim type | Validos / Total | % |
|---|---|---|
| Event/Property Claim | 76/76 | 100% |
| Numerical Claim | 31/31 | 100% |
| Causal Claim | 2/2 | 100% |
| Position Statement | 1/1 | 100% |

### Distribucion de n_questions (Referencia vs Generado)

| n preguntas | Referencia | Generado |
|---|---|---|
| 2 | 14 | 2 |
| 3 | 92 | **107** |
| 4 | 4 | 1 |

El modelo prefiere generar exactamente 3 preguntas en el 97% de los casos (referencia: 84%).

### Distribucion de answer_type (Referencia vs Generado)

| answer_type | Ref | Ref % | Gen | Gen % |
|---|---|---|---|---|
| Boolean | 130 | 40.6% | 127 | 38.6% |
| Extractive | 146 | 45.6% | **171** | **52.0%** |
| Abstractive | 44 | 13.8% | 31 | 9.4% |

Leve sesgo hacia Extractive (+6%) y menor generacion de Abstractive (-4%) respecto a la referencia.

## Diferencias respecto a CW/CLF

- **Tarea generativa:** la salida es un JSON con lista de sub-preguntas, no una clase.
  Las metricas de evaluacion son distintas (% valido, distribucion de n_questions y
  answer_type, desglose por claim_type).
- **Schema mas complejo:** `Task3SubQuestions` (lista de `SubQuestion` con `question` +
  `answer_type`). Las sub-preguntas vienen de la tabla `sub_questions`, no de un campo
  JSON en `journalist_annotations`.
- **max_new_tokens=300** (mayor que CLF=60, porque la salida incluye 2-4 preguntas completas).
- **MAX_SEQ_LEN=512** (mayor que CW/CLF=384).
- **scikit-learn** necesario para el split estratificado.
- El prompt `qa.md` usa **dos** placeholders: `{claim}` y `{claim_type}` — el tipo de
  afirmacion se pasa al modelo como contexto para guiar la generacion.

## Limitaciones conocidas (v0.1)

- **Quote Verification ausente:** 0 ejemplos sinteticos disponibles. El modelo no ha
  aprendido a generar preguntas para citas textuales. Se espera que el batch sintetico
  completo (7,440 claims) incluya algunos.
- **Causal y Position muy escasos (12 y 8 claims):** los resultados 100% para estos tipos
  son prometedores pero no estadisticamente robustos con 2 y 1 ejemplos de eval respectivamente.
- **Preferencia por 3 preguntas:** el modelo genera 3 preguntas en 97% de los casos
  (referencia: 84%), colapsando los extremos.
- **Evaluacion contra maestro sintetico:** la referencia es `gemini-3.1-flash-lite`,
  no evaluacion humana real.

## Siguiente en el pipeline

Con CW, CLF y QA completados, los 3 adaptadores de Triage (Fase 1) estan listos.
El siguiente bloque es **Fase 2** — adaptadores de Inferencia: SUF, CONF, WGT.
