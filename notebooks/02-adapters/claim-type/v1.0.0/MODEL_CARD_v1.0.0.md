---
base_model: google/gemma-4-E2B-it
library_name: peft
license: cc-by-nc-4.0
language:
- en
pipeline_tag: text-generation
datasets:
- CarlosAGDev/ltv-averitec-claim-types
tags:
- lora
- qlora
- gemma
- ltv
- fact-checking
- claim-classification
- multi-label
---

# CarlosAGDev/ltv-lora-clf

**LoRA-CLF v1.0.0**: dice de qué tipo(s) de verificación es una afirmación.

*English summary: a LoRA adapter for Gemma 4 E2B-it that classifies a claim into one or more of the 5 AVeriTeC claim types (event/property, numerical, causal, quote, position). Multi-label, English only.*

## En una frase

Un adaptador LoRA de 38 MB que, montado sobre `google/gemma-4-E2B-it`, lee una afirmación en inglés y
devuelve un JSON con cuáles de los 5 tipos canónicos de AVeriTeC aplican (evento o propiedad, cifra,
causa, cita, postura). Es el **segundo paso del triaje** del LTV Framework, justo después de decidir si
vale la pena verificar la afirmación.

## ¿Qué es un adaptador LoRA?

Un modelo de lenguaje como Gemma tiene miles de millones de parámetros, y reentrenarlo entero para cada
tarea es caro. LoRA (*low-rank adaptation*) deja el modelo congelado y entrena encima unas matrices
pequeñas (aquí de rango 8, 38 MB) que le ajustan el comportamiento para **una tarea concreta**. En la
práctica:

- **No es un modelo completo.** Hace falta el modelo base; el adaptador se monta encima.
- **Se puede apagar.** Sin el adaptador el modelo vuelve a ser el original. Así se midió su aporte: el
  mismo modelo, con y sin adaptador.
- **Es liviano**, así que cada tarea del framework tiene el suyo.

## ¿Para qué sirve?

El LTV Framework verifica afirmaciones de forma automática: busca evidencia en la web y calcula un índice
de veracidad. Antes de buscar hay que decidir **qué comprobar**, y eso depende del tipo de afirmación:

| Tipo | Qué hay que verificar | Ejemplo real del conjunto de datos |
| :--- | :--- | :--- |
| `Event/Property Claim` | Que ocurrió un evento o que algo tiene cierta propiedad (no numérica). | *In a letter to Steve Jobs, Sean Connery refused to appear in an apple commercial.* |
| `Numerical Claim` | Una cifra, una comparación o una tendencia numérica. | *India's imports from China increased by 27% during the period April-August 2020.* |
| `Causal Claim` | Si una cosa causó o provocó otra. | *Wearing face masks can cause infections from bacteria such as staphylococcus.* |
| `Quote Verification` | Si esa persona dijo o escribió realmente esas palabras. | *Joe Biden said 'If Your 8-Year-Old Child Says They Want To Be Transgender, They Have A Right To Transition'.* |
| `Position Statement` | Si una figura u organización sostiene, sostuvo o cambió una postura. | *McDonald's Azerbaijan's official account was promoting the military taking of Nagorno-Karabakh.* |

_Los ejemplos son afirmaciones de AVeriTeC con su etiqueta humana; aquí no se afirma que sean verdaderas ni
falsas._

Saber el tipo importa porque **orienta lo que viene después**: el siguiente adaptador del triaje
(LoRA-QA) genera las sub-preguntas que hay que investigar según los tipos de la afirmación (una cifra pide
comprobar periodo, unidad y comparación; una cita, quién la dijo y con qué palabras) y, según el diseño del
framework, el tipo también calibra cuánto pesa cada clase de evidencia al calcular el veredicto.

## Dónde encaja

```text
 afirmación (texto en inglés)
        │
        ▼
 ┌─────────────────────────────┐
 │ LoRA-CW   ¿vale la pena     │   FASE 1 · TRIAJE
 │           verificarla?      │
 └──────────────┬──────────────┘
                │ sí
                ▼
 ┌─────────────────────────────┐
 │ LoRA-CLF  ¿de qué tipo(s)   │ ◄── ESTE ADAPTADOR
 │           es?               │
 └──────────────┬──────────────┘
                │  {"claim_types": ["Numerical Claim", ...]}
                ▼
 ┌─────────────────────────────┐
 │ LoRA-QA   ¿qué sub-preguntas│
 │           hay que investigar│
 └──────────────┬──────────────┘
                ▼
   FASE 2 · búsqueda de evidencia ──► FASE 3 · inferencia y veredicto
```

Este repositorio contiene **solo** el adaptador de clasificación; los otros eslabones tienen sus propios
repositorios (`ltv-lora-cw`, `ltv-lora-qa`).

## Cómo decide: varios tipos a la vez

Los tipos **no son excluyentes**: una afirmación puede exigir más de una verificación al mismo tiempo. En
AVeriTeC, el 80.8% de las afirmaciones tiene un solo tipo, el 18.7% tiene dos y el 0.4% tiene tres
(n = 3,568). Por eso la salida es una **lista**, y por eso este adaptador es multi-etiqueta (las versiones
anteriores forzaban elegir uno). `Event/Property Claim` es la categoría por defecto cuando ninguna otra
aplica.

Ilustración de la lógica (el modelo no escribe este razonamiento: responde directamente el JSON):

```text
 "The US saw the best carbon emission numbers in 35 years under
  President Donald Trump's administration."
   │
   ├─ ¿hay una cifra o comparación numérica que verificar? ── sí ─► Numerical Claim
   ├─ ¿hay un evento o propiedad que comprobar? ───────────── sí ─► Event/Property Claim
   ├─ ¿se dice que algo causó otra cosa? ──────────────────── no
   ├─ ¿hay una cita textual atribuida a alguien? ──────────── no
   └─ ¿se atribuye una postura a alguien? ─────────────────── no
   │
   ▼
 {"claim_types": ["Event/Property Claim", "Numerical Claim"]}
```

## Qué recibe y qué devuelve

- **Entrada:** una afirmación en inglés insertada en el prompt de entrenamiento (más abajo), con la
  plantilla de chat de Gemma.
- **Salida:** un JSON `{"claim_types": [...]}` con al menos un tipo, escritos exactamente como en la tabla
  anterior y en ese mismo orden.
- En la evaluación el adaptador **nunca produjo un JSON roto** (0 de 491); el modelo base sí:
  77 de 491.

## Qué NO hace

- No decide si la afirmación es **verdadera** ni da un veredicto.
- No decide si **vale la pena verificarla** (eso lo hace LoRA-CW antes).
- No genera preguntas, no busca evidencia ni evalúa fuentes.
- No devuelve una confianza ni una probabilidad por tipo.
- Solo conoce las 5 categorías de AVeriTeC y solo funciona en inglés.

## Resultados (eval: AVeriTeC dev, n=491)

Comparación contra **el mismo modelo con el adaptador desactivado** (mismo prompt, misma decodificación).

| Métrica | Base | Adaptador | Delta |
| :--- | ---: | ---: | ---: |
| F1 macro | 0.520 | 0.588 | +0.068 |
| F1 micro | 0.637 | 0.754 | +0.117 |
| Exact match | 0.356 | 0.609 | +0.253 |
| Jaccard | 0.542 | 0.731 | +0.190 |
| Hamming loss (menor = mejor) | 0.183 | 0.119 | -0.064 |
| Predicciones vacías | 15.7% | 0.0% | |
| Tipos por afirmación (reales: 1.16) | 1.36 | 1.26 | |
| Fallos de formato JSON | 77 | 0 | |

IC95% bootstrap de la mejora en F1 macro: **[+0.026, +0.111]**. No incluye 0.

Por clase (precisión / recall / F1):

| Tipo | n | Base | Adaptador | Delta F1 |
| :--- | ---: | :---: | :---: | ---: |
| Event/Property Claim | 307 | 0.73/0.78/0.75 | 0.73/0.96/0.83 | +0.08 |
| Numerical Claim | 110 | 0.68/0.78/0.73 | 0.79/0.83/0.81 | +0.08 |
| Causal Claim | 54 | 0.30/0.54/0.38 | 0.42/0.35/0.38 | +0.00 |
| Quote Verification | 69 | 0.68/0.39/0.50 | 0.83/0.55/0.66 | +0.17 |
| Position Statement | 29 | 0.17/0.45/0.25 | 0.50/0.17/0.26 | +0.01 |

**Gate de aceptación: PASA** (F1 macro mayor que el base, F1 micro no menor, y ninguna clase pierde más
de 0.10 de F1).

### Cómo leer estas cifras

- **F1 macro:** se calcula el F1 de cada tipo y se promedian **sin ponderar**: un tipo raro pesa igual que
  uno frecuente. Es la cifra más exigente porque no deja esconder un tipo malo detrás de uno bueno.
- **Exact match:** porcentaje de afirmaciones en las que el conjunto de tipos predicho es *idéntico* al
  humano.
- **Jaccard:** cuánto se solapan, en promedio, el conjunto predicho y el real (1 = idénticos).
- **Hamming loss:** fracción de pares (afirmación, tipo) mal marcados. Menor es mejor.
- **Precisión / recall:** de lo que el modelo marca, cuánto es correcto / de lo que debía marcar, cuánto
  encontró.

### Cómo se llegó a esta versión

| Corrida | Configuración | F1 macro | Gate |
| :--- | :--- | ---: | :--- |
| 1 | semilla 42, sin sobremuestreo | 0.532 | No pasa (`Position Statement` colapsa) |
| 2 | semilla 7, sin sobremuestreo | 0.503 | No pasa (`Causal Claim` y `Position Statement` colapsan) |
| 3 | semilla 42, con sobremuestreo | 0.545 | Pasa, pero el IC95% [-0.028, +0.074] incluye 0 |
| 4 (**esta**) | semilla 7, con sobremuestreo | 0.588 | Pasa, IC95% [+0.026, +0.111] |

Se publica la corrida 4: la 3 pasó por poco y se repitió con otra semilla antes de aceptarla.

## Detalles del entrenamiento

| Parámetro | Valor |
| :--- | :--- |
| Modelo base | `google/gemma-4-E2B-it` (QLoRA 4-bit NF4) |
| LoRA | r=8, alpha=16, dropout 0.05, all-linear |
| Épocas / LR | 1 / 2e-4 (scheduler constante) |
| Batch / Grad accum | 4 / 4 |
| Semilla | 7 |
| Sobremuestreo | activado: `Causal Claim`, `Quote Verification` y `Position Statement` hasta 400 claims |
| `MAX_SEQ_LEN` | 832 (el ejemplo más largo mide 713 tokens; el entrenamiento falla si alguno llega al límite) |
| SHA-1 de los pesos | `8fe916935c96860f32efc1404ea6cb06b6afb1e5` |

**Datos:** AVeriTeC (Schlichtkrull et al., 2023). Entrenamiento: split oficial `train`, 2,992 claims con
etiquetas humanas (duplicados fusionados con la unión de sus etiquetas, sin fuga hacia el eval).
Evaluación: split oficial `dev`, 491 claims, nunca usado para entrenar. Los datos están publicados en
[`CarlosAGDev/ltv-averitec-claim-types`](https://huggingface.co/datasets/CarlosAGDev/ltv-averitec-claim-types) (misma versión).

## Cómo usarlo

El adaptador se entrenó con **este prompt exacto** (SHA-1 `bee924da22eccbbf24ee19789ed361d2692ab2f7`); con otro prompt no hay
garantía. Decodificación voraz, `max_new_tokens=60`. El tokenizer incluido trae la plantilla de chat usada.

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("google/gemma-4-E2B-it", device_map="auto")
model = PeftModel.from_pretrained(base, "CarlosAGDev/ltv-lora-clf", revision="v1.0.0")
tok = AutoTokenizer.from_pretrained("CarlosAGDev/ltv-lora-clf", revision="v1.0.0")
```

<details><summary>Prompt de entrenamiento (reemplazar <code>{claim}</code> por la afirmación)</summary>

```text
You are a fact-checking editor classifying a claim that has already been identified as
check-worthy. The types you assign determine which sub-questions get generated next and
how evidence will later be weighted during verification.

CLAIM:
"{claim}"

Assign ALL of the 5 canonical AVeriTeC claim types that apply to this claim. The types are
NOT mutually exclusive: a single claim often requires more than one kind of verification
at the same time, and in that case you must list every type that applies. Always assign
at least one type. Do not add a type just because a word or a number appears incidentally:
a type applies only if verifying the claim actually requires that kind of check.

Event/Property Claim: verifying the claim requires checking a narrative about a particular
event or series of events, or a non-numerical property of a person, place, or thing (e.g.
a person attending a particular university, an organization existing, an incident
occurring).

Numerical Claim: verifying the claim requires checking a numerical fact, a comparison
between numerical facts, or a numerical trend or correlation (e.g. "unemployment fell by
14% in 2019"). A number that appears incidentally does not make a claim numerical; the
number must be something to verify.

Causal Claim: verifying the claim requires checking whether one thing caused, led to, or
is responsible for another (look for markers like "because", "caused", "due to", "led
to", "thanks to", "as a result of"). Some properties are causal relationships, e.g. "the
prime minister never flies, because he has a fear of airplanes": such a claim is both an
Event/Property Claim and a Causal Claim.

Quote Verification: a verbatim or direct quote figures in the claim itself, and verifying
the claim requires checking whether the supposed speaker actually said or wrote those
words (e.g. "Boris Johnson told journalists 'my favourite colour is red, because I love
tomatoes'").

Position Statement: verifying the claim requires checking whether a public figure or
organization holds, held, or changed a certain position, stance, or attitude, such as
supporting or opposing a policy, idea, or group (e.g. "Edward Heath opposed
privatisation"). Claims about a person's ACTIONS are not position statements ("Edward
Heath nationalised Rolls-Royce" is an Event/Property Claim), but claims about their
ATTITUDES are ("Edward Heath supported the nationalisation of Rolls-Royce").

Respond only with a JSON object of this exact form, using the exact type strings and
listing them in the same order in which they are defined above:
{"claim_types": ["<type>", ...]}
Do not add confidence, explanations, or any other field.
```

</details>

## Limitaciones conocidas

- En `Causal Claim` y `Position Statement` el adaptador ya no colapsa, pero detecta **menos casos que el modelo sin entrenar** (recall 0.54 -> 0.35 y 0.45 -> 0.17); a cambio, acierta más cuando predice (precisión 0.30 -> 0.42 y 0.17 -> 0.50).
- `Position Statement` tiene solo 29 ejemplos en el eval: su F1 es ruidoso.
- El tipo de una afirmación tiene un componente de criterio: el eval puntúa contra la anotación de
  AVeriTeC, no contra una verdad absoluta.
- El eval (split oficial `dev`) nunca se usó para entrenar, pero se compararon cuatro corridas contra él,
  así que sus cifras tienen cierta exposición por selección.
- Solo inglés; solo las 5 categorías de AVeriTeC; sin campo de confianza.
- El pipeline de producción del LTV Framework (`src/graphs/triaje/nodes.py`) y el prompt de LoRA-QA
  consumen hoy un solo `claim_type`; usar esta salida exige decidir cómo se consume la lista.

## Historial de versiones

| Versión | Qué es |
| :--- | :--- |
| `v0.1.0`, `v0.2.0`, `v0.2.1` | Un solo tipo por afirmación, etiquetas de un modelo maestro sintético y entrenamiento truncado (la respuesta quedaba cortada en el 100% de los ejemplos). La `v0.2.1` era la versión de `main` hasta esta publicación; siguen disponibles con `revision="v0.2.1"`. |
| `v1.0.0` (esta) | Multi-etiqueta, etiquetas humanas de AVeriTeC, entrenamiento sin truncamiento y con sobremuestreo de los tipos minoritarios. |

## Licencia

Este adaptador se publica bajo **CC BY-NC 4.0**. Motivo: se entrenó con AVeriTeC, que se distribuye
bajo CC BY-NC 4.0 (uso no comercial, con atribución); por prudencia el adaptador conserva esa restricción.
El modelo base (Gemma 4 E2B-it) es Apache 2.0 y no añade restricciones adicionales. Si necesitas un uso
comercial, entrena tu propio adaptador con datos que lo permitan. Las versiones anteriores de este
repositorio declaraban Apache 2.0; esta versión ajusta la licencia al origen de los datos.

## Citas

Si usas este adaptador, cita al menos el conjunto de datos con el que se entrenó. Las entradas de AVeriTeC y
de Gemma 4 son las recomendadas por sus autores.

```bibtex
@inproceedings{schlichtkrull2023averitec,
    title={{AV}eri{T}e{C}: A Dataset for Real-world Claim Verification with Evidence from the Web},
    author={Michael Sejr Schlichtkrull and Zhijiang Guo and Andreas Vlachos},
    booktitle={Thirty-seventh Conference on Neural Information Processing Systems Datasets and Benchmarks Track},
    year={2023},
    url={https://openreview.net/forum?id=fKzSz0oyaI}
}

@misc{gemmateam2026gemma4,
    title={Gemma 4 Technical Report},
    author={Gemma Team},
    year={2026},
    eprint={2607.02770},
    archivePrefix={arXiv},
    primaryClass={cs.CL},
    url={https://arxiv.org/abs/2607.02770}
}

@misc{hu2021lora,
    title={LoRA: Low-Rank Adaptation of Large Language Models},
    author={Edward J. Hu and Yelong Shen and Phillip Wallis and Zeyuan Allen-Zhu and Yuanzhi Li and Shean Wang and Lu Wang and Weizhu Chen},
    year={2021},
    eprint={2106.09685},
    archivePrefix={arXiv},
    url={https://arxiv.org/abs/2106.09685}
}

@misc{dettmers2023qlora,
    title={QLoRA: Efficient Finetuning of Quantized LLMs},
    author={Tim Dettmers and Artidoro Pagnoni and Ari Holtzman and Luke Zettlemoyer},
    year={2023},
    eprint={2305.14314},
    archivePrefix={arXiv},
    url={https://arxiv.org/abs/2305.14314}
}
```

Parte del LTV Framework (trabajo de grado, Maestría en Ingeniería, UTB).
