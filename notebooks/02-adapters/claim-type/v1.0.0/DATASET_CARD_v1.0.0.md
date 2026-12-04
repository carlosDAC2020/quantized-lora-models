---
license: cc-by-nc-4.0
language:
- en
pretty_name: LTV AVeriTeC claim types (multi-label)
task_categories:
- text-classification
task_ids:
- multi-label-classification
size_categories:
- 1K<n<10K
tags:
- fact-checking
- claim-classification
- multi-label
- averitec
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
  - split: dev
    path: dev.jsonl
---

# LTV AVeriTeC claim types (multi-label) — v1.0.0

*English summary: AVeriTeC claims annotated by humans with one or more of 5 claim types (event/property,
numerical, causal, quote, position), cleaned and split for multi-label classification. Derived from AVeriTeC
(CC BY-NC 4.0); non-commercial use only.*

## En una frase

2,992 + 491 afirmaciones reales de verificación de hechos, cada una con el **tipo o tipos** de
verificación que requiere (evento o propiedad, cifra, causa, cita, postura). Son **exactamente** los datos con
los que se entrenó y se evaluó el adaptador
[`CarlosAGDev/ltv-lora-clf`](https://huggingface.co/CarlosAGDev/ltv-lora-clf) (misma versión).

## Licencia y atribución

**CC BY-NC 4.0** (uso no comercial, con atribución), la misma del conjunto original. Está basado en
**AVeriTeC** (Schlichtkrull, Guo y Vlachos, 2023). Esta versión es una **adaptación**: los cambios están en
la sección «Qué se cambió respecto a AVeriTeC». No cuenta con el aval de los autores originales.
Licencia: <https://creativecommons.org/licenses/by-nc/4.0/>

## Qué contiene

| Archivo | Afirmaciones | Qué es |
| :--- | ---: | :--- |
| `train.jsonl` | 2,992 | Split oficial `train` de AVeriTeC, limpio. Se usó para **entrenar**. |
| `dev.jsonl` | 491 | Split oficial `dev` de AVeriTeC, limpio. Se usó **solo para evaluar**. |
| `cleaning_summary.json` | — | Registro de la limpieza (conteos y los `claim_id` eliminados por fuga). |

No incluye evidencia, preguntas, respuestas, justificaciones ni veredictos de AVeriTeC: solo la afirmación,
sus tipos y sus metadatos. El split `test` de AVeriTeC es ciego y no está.

## Los 5 tipos

Cada tipo describe una *tarea de verificación*. Las definiciones oficiales están en el apéndice del paper de
AVeriTeC; aquí un resumen:

| Tipo | Qué hay que verificar |
| :--- | :--- |
| `Event/Property Claim` | Un evento o una propiedad no numérica de una persona, lugar o cosa. Es la categoría por defecto cuando ninguna otra aplica. |
| `Numerical Claim` | Una cifra, una comparación entre cifras o una tendencia numérica. Un número incidental no basta: el número debe ser lo que se verifica. |
| `Causal Claim` | Si una cosa causó, provocó o es responsable de otra. |
| `Quote Verification` | Si una persona dijo o escribió realmente unas palabras textuales. |
| `Position Statement` | Si una figura u organización sostiene, sostuvo o cambió una postura. Una acción no es una postura. |

Los tipos **no son excluyentes**: una afirmación puede tener varios, y por eso es multi-etiqueta.

## Esquema

| Campo | Tipo | Descripción |
| :--- | :--- | :--- |
| `claim_id` | texto | Identificador, p. ej. `AVeriTeC_train_14`; apunta a la posición en el archivo crudo de AVeriTeC. |
| `claim_text` | texto | La afirmación, en inglés. |
| `claim_types` | lista de texto | Tipos asignados por los anotadores, **siempre en orden canónico** (el de la tabla de arriba). |
| `labels` | lista de 5 enteros | Los mismos tipos como vector binario, en ese orden. |
| `n_types` | entero | Cuántos tipos tiene la afirmación. |
| `source_split` | texto | `train` o `dev`. |
| `speaker` | texto o nulo | Quién hizo la afirmación, tal como viene en AVeriTeC. |
| `claim_date` | texto o nulo | Fecha de la afirmación, tal como viene en AVeriTeC. |
| `merged_from` | lista o nulo | Si el mismo texto estaba duplicado, los `claim_id` que se fusionaron. |
| `labels_conflict` | booleano | `true` si los duplicados fusionados tenían tipos distintos (se usó la unión). |

Ejemplo real:

```json
{
  "claim_id": "AVeriTeC_train_26",
  "claim_text": "I will raise taxes for anybody making over $400,000. … No new taxes for people making less than $400,000.",
  "claim_types": ["Numerical Claim", "Position Statement"],
  "source_split": "train",
  "speaker": "Joe Biden",
  "claim_date": "23-8-2020",
  "labels": [0, 1, 0, 0, 1],
  "n_types": 2,
  "merged_from": null,
  "labels_conflict": false
}
```

## Estadísticas

Número de afirmaciones que tienen cada tipo (una afirmación se cuenta una vez por cada tipo que tiene, así
que los porcentajes no suman 100%):

| Tipo | train (n=2,992) | dev (n=491) |
| :--- | ---: | ---: |
| Event/Property Claim | 1,766 (59.0%) | 307 (62.5%) |
| Numerical Claim | 969 (32.4%) | 110 (22.4%) |
| Causal Claim | 352 (11.8%) | 54 (11.0%) |
| Quote Verification | 295 (9.9%) | 69 (14.1%) |
| Position Statement | 237 (7.9%) | 29 (5.9%) |
| **Con más de un tipo** | 611 (20.4%) | 76 (15.5%) |
| **Tipos por afirmación (media)** | 1.210 | 1.159 |

La diferencia de proporciones entre `train` y `dev` (p. ej. `Numerical Claim`) viene de la partición oficial de
AVeriTeC, no de la limpieza. `Position Statement` tiene muy pocos ejemplos en `dev`: cualquier métrica sobre
ese tipo es ruidosa.

## Qué se cambió respecto a AVeriTeC

Parte de los archivos oficiales `train` y `dev` de AVeriTeC (anotación humana). Cambios:

- **Selección:** solo se conservó la afirmación, sus tipos y sus metadatos (`speaker`, `claim_date`). Se
  descartó todo lo demás (evidencia, preguntas y respuestas, justificaciones, veredictos).
- **Limpieza:**

  | Paso | train | dev |
  | :--- | ---: | ---: |
  | Afirmaciones con texto y tipos (archivos oficiales) | 3,067 | 500 |
  | Grupos de texto duplicado fusionados | 41 | 6 |
  | ...de ellos, con tipos distintos (se usa la unión) | 15 | 0 |
  | Textos de `train` que también estaban en `dev` (se quitan de `train`) | 4 | 0 |
  | **Resultado** | **2,992** | **491** |

- **Campos añadidos:** `claim_id`, `labels`, `n_types`, `source_split`, `merged_from`, `labels_conflict`.
- **Orden:** `claim_types` se reordena al orden canónico.
- `speaker` y `claim_date` se dejan **tal como vienen** (nulos en 656 y 105 filas de
  `train`, respectivamente).

Los archivos se publican tal cual se usaron: su SHA-1 está registrado en el entrenamiento del adaptador.

## Uso previsto y limitaciones

- **Uso previsto:** entrenar y evaluar clasificadores multi-etiqueta del tipo de afirmación; investigación y
  uso no comercial.
- **No es** un conjunto para entrenar verificación de veracidad: no trae evidencia ni veredictos.
- `speaker` incluye, como en AVeriTeC, nombres de figuras públicas y **alias de cuentas de redes sociales**
  (también de particulares). Si necesitas anonimizar, elimina esa columna: no se usa en el adaptador.
- El tipo de una afirmación tiene un componente de criterio del anotador; hay afirmaciones que admiten más de
  un tipo razonable.
- Solo inglés.
- Las afirmaciones son afirmaciones reales **que se verificaron por ser dudosas**: muchas son falsas,
  engañosas o polémicas, y pueden contener lenguaje ofensivo. No son hechos.
- El split `dev` se usó repetidamente para comparar corridas del adaptador, así que no es un conjunto
  completamente «virgen».

## Cita

Si usas estos datos, cita AVeriTeC (entrada recomendada por sus autores) y menciona esta versión derivada
(`CarlosAGDev/ltv-averitec-claim-types`, v1.0.0).

```bibtex
@inproceedings{schlichtkrull2023averitec,
    title={{AV}eri{T}e{C}: A Dataset for Real-world Claim Verification with Evidence from the Web},
    author={Michael Sejr Schlichtkrull and Zhijiang Guo and Andreas Vlachos},
    booktitle={Thirty-seventh Conference on Neural Information Processing Systems Datasets and Benchmarks Track},
    year={2023},
    url={https://openreview.net/forum?id=fKzSz0oyaI}
}
```

Parte del LTV Framework (trabajo de grado, Maestría en Ingeniería, UTB).
