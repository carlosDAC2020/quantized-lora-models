---
license: other
license_name: ltv-mixed-licenses
license_link: LICENSE.md
language:
- en
pretty_name: LTV check-worthiness (fuentes redistribuibles)
task_categories:
- text-classification
size_categories:
- 1K<n<10K
tags:
- fact-checking
- check-worthiness
- claim-detection
configs:
- config_name: train
  data_files:
  - split: train
    path:
    - train_averitec.jsonl
    - train_checkthat.jsonl
    - train_claimbuster.jsonl
- config_name: eval
  data_files:
  - split: test
    path: eval_checkthat.jsonl
---

# LTV check-worthiness (fuentes redistribuibles) — v1.0.0

*English summary: the redistributable part of the training pool and the full evaluation set of the LTV
check-worthiness adapter. Each file keeps the license of its source. Two training sources (LESA and MultiCW) are
NOT included because they cannot be redistributed, so this is not the full training set.*

## ⚠️ Esto NO es el conjunto completo de entrenamiento

El adaptador [`CarlosAGDev/ltv-lora-cw`](https://huggingface.co/CarlosAGDev/ltv-lora-cw) se entrenó con 9,419 afirmaciones de
cinco fuentes. Aquí están solo las que se pueden redistribuir: **5,586 (59.3%)**. Faltan
**3,833 negativos**, así que la proporción de afirmaciones verificables cambia de **47.0%** en el
entrenamiento real a **79.2%** en lo publicado. Si entrenas solo con esto, no reproduces el adaptador.

| Fuente | Filas | Licencia | ¿Incluida? |
| :--- | ---: | :--- | :--- |
| `AVeriTeC` | 3,483 | CC BY-NC 4.0 | Sí (`train_averitec.jsonl`) |
| `clef2024_task1_en` | 2,100 | CC BY-SA 4.0 | Sí (`train_checkthat.jsonl`) |
| `claimbuster` | 3 | CC BY 4.0 | Sí (`train_claimbuster.jsonl`) |
| `lesa_twitter` | 703 | — | **No**: el repositorio original no declara licencia |
| `multicw` | 3,130 | — | **No**: acceso restringido: solo investigación y prohibido compartir el material |

## En una frase

Afirmaciones en inglés etiquetadas por humanos como *check-worthy* (vale la pena verificarlas: son de interés
público **y** se pueden contrastar con evidencia) o no.

## Archivos y licencias

Cada archivo conserva la licencia de su fuente; por eso el repositorio figura como licencia `other` (ver
`LICENSE.md`).

| Archivo | Filas | Verificables | Licencia | SHA-1 |
| :--- | ---: | ---: | :--- | :--- |
| `train_averitec.jsonl` | 3,483 | 3,483 (100.0%) | CC BY-NC 4.0 | `2fcc4cb01fa1` |
| `train_checkthat.jsonl` | 2,100 | 943 (44.9%) | CC BY-SA 4.0 | `bfb2909a74ff` |
| `train_claimbuster.jsonl` | 3 | 0 (0.0%) | CC BY 4.0 | `c1ea92a6b3eb` |
| `eval_checkthat.jsonl` | 1,500 | 699 (46.6%) | CC BY-SA 4.0 | `7843403ac1f7` |

- `train` (configuración `train`): los tres archivos de entrenamiento.
- `eval` (configuración `eval`, split `test`): las 1,500 afirmaciones de evaluación. `held_out = true` marca las
  212 (splits `validation` y `test` de CheckThat!) con las que se decide el gate del adaptador; las demás
  vienen del split `train` de CheckThat! y **no** se usaron para entrenar.

## Esquema

| Campo | Descripción |
| :--- | :--- |
| `claim_id` | Identificador en la fuente original. |
| `source_dataset` | `AVeriTeC`, `clef2024_task1_en` (CheckThat!) o `claimbuster`. |
| `check_worthy` | 1 = vale la pena verificarla; 0 = no. Etiqueta humana de la fuente. |
| `claim_text` | La afirmación, en inglés. |
| `lang` | Idioma (solo en entrenamiento): `en`. |
| `source_split` | Solo en eval: split de CheckThat! del que viene. |
| `held_out` | Solo en eval: `true` si pertenece al conjunto que decide el gate. |

## Qué se cambió respecto a las fuentes

- **AVeriTeC:** solo afirmaciones (todas son positivas por construcción: AVeriTeC recoge afirmaciones que
  verificadores profesionales eligieron revisar); se descartó todo lo demás.
- **CheckThat! y ClaimBuster:** frases de debates; los **negativos** se filtraron para quedarse con los que se
  entienden solos (muchos negativos son fragmentos sin sentido fuera del debate). ClaimBuster aporta solo 3 filas
  porque el 98.7% de su texto coincide con CheckThat!.
- Se excluyó todo texto que aparece en el eval. Se normalizó a un esquema común y la etiqueta a 0/1.

## Las partes que faltan y cómo conseguirlas

| Fuente | Filas | Por qué no está | Cómo obtenerla |
| :--- | ---: | :--- | :--- |
| LESA | 703 | El repositorio original no declara licencia: no hay permiso para redistribuirlo. | Repositorio de los autores: `github.com/LCS2-IIITD/LESA-EACL-2021`. |
| MultiCW | 3,130 | Acceso restringido por sus autores: solo investigación y prohibido compartir el material. | Solicitar acceso en Zenodo (DOI `10.5281/zenodo.17482958`) con correo institucional. |

## Uso previsto y limitaciones

- **Uso previsto:** investigación sobre detección de afirmaciones que vale la pena verificar; reproducir la
  evaluación del adaptador (el eval está completo).
- **No reproduce el entrenamiento** (ver arriba).
- **Géneros distintos:** los positivos de AVeriTeC son afirmaciones redactadas por verificadores; los de
  CheckThat! son frases de debates políticos. Un modelo puede aprender el género en vez de la tarea (fue la causa
  del fallo de la primera versión del adaptador).
- Solo inglés. Las afirmaciones son reales y pueden ser falsas, engañosas u ofensivas.
- **Licencias:** el archivo de AVeriTeC es no comercial (NC); el de CheckThat! obliga a compartir las obras
  derivadas con la misma licencia (SA). Revisa `LICENSE.md` antes de combinarlos.

## Citas

Cita las fuentes de los archivos que uses (entradas recomendadas por sus autores o tomadas de su registro oficial):

```bibtex
@inproceedings{schlichtkrull2023averitec,
    title={{AV}eri{T}e{C}: A Dataset for Real-world Claim Verification with Evidence from the Web},
    author={Michael Sejr Schlichtkrull and Zhijiang Guo and Andreas Vlachos},
    booktitle={Thirty-seventh Conference on Neural Information Processing Systems Datasets and Benchmarks Track},
    year={2023},
    url={https://openreview.net/forum?id=fKzSz0oyaI}
}

@inproceedings{Hasanain:CLEF:24,
    author={Maram Hasanain and Reem Suwaileh and Sanne Weering and Chengkai Li and Tommaso Caselli and Wajdi Zaghouani and Alberto Barr{\'{o}}n{-}Cede{\~{n}}o and Preslav Nakov and Firoj Alam},
    editor={Guglielmo Faggioli and Nicola Ferro and Petra Galusc{\'{a}}kov{\'{a}} and Alba Garc{\'{\i}}a Seco de Herrera},
    title={Overview of the {CLEF-2024} CheckThat! Lab Task 1 on Check-Worthiness Estimation of Multigenre Content},
    booktitle={Working Notes of the Conference and Labs of the Evaluation Forum {(CLEF} 2024), Grenoble, France, 9-12 September, 2024},
    series={{CEUR} Workshop Proceedings},
    volume={3740},
    pages={276--286},
    year={2024}
}

@misc{arslan2020claimbuster,
    title={ClaimBuster: A Benchmark Dataset of Check-worthy Factual Claims},
    author={Fatma Arslan and Naeemul Hassan and Chengkai Li and Mark Tremayne},
    year={2020},
    publisher={Zenodo},
    doi={10.5281/zenodo.3609356},
    url={https://doi.org/10.5281/zenodo.3609356}
}
```

Las fuentes no incluidas (LESA y MultiCW) se citan en la card del adaptador.

Parte del LTV Framework (trabajo de grado, Maestría en Ingeniería, UTB).
