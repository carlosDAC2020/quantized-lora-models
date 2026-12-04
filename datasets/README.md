# Datasets

Datos usados por los notebooks, alojados en Google Drive. Si un enlace pide solicitar acceso, ese recurso todavía no se ha
abierto al público.

Todos los archivos listados salen de **AVeriTeC** o de **CheckThat!**. Al usarlos aplica la licencia de su fuente (ver
[Licencias y atribución](#licencias-y-atribución)).

## Claim type (CLF)

Carpeta: <https://drive.google.com/drive/folders/1Is5dli-Kjr8BvKu2QhV-eH1CiYc6AuPi>

| Archivo | Filas | Rol | Fuente |
|---|---:|---|---|
| [`train_multilabel_v1.jsonl`](https://drive.google.com/file/d/1lQTpv35I2VxZ8mKtoD18rubuMWb87s51/view) | 2.992 | Entrenamiento (v1.0.0) | AVeriTeC train |
| [`eval_multilabel_averitec_dev.jsonl`](https://drive.google.com/file/d/1OwuCwJjPmI8865SaOgTrl_w6T1ITTWjm/view) | 491 | Evaluación reservada | AVeriTeC dev |
| [`clf_v0.3.0_gold_humano.jsonl`](https://drive.google.com/file/d/1OCFm_z-kEMuZ6tDe_sEdii-b2RLizTrz/view) (archivo suelto) | 2.882 | Etiqueta humana, v0.3.0 | AVeriTeC train y dev |

## Question generation (QA)

Carpeta: <https://drive.google.com/drive/folders/1D6DzdoMY4hjelZUqU3ENjsYnoVZxTwNd>

| Archivo | Filas | Rol | Fuente |
|---|---:|---|---|
| [`train_multilabel_v1.jsonl`](https://drive.google.com/file/d/1R56MIFlpXuYsWwIsMafSw8fylbil1aBI/view) | 2.139 | Entrenamiento (v1.0.0) | AVeriTeC train |
| [`eval_multilabel_averitec_dev.jsonl`](https://drive.google.com/file/d/1ffwR9eqvCnBQJbizqxgSCodzbWNjqiwq/view) | 360 | Evaluación reservada | AVeriTeC dev |
| `base_prompt_v2/` [`inputs_fit`](https://drive.google.com/file/d/1_nqWKFTRZ-_0fN4SMHpZJpahV-a47mab/view) · [`gold_fit`](https://drive.google.com/file/d/1WomjQnekFU0h36Bj6IliTpFzS8sQ-uxr/view) | 1.925 | Prompting del modelo base | AVeriTeC train |
| `base_prompt_v2/` [`inputs_dev`](https://drive.google.com/file/d/1_8arYs8lFCoKwcTE8Rp0y3GBs09ERLos/view) · [`gold_dev`](https://drive.google.com/file/d/19narvbMbS4ReTlB68Crsauw0ssp4QpwC/view) | 214 | Prompting del modelo base | AVeriTeC train |

## Check-worthiness (CW)

| Archivo | Filas | Rol | Fuente |
|---|---:|---|---|
| [`eval_humano_checkthat.jsonl`](https://drive.google.com/file/d/15BrzTDHXdrDS_Z6VI6FTrycHrAi_g2XV/view) | 1.500 (212 con `held_out`) | Evaluación con etiqueta humana | CheckThat! 2024 Task 1 EN |

**El conjunto de entrenamiento de CW no se comparte**: mezcla filas de MultiCW (acceso solo para investigación, sin
permiso de volver a compartir) y de LESA (sin licencia declarada). Hay que pedirlos en su origen:
[MultiCW](https://doi.org/10.5281/zenodo.17482958) y [LESA](https://github.com/LCS2-IIITD/LESA-EACL-2021).

## Factores de dominio y suficiencia

Dominio: <https://drive.google.com/drive/folders/1gyl3iYjjDztTtfm4vkb0k_Qm8umqeT9R>

| Archivo | Filas | Fuente |
|---|---:|---|
| [`validacion_dominio_v1.jsonl`](https://drive.google.com/file/d/1rD7Lwp4v_0To7BwH3nyOV5az5L3LfrO2/view) | 2.720 | AVeriTeC dev; los negativos son pares cruzados al azar |

Suficiencia: <https://drive.google.com/drive/folders/1dGeq_D3KksppOKD0WB96a0JqgesdTw6P>

| Archivo | Filas | Fuente |
|---|---:|---|
| [`validacion_suficiencia_train_v1.jsonl`](https://drive.google.com/file/d/1LE3-4pcAMwFJ-HGlSU2dq27lU4-t0dGZ/view) | 32.300 | AVeriTeC train; incluye negativos sintéticos |
| [`validacion_suficiencia_dev_v1.jsonl`](https://drive.google.com/file/d/12iRt1H3VTc6oWGxqNIHeec5EYFIonYof/view) | 5.440 | AVeriTeC dev; incluye negativos sintéticos |
| [`verdad_claims_v1.jsonl`](https://drive.google.com/file/d/1VA5HYYkBUKRMjNjecyqEth3sm8KtI7ep/view) | 3.568 | AVeriTeC train y dev |
| [`verdad_subpreguntas_v1.jsonl`](https://drive.google.com/file/d/1RWilAv8AvD3dCGqeEZvgWdG4A3kgXT3F/view) | 9.272 | AVeriTeC train y dev |
| `conjunto_v1/` [`inputs_train`](https://drive.google.com/file/d/1bOUPVHyvwImoxrL9Swq9C77FwPGBGShj/view) · [`gold_train`](https://drive.google.com/file/d/1YXq0Q0KYH5IjCxWBGdkhYG8kxguLwdJ_/view) | 3.068 | AVeriTeC train |
| `conjunto_v1/` [`inputs_dev`](https://drive.google.com/file/d/19s8Ep0kxTdmC_7uufyD3sIgoafLm0D5Y/view) · [`gold_dev`](https://drive.google.com/file/d/1_SmlCC5B7Z5X4JyzbgGG4gICDVJV9ey3/view) | 500 | AVeriTeC dev |

## Cómo usarlos en Colab

Los notebooks esperan los archivos bajo `MyDrive/ltv-LoRa-adapters/databases/<tarea>/`. Descárgalos y súbelos a tu Drive
con esa misma estructura, o cambia la ruta en el notebook.

## Licencias y atribución

- **AVeriTeC**: Schlichtkrull, Guo y Vlachos (NeurIPS 2023, Datasets and Benchmarks).
  <https://github.com/MichSchli/AVeriTeC>. Licencia **CC BY-NC 4.0**: solo uso no comercial, con atribución.
- **CheckThat! 2024 Task 1 (inglés)**: <https://huggingface.co/datasets/iai-group/clef2024_checkthat_task1_en>.
  Licencia **CC BY-SA 4.0**: con atribución, y las obras derivadas bajo la misma licencia.

Los archivos son derivados: se filtraron, deduplicaron y reorganizaron respecto de los originales, y donde se indica se
añadieron negativos construidos.
