# LoRA-QA v0.2.0

## Cambios respecto a v0.1.0

| Aspecto | v0.1.0 | v0.2.0 |
|---|---|---|
| Dataset | ~1,200 claims con sub-preguntas | Todos los check-worthy del batch completo |
| Prompt `qa.md` | v1 — guía general | v2 — n_questions calibrado (media 2.6), Boolean con moderación |
| Quote Verification | 0 ejemplos | Presente con dataset completo |
| Split | Estratificado 85/15 | Estratificado 85/15 (sin cambio) |

## Problema que mejora v0.2.0

En v0.1.0 el modelo generó 3 preguntas en el 97% de los casos (vs referencia 84%)
y tuvo sesgo hacia Extractive (+6%) y menos Abstractive (-4%). Dos causas:

1. **Prompt v1** no daba guía de cuándo usar 2 vs 3 vs 4 preguntas.
2. **Dataset incompleto** — sin Quote Verification ni suficientes Causal/Position.

v0.2.0 corrige con prompt v2 que instruye a no colapsar a 3 por hábito (media humana
AVeriTeC: 2.6 preguntas) y a usar Boolean con moderación (humanos: <1 de 5 preguntas).

## Cap de Event/Property — eliminado en la práctica

En v0.1.0 el cap de 500 era necesario porque E/P dominaba el 81% del pool. Con el
dataset v2 completo, E/P es el 52.2% natural (2,547 de 4,879) — ya está POR DEBAJO
del 57.8% real de AVeriTeC. El cap se subió a 2,600 (sin efecto) para no descartar
~2,000 ejemplos buenos. Pool esperado: ~4,879 claims → ~4,147 train / ~732 eval.

## Como correrlo

1. Espera a que el batch v2 complete.
2. Sube `muestra.sqlite` y `prompts/qa.md` a Drive.
3. Colab > Runtime > GPU.
4. Ejecuta celda 12 primero y revisa la distribución por claim_type antes de Run All.
