# LoRA-CW v0.2.0

## Cambios respecto a v0.1.0

| Aspecto | v0.1.0 | v0.2.0 |
|---|---|---|
| Dataset | ~3,008 claims (batch parcial) | 7,440 claims (batch completo) |
| Prompt `cw.md` | v1 — 2 dimensiones, ejemplos generales | v2 — lista explícita de exclusiones, regla borderline |
| Split | Aleatorio 90/10 | **Estratificado** por check_worthy |

## Que hace `cw_adapter.ipynb`

Notebook autocontenido para Google Colab. Entrena LoRA-CW sobre el dataset sintético
completo (7,440 claims anotados con `gemini-3.1-flash-lite` y prompts v2).

1. Monta Google Drive.
2. Carga el pool desde `databases/muestra.sqlite` — **debe ser el dataset v2 completo**
   (7,440 claims, 0 anotaciones AI previas en `journalist_annotations`).
3. Construye ejemplos check_worthy=True/False, split estratificado 90/10.
4. Entrena QLoRA sobre `google/gemma-4-E2B-it`.
5. Evalúa con accuracy, F1, matriz de confusión.
6. Publica en `CarlosAGDev/ltv-lora-cw` con tag `v0.2.0`.

## Prerequisitos

- `databases/muestra.sqlite` con las 7,440 anotaciones v2 completadas.
- `prompts/cw.md` — prompt v2 (ya actualizado en el repo local).

## Prompt v2 — qué cambió

El `cw.md` v2 agrega listas explícitas de qué NO es check-worthy:
- Opiniones y juicios de valor sin núcleo factual
- Predicciones y especulaciones sobre el futuro
- Chistes, sátira, hipérbole
- Anécdotas privadas sin interés público
- Generalidades vagas
- Hechos triviales

Más una regla de bordes: una frase opinionada con núcleo factual extraíble SÍ es
check-worthy; una predicción precisa NO lo es porque la evidencia no existe aún.

## Como correrlo

1. Espera a que el batch de anotación v2 complete las 7,440 claims.
2. Copia `databases/muestra.sqlite` a tu Drive.
3. Copia `data/prompts/cw.md` a `prompts/cw.md` en Drive.
4. Abre en Colab, Runtime > GPU, Run All.
