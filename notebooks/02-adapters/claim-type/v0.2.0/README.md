# LoRA-CLF v0.2.0

## Cambios respecto a v0.1.0

| Aspecto | v0.1.0 | v0.2.0 |
|---|---|---|
| Dataset | ~1,200 claims check-worthy | Todos los check-worthy del batch completo |
| Prompt `clf.md` | v1 — definiciones de 1 línea | v2 — checklist ordenado + ejemplos AVeriTeC |
| Split | Aleatorio 90/10 | **Estratificado por claim_type** |
| Soporte en eval | Causal/Quote/Position = 0 | Todas las clases con ≥2 ejemplos garantizadas |

## El problema que resuelve v0.2.0

En v0.1.0, el 81% del dataset era Event/Property Claim y 3 de las 5 categorías
tuvieron soporte=0 en el eval. Dos causas simultáneas:

1. **Prompt v1 deficiente:** definiciones de una línea por clase → el LLM colapsaba
   toward Event/Property como default. La distribución real de AVeriTeC es ~58% E/P,
   33% Numerical, 11% Causal, 10% Quote, 8% Position.
2. **Split aleatorio:** con clases tan raras, un 90/10 aleatorio puede dejar categorías
   sin representación en eval.

v0.2.0 corrige ambas: prompt v2 con checklist ordenado (Quote primero, E/P último) y
split estratificado garantizado.

## Prompt v2 — qué cambió

`clf.md` v2 usa un checklist ordenado — elige el PRIMER tipo que aplique:
1. Quote Verification (cita directa en el claim)
2. Position Statement (actitud/postura de actor público)
3. Causal Claim (causa-efecto explícito)
4. Numerical Claim (el número ES lo que se verifica)
5. Event/Property Claim (nada de lo anterior aplica)

Incluye ejemplos de desambiguación del paper AVeriTeC (arXiv 2305.13117):
- "Edward Heath nationalized Rolls-Royce" → Event/Property (acción)
- "Edward Heath supported the nationalization" → Position Statement (actitud)
- Boris Johnson quote → Quote Verification

## Split estratificado

```python
from sklearn.model_selection import train_test_split
labels = [e["claim_type"] for e in ejemplos]
train_ejs, eval_ejs = train_test_split(
    ejemplos, test_size=0.1, random_state=42, stratify=labels
)
```

Clases con un solo ejemplo (si las hay) se quedan solo en train.

## Como correrlo

1. Espera a que el batch v2 complete.
2. Sube `muestra.sqlite` y `prompts/clf.md` a Drive.
3. Colab > Runtime > GPU > Run All.
