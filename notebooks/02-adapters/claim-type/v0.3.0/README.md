# LoRA-CLF v0.3.0 — etiquetas HUMANAS

Primera version de CLF entrenada con anotacion humana en vez de sintetica.

## RESULTADOS (corrido 2026-08-31/09-01) — el adaptador NO supera al maestro

| Metrica | v0.3.0 vs gold humano (n=433) |
|---|---:|
| Accuracy | 0.727 |
| F1 macro | **0.580** |
| F1 weighted | 0.739 |

**Comparacion que importa** (adaptador vs `gemini-3.5-flash` zero-shot, mismos 321 claims
con gold humano):

| | Accuracy | F1 macro |
|---|---:|---:|
| Maestro (zero-shot) | 0.745 | 0.641 |
| **Adaptador v0.3.0** | 0.738 | **0.578** (−0.063) |

**El adaptador pierde contra su propio maestro.** La hipotesis de "el techo son las
etiquetas sinteticas" queda parcialmente refutada — mismo patron que se encontro el mismo
dia para CW (el modelo base sin LoRA supera al adaptador entrenado, ver
`reportes/2026-08-30_cw_qa_v1.0.0_resultados.md` secc. 4).

La "categoria de escape" no desaparecio, se mudo: de las 43 predicciones de `Causal`, 29
son en realidad `Event/Property` (precision 0.23). `Position` invirtio su patron
(recall 1.00→0.33, ya no es el basurero). Interpretacion: la opcion B (descartar
multi-tipo) se comio justo la señal de las clases que mas la necesitaban — `Causal` y
`Position` tienen 60% y 41% de tasa de multi-etiqueta en AVeriTeC.

**Siguiente paso, barato:** poner `OVERSAMPLE_MINORITARIAS = True` en la celda 10 (ya
esta implementado, apagado por defecto) y volver a correr — sube Causal/Position a 400
ejemplos en train.

**Analisis completo:**
[`reportes/2026-08-30_clf_v1.0.0_diagnostico_dataset.md`](../../../../reportes/2026-08-30_clf_v1.0.0_diagnostico_dataset.md)
seccion 3.

| Aspecto | v0.2.1 | v0.3.0 |
|---|---|---|
| Modelo base | `google/gemma-4-E2B-it` | **igual** (se vuelve a E2B) |
| **Etiquetas** | `gemini-3.5-flash` (sintetico) | **`claim_types` humanos de AVeriTeC** |
| Fuente | `databases/muestra.sqlite` | `datasets/clf_v0.3.0_gold_humano.jsonl` |
| Prompt | v2 (`clf.md`) | v2 (`clf.md`, igual) |
| Hiperparametros | batch 4/4, 1 epoch, LR 2e-4, LoRA r=8 | **identicos** |
| Split eval | 10% | 15% |
| Pool | 3,374 (mixto FEVER+FEVEROUS+AVeriTeC) | 2,882 (solo AVeriTeC) |

Se vuelve a **E2B** a proposito: v1.0.0 probo que E4B empeora el F1 macro
(0.651 → 0.470). v0.3.0 aisla el efecto de las etiquetas sin arrastrar esa regresion.

---

## Por que: el maestro sintetico es el techo, y es bajo

Midiendo `gemini-3.5-flash` contra los `claim_types` humanos de AVeriTeC sobre los MISMOS
claims (2,645 comparables), el maestro **solo acierta el 73.8%**:

| El humano dijo | n | Que dijo el maestro |
|---|---:|---|
| Numerical | 562 | **Numerical 90%** (unica clase solida) |
| Event/Property | 1,113 | Ev/Prop 72%, Causal 11%, Numerical 9% |
| Quote | 214 | Quote 70%, Ev/Prop 19% |
| Causal | 115 | Causal 60%, Ev/Prop 26% |
| **Position** | 117 | **Ev/Prop 41%, Position 37%** ← falla mas de lo que acierta |

`gemini-3.1-flash-lite` acierta 72.6% — **1.2 puntos de diferencia**. Por eso cambiar de
maestro en v0.2.1 no movio la frontera E/P-vs-Position: los dos tienen el mismo punto
ciego. La precision de 0.27 de Position en v0.2.1 no era un fallo del adaptador, era el
adaptador imitando fielmente a un maestro equivocado.

Diagnostico completo:
[`reportes/2026-08-30_clf_v1.0.0_diagnostico_dataset.md`](../../../../reportes/2026-08-30_clf_v1.0.0_diagnostico_dataset.md)

---

## ANTES DE CORRER: preparar el dataset y subirlo a Drive

**1. Local (una sola vez):**

```bash
python data/datasets/preparar_clf_gold_humano.py
```

Extrae los `claim_types` humanos de `data/datasets/AVeriTeC/{tarin,dev}.json` y escribe en
`data/processed/clf/gold_humano/`:

| Archivo | Claims | Tamano | Para que |
|---|---:|---:|---|
| `clf_v0.3.0_gold_humano.jsonl` | 2,882 | 913 KB | **v0.3.0** — solo claims de UN tipo |
| `clf_gold_humano_multilabel.jsonl` | 3,567 | 1.0 MB | futuro v0.4.0 multi-etiqueta |
| `LEEME.md` | — | — | instrucciones |

**2. Sube UN archivo a Drive** — 913 KB, y **no hay que crear carpetas nuevas**.

El notebook busca en estas rutas y usa la primera que exista (la celda 12 imprime cual
encontro):

```
ltv-LoRa-adapters/databases/clf_v0.3.0_gold_humano.jsonl   <- recomendado
ltv-LoRa-adapters/datasets/clf_v0.3.0_gold_humano.jsonl
ltv-LoRa-adapters/clf_v0.3.0_gold_humano.jsonl             <- raiz
```

Lo mas comodo es dejarlo en `databases/`, junto a `muestra.sqlite`, que ya existe.

**No subas AVeriTeC crudo** (~12 MB): trae evidencia, preguntas y justificaciones que CLF
no usa. El filtrado se hace local, asi que es reproducible y verificable fuera de Colab.

`databases/muestra.sqlite` es **opcional**: si esta en Drive, la celda 27 calcula ademas
cuanto acierta el maestro sintetico sobre el MISMO split de eval.

`prompts/clf.md` (v2) sigue siendo obligatorio, igual que en v0.2.1.

---

## Que dataset usa: opcion B del reporte

AVeriTeC es multi-etiqueta y el **19.2% de los claims tiene mas de un tipo** (685 de
3,567). v0.3.0 los descarta y se queda con los 2,882 de un solo tipo, para no cambiar el
esquema Pydantic ni el prompt.

Distribucion del pool (gold humano, un solo tipo):

| Clase | n | % |
|---|---:|---:|
| Event/Property Claim | 1,503 | 52.2% |
| Numerical Claim | 794 | 27.6% |
| Quote Verification | 267 | 9.3% |
| Causal Claim | 161 | 5.6% |
| Position Statement | 157 | 5.4% |

Con split 85/15 el eval queda en **433 claims**: E/P 226, Numerical 119, Quote 40,
Causal 24, Position 24.

---

## Las metricas NO son comparables con v0.2.1

- v0.2.1 media **acuerdo con Gemini** sobre un pool mixto (FEVER + FEVEROUS + AVeriTeC).
- v0.3.0 mide **acuerdo con humanos** sobre solo AVeriTeC.

Son poblaciones y referencias distintas. **La comparacion valida la calcula la celda 27:
adaptador vs maestro sintetico, ambos contra el mismo gold humano y el mismo split.** Si
el adaptador supera al maestro, el diagnostico queda confirmado.

El split de eval subio de 10% a 15% porque con 10% las clases minoritarias quedaban en
n=16, donde 3 ejemplos mueven el F1 de una clase 0.2 puntos (fue justo lo que hizo
ilegibles los resultados de v1.0.0). No afecta comparabilidad porque, como se explico, ya
no la habia.

---

## Notebook — LISTO

`clf_adapter.ipynb`, 31 celdas, generado desde el de v0.2.1. **18 de 31 celdas intactas.**

| Celda | Cambio |
|---|---|
| 0, 9, 11 | Documentacion: etiquetas humanas, requisito de Drive, por que no es comparable |
| 2 | `PYTORCH_CUDA_ALLOC_CONF` antes de importar torch |
| 10 | `VERSION`, `GOLD_PATH`, `TEST_SIZE=0.15`, flags de oversampling |
| 12 | **Lee el JSONL de gold humano** (antes: query al sqlite) + sanity checks |
| 13 | Construye los pares desde `claim_type` humano, `confidence=5` fijo |
| 14 | Split 85/15 + oversampling opcional + guarda `eval_gold` |
| 24, 26 | Eval contra gold humano, con checkpoint reanudable |
| 27 | Metricas + **baseline del maestro sobre el mismo split** |
| 29 | Model Card v0.3.0 + guard de resultados sin llenar |
| 30 | Siguientes pasos |

**Sin tocar:** 16 (carga del modelo), 18 (LoRA config), 20 (config de entrenamiento),
25 (carga del adaptador), y el resto de celdas de infraestructura.

### Segunda variable, apagada por defecto

`OVERSAMPLE_MINORITARIAS = False` en la celda 10. La primera corrida debe aislar el efecto
de las etiquetas humanas. Si el F1 macro sube pero `Causal`/`Position` siguen bajas,
vuelve a correr con `True` (sube cada clase a 400 ejemplos en train por muestreo con
reemplazo). **Borra `eval_parcial.jsonl` o cambia `OUTPUT_DIR` entre corridas** para no
mezclar checkpoints.

### Verificacion hecha

- Las celdas de datos (12, 13, 14) se **ejecutaron de verdad** contra el JSONL real:
  2,882 claims cargados, split 15.0%, `eval_gold` alineado con los targets (0
  desalineados), placeholder `{claim}` sustituido, `confidence=5`.
- `compile()` de las **17 celdas de codigo** sin errores de sintaxis.
- `data/datasets/preparar_clf_gold_humano.py` tambien compila y se ejecuto de verdad para
  generar el dataset.

---

## Limitaciones conocidas

- **Pool mas chico y menos diverso:** 2,882 claims solo de AVeriTeC, contra 3,374 del pool
  mixto de v0.2.1. Se gana calidad de etiqueta y se pierde diversidad de fuente.
- **Se descarta el 19% multi-tipo:** `Causal` aparece sola solo el 40% de las veces y
  `Position` el 59%, asi que este filtro elimina justo los casos frontera mas
  informativos. Es la limitacion principal y el motivo de que v0.4.0 deba ser
  multi-etiqueta.
- **`confidence` deja de ser informativo:** las anotaciones humanas no traen confianza, se
  fija en 5. Si algo rio abajo filtra por ese campo, tenerlo en cuenta.
- **Desbalance sin tratar** en la corrida por defecto.

## Siguiente paso si funciona

**v0.4.0 = multi-etiqueta** (opcion A del reporte): 3,567 claims sin descartar los casos
frontera. Requiere cambiar el esquema Pydantic a 5 salidas binarias, el prompt, y las
metricas a F1 por etiqueta. El archivo `clf_gold_humano_multilabel.jsonl` ya esta generado.
