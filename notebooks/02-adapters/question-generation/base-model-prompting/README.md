# Modelo base QA: prompting con 2–5 preguntas

> Este documento conserva la corrida histórica 2–5. La actualización experimental 4–5 está al final; aún no tiene resultados GPU.

Archivo: `01_validacion_prompting_qa.ipynb`. Generador: `generar_notebook_prompting_qa.py`.

Prueba `google/gemma-4-E2B-it` sin LoRA sobre 214 claims de desarrollo derivados exclusivamente
de AVeriTeC train. No abre el eval oficial reservado para seleccionar prompts. El modelo genera
entre dos y cinco preguntas; cinco es un máximo, no una cuota. Las guías de `claim_types` orientan
qué investigar y `answer_type` se decide por pregunta.

## Datos

Subir a Drive la carpeta completa:

```text
MyDrive/ltv-LoRa-adapters/databases/qa/base_prompt_v2/
```

`inputs_dev.jsonl` contiene sólo ID, claim y tipos. `gold_dev.jsonl` contiene las preguntas humanas
y se abre después de terminar las generaciones. El manifiesto registra hashes y confirma alcance
train-only. Hay 214 claims, 628 preguntas y 31 claims con una quinta pregunta.

Regeneración local:

```powershell
py -3 data/datasets/preparar_qa_base_prompt_v2.py
py -3 Notebooks/modelos_base/qa/generar_notebook_prompting_qa.py --check-data
```

## Ejecución en Colab

1. Subir/sincronizar el repo a `MyDrive/ltv-LoRa-adapters`.
2. Aceptar la licencia de `google/gemma-4-E2B-it` y configurar `HF_TOKEN` en secretos de Colab.
3. Elegir GPU L4 de 24 GB o superior.
4. En la primera ejecución, la celda de entorno elimina instalaciones previas de vLLM, instala las
   versiones fijadas y reinicia el kernel una sola vez. Después de reconectar, ejecutar todo otra vez.
5. Ejecutar primero con `LIMIT=5`. Verifica carga del modelo, formato y separación del razonamiento.
6. Cambiar a `LIMIT=None` y ejecutar en un runtime limpio para los 214 claims. Humo y corrida
   completa se guardan en directorios diferentes.

El notebook es autocontenido fuera de sus datos: no requiere scripts de `fixes` ni el notebook
histórico de entrenamiento. Carga el modelo directamente con Transformers 5.13, fija la revisión,
BF16 y contexto presupuestado de 4.096 tokens. No cambia a cuantización silenciosamente. Si el runtime no tiene memoria suficiente, falla; una prueba 4-bit
deberá ejecutarse para todas las variantes y declararse como otro backend.

## Variantes

| Variante | Cambio principal |
|---|---|
| `historical_free_2_4` | Control diagnóstico de formato, salida libre; no entra al gate semántico |
| `historical_schema_2_4` | Mismo prompt, llamada nativa estructurada 2–4 |
| `compact_schema_2_5` | Prompt compacto y rango dinámico 2–5 |
| `typed_schema_2_5` | Añade guías de los tipos presentes |
| `typed_budget_2_5` | Reserva máxima de 3.072 tokens, thinking apagado |
| `typed_thinking_2_5` | Mismo prompt y 3.072 tokens, thinking encendido |

Los nombres `*_schema_*` se conservan para compararlos con el diseño original, pero la estructura se
obtiene ahora mediante la función nativa `submit_questions` de Gemma 4. La comparación de razonamiento
es `typed_thinking_2_5 - typed_budget_2_5`; sólo cambia `enable_thinking`. `processor.parse_response`
separa el razonamiento del contenido final. Se registra presencia y longitud, pero no se guarda la
traza. El JSON final pasa validación estricta. Una salida candidata truncada, un enum incorrecto, un
campo extra, Markdown o un duplicado normalizado detienen la corrida y evitan crear `COMPLETE`.
El control libre conserva sus rechazos como evidencia de que el prompting solo no garantiza JSON,
pero esos registros no se aceptan ni se mezclan con la evaluación de candidatos estructurados.

## Archivos de salida y comportamiento del notebook

Cada corrida guarda configuración, generaciones reanudables, scores, resumen y CSV para revisión
manual bajo `outputs/qa_base_prompt_v2/`. La evaluación sólo empieza cuando todas las salidas
candidatas cumplen el contrato. Se reportan
recall, precisión y F1 por separado, conteo 2–5, validez, diversidad, etiquetas, tokens y latencia.

El F1 histórico castiga preguntas adicionales. Una variante no se aprueba sólo por F1: hay que
revisar si cubre necesidades distintas, evita presuposiciones y mejora posteriormente la recuperación
bajo un presupuesto común. No ajustar el prompt mirando el eval reservado.

## Corrida completa analizada: 214 afirmaciones

Actualización: 30 de septiembre de 2026. Se completaron **1.284 intentos**: 214 afirmaciones
por seis variantes, sin entrenamiento ni adaptador. La corrida está en Drive en:

```text
MyDrive/ltv-LoRa-adapters/outputs/qa_base_prompt_v2/full_a25de63bae464005/
```

La generación terminó, pero el control final rechazó 214 salidas del control libre y 13 de
las 1.070 salidas candidatas. Por ello no creó `COMPLETE` y lanzó `RuntimeError`. Esto no
significa que se perdieran los registros: cada intento se guardó en `generations.jsonl`.
Reejecutar la misma celda no recupera los fallos: la reanudación también omite los intentos
fallidos que ya están registrados.

Para analizar la corrida se ejecutó en Colab una carga alternativa de los registros guardados:
se verificaron las 1.284 parejas únicas de afirmación y variante, se excluyó únicamente el
control libre y se representó cada candidato fallido con `pred=[]`. La función de evaluación
asigna recall, precisión y F1 iguales a cero a esos casos. **Los 13 fallos permanecen en el
denominador; no se eliminaron para mejorar las métricas.**

Los resultados de esa evaluación se guardaron bajo:

```text
full_a25de63bae464005/evaluacion_con_fallos/
    scores.jsonl
    summary.json
    embedding_provenance.json
```

La fuente de las cifras siguientes es el resumen completo de Colab proporcionado por el usuario,
con `partial_smoke=false` y `claims=214`. No se ha verificado aquí una descarga independiente de
esos artefactos. La carga alternativa se ejecutó en Colab; **el notebook local y su generador aún
conservan el bloqueo original por `COMPLETE`**. Este README documenta esa diferencia, no implica
que ya se haya incorporado una recuperación automática al código.

### Resultados, incluidos los fallos con puntuación cero

| Variante | Recall | Precisión | F1 | Válidas / 214 | Fallos | Segundos/claim | Preguntas/claim |
|---|---:|---:|---:|---:|---:|---:|---:|
| Histórica con función | 0,6571 | 0,6170 | 0,6167 | 210 | 4 | 8,07 | 2,93 |
| Compacta | **0,6649** | 0,6376 | **0,6299** | **213** | **1** | 7,87 | 2,90 |
| Guiada por tipo | 0,6530 | **0,6462** | 0,6276 | 211 | 3 | 7,71 | 2,80 |
| Guiada con más tokens | 0,6530 | **0,6462** | 0,6276 | 211 | 3 | 7,72 | 2,80 |
| Guiada con razonamiento | 0,6563 | 0,6379 | 0,6258 | 212 | 2 | 73,58 | 2,85 |

Preguntas/claim incluye cero en las salidas rechazadas. El compacto generó, entre las 213
respuestas aceptadas, dos preguntas en 31 casos, tres en 170, cuatro en 11 y cinco en uno.
Permitir cinco preguntas no significa exigir cinco.

El razonamiento estuvo presente en 212 registros. Su tiempo medio fue unas 9,5 veces el de
`typed_budget_2_5`. La comparación de presupuesto obtuvo métricas y estadísticas agregadas
idénticas; eso no demuestra por sí solo igualdad literal de todos los textos.

### Qué significan las métricas y qué no demuestran

La evaluación usa `google/embeddinggemma-300m`, revisión
`57c266a740f537b4dc058e1b0cda161fd15afa75`, con el prefijo
`task: sentence similarity | query: `. Calcula similitud entre embeddings normalizados y
busca el emparejamiento uno a uno que maximiza la suma de similitudes entre preguntas humanas
y generadas. Si esa suma es S, para cada afirmación:

- Recall = S / número de preguntas humanas.
- Precisión = S / número de preguntas generadas.
- F1 = media armónica de ambos; una salida rechazada recibe cero en las tres métricas.

Después se promedian los valores por afirmación. Por eso el F1 de la tabla no es necesariamente
la media armónica de los dos promedios que lo acompañan.

**Un recall de 0,665 es una puntuación de coincidencia semántica, no una demostración de que
se cubrió el 66,5 % de la información o de la evidencia.** No hay aquí una clasificación
binaria de pregunta cubierta/no cubierta. Las referencias humanas tampoco contienen todas
las descomposiciones válidas. Una pregunta puede parecerse a otra sin buscar exactamente lo
mismo. Esta evaluación no comprueba recuperación de evidencia ni corrección de las respuestas.

El F1 penaliza preguntas adicionales sin correspondencia, incluso si alguna aporta una necesidad
válida ausente de la referencia. Con el objetivo de permitir hasta cinco preguntas, debe
acompañarse de revisión humana y evaluación de recuperación.

### Incertidumbre de las comparaciones

Bootstrap pareado de 1.000 remuestreos de afirmaciones, semilla 42:

| Comparación | Diferencia de F1 | IC 95 % |
|---|---:|---|
| Guiada − compacta | −0,00230 | [−0,01522; +0,00931] |
| Más tokens − guiada | 0,00000 | [0,00000; 0,00000] |
| Razonamiento − más tokens | −0,00179 | [−0,01973; +0,01529] |

Las comparaciones de guiado y razonamiento incluyen cero: no establecen una mejora clara ni
prueban equivalencia. El compacto tiene el mejor promedio observado, pero no está demostrado
que sea superior en calidad a todas las alternativas. El pequeño humo de cinco afirmaciones
no era suficiente para decidir; su aparente ventaja del razonamiento no se confirmó aquí.

### Diagnóstico de los 13 fallos

| Motivo registrado | Casos | Variantes / afirmaciones afectadas |
|---|---:|---|
| No se encontró exactamente una llamada `submit_questions` | 6 | Histórica: 2149; razonamiento: 1378; guiada y más tokens: 489 y 1625 |
| Pregunta duplicada tras normalizar | 2 | Guiada y más tokens: 3027 |
| `answer_type` fuera de esquema | 2 | Histórica: 1727 y 1227 |
| Campos incorrectos | 1 | Histórica: 1511, `answer` en lugar de `answer_type` |
| Excepción del parser al interpretar la salida | 2 | Razonamiento: 2218; compacta: 1048 |

Los números de afirmación llevan el prefijo `AVeriTeC_train_`. Hubo etiquetas inventadas como
`Numerical`, `Causal` y `Quote Verification`. El esquema permitido sólo acepta `Boolean`,
`Extractive` y `Abstractive`.

Los nombres `schema` no significan decodificación restringida: se pide una llamada de función
y luego se valida. La propia corrida demuestra que esa petición no garantiza cumplimiento.
En varios fallos se guardó `raw=None`; por tanto no se puede atribuir el problema a truncamiento
ni determinar si hubo cero o varias llamadas sólo a partir de ese mensaje.

La unicidad publicada describe las preguntas aceptadas: los duplicados rechazados quedaron con
lista vacía. Tampoco la validez del enum demuestra que la etiqueta elegida sea semánticamente
correcta: se observó una pregunta de sí/no etiquetada como `Extractive`. Los tokens medios
subestiman el consumo real porque los registros con `usage` ausente se computaron como cero.

## Decisión actual y recomendaciones para continuar

Se recomienda **modelo base sin LoRA y prompt compacto como referencia de desarrollo**, sin
razonamiento por defecto. Combina el mayor F1 observado, 213/214 salidas válidas y menor coste
que el razonamiento. Esto no aprueba producción: queda un fallo de formato y falta evaluar
utilidad real. La ausencia de mejora del guiado es global; aún no hay resultados por tipo o
combinación de tipos que permitan descartarlo en subgrupos.

Orden de trabajo recomendado:

1. **Conservar la evidencia y hacer reproducible la evaluación.** Mantener intactos los intentos
   originales, descargar configuración, generaciones y resultados, y registrar sus hashes.
   Incorporar al generador y notebook un modo de evaluación de registros existentes que valide
   integridad, contabilice fallos como cero y muestre por separado tasa de éxito y calidad.
   Distinguir fin de generación, fin de evaluación y aprobación del contrato. No crear
   `COMPLETE` manualmente para ocultar rechazos.
2. **Mejorar el diagnóstico de formato.** Conservar la salida final o de función antes del parseo,
   el motivo de terminación y el consumo incluso si falla la validación. Mantener separado el
   razonamiento y evitar guardar su traza. Examinar el fallo compacto 1048 y probar por separado
   un parser más robusto o decodificación restringida compatible con el backend actual.
3. **Probar recuperación acotada.** Reintentar únicamente los fallos con una política fija de
   corrección del contrato, sin consultar las preguntas humanas. Registrar cada intento por
   separado, latencia, éxito inicial y éxito tras recuperación. No cambiar silenciosamente
   etiquetas ni inventar preguntas para pasar el validador. Un reintento no garantiza éxito.
4. **Definir qué ocurre si persiste el fallo.** Garantizar que ninguna salida inválida llegue al
   consumidor mediante validación y un estado explícito de error. Un JSON vacío puede ser
   sintácticamente válido, pero **no cumple el contrato de 2–5 preguntas** y no debe contarse como
   éxito. Si se exige entregar preguntas en todos los casos, hace falta evaluar un fallback
   adicional. Cero errores observados en una muestra tampoco garantiza cero fallos futuros.
5. **Revisar utilidad con humanos.** Seleccionar una muestra reproducible de desarrollo, incluyendo
   tipos simples y combinaciones; evaluar a ciegas relevancia, necesidades distintas, autonomía
   de cada pregunta, ausencia de presuposiciones y coherencia de `answer_type`. Reportar los
   casos seleccionados por errores por separado de la muestra aleatoria. No imponer cinco
   preguntas cuando bastan dos o tres.
6. **Medir por tipo y probar recuperación de evidencia.** Comparar compacto y guiado con tamaños
   de subgrupo e incertidumbre. Ejecutar búsquedas con presupuesto común y medir evidencia útil,
   redundancia, coste y utilidad para la verificación. Este paso puede mostrar beneficios que
   la similitud con preguntas humanas no detecta.
7. **Congelar y validar finalmente.** Elegir prompt, parser, presupuesto y recuperación usando
   sólo desarrollo. El conjunto reservado de 360 claims ya se utilizó en las corridas históricas
   de adaptadores: no es un conjunto nunca visto. No usarlo ahora para umbrales, ejemplos o
   selección de variantes; cualquier evaluación final debe declarar ese historial. No comparar
   directamente el F1 de estos 214 claims con cifras anteriores de los 360.

## Cómo retomar sin repetir la generación

Si Colab perdió la sesión, se perdieron las variables en memoria, no necesariamente los archivos
de Drive. Para evaluar basta montar Drive, cargar `inputs_dev.jsonl`, `gold_dev.jsonl` y las
generaciones de la ruta exacta, verificar IDs y parejas únicas, y aplicar la política de fallos
descrita arriba. El modelo generador no es necesario; la evaluación usa embeddings en CPU.

El resumen analizado se produjo con una celda alternativa de carga y la celda existente
`evaluate`. La celda original `load_gold` requiere `COMPLETE` y respuestas todas válidas;
no sirve sin cambios para esta corrida. La auditoría manual puede generarse después, pero su
mensaje original `decision_allowed` sólo comprueba que no sea un humo y no acredita aprobación.

Pendientes al cierre de este documento: integrar ese modo de evaluación en el código, probar
recuperación de formato, revisar por tipos y medir recuperación de evidencia. No se han ejecutado
esas mejoras ni nuevos entrenamientos como parte de esta actualización documental.

## Actualización: experimento solicitado de 4–5 preguntas

El historial anterior describe la corrida **2–5 del 30 de septiembre**; sus cifras no se han
recalculado ni sustituido. El generador y notebook locales ahora agregan tres variantes nuevas:
`typed_schema_4_5`, `typed_budget_4_5` y `typed_thinking_4_5`. Se conserva
`typed_schema_2_5` como control. La variante 4–5 pide cuatro preguntas distintas y una quinta
sólo si hay otra necesidad de investigación; combina las guías de todos los `claim_types` presentes
sin asignar una pregunta fija a cada etiqueta. Esto prueba el requisito de producto del usuario,
**no** una conclusión del EDA: la media humana en AVeriTeC train+dev es ~2,6 y cuatro puede
provocar relleno en afirmaciones sencillas.

El function calling nativo de Gemma 4 continúa siendo la primera ruta de salida estructurada, con
validación estricta posterior. No equivale a decodificación restringida. LangGraph puede orquestar
el nodo, pero no garantiza por sí mismo el JSON; si persisten los fallos observados, vLLM con
`response_format: json_schema` es una alternativa de backend a probar por separado. Las salidas
rechazadas quedan con `pred=[]` y puntúan cero, sin pasar al consumidor. `COMPLETE` ahora indica
que se **intentaron** todas las variantes, no que todas pasaron el contrato. El resumen registra
aceptaciones y rechazos. La ruta de la corrida nueva incorpora un hash de configuración y no
sobrescribe la corrida 2–5 anterior.

Las métricas nuevas agrupan F1/recall/precisión, validez, preguntas por claim y mezcla de
`answer_type` por tipo de afirmación; por combinación se indican los soportes y se marcan como
exploratorios los grupos con menos de 30 ejemplos. La referencia de mezcla procede únicamente de
train-fit y su distancia es **diagnóstica**, no un gate: `answer_type` describe la respuesta, no
todos los aspectos que una buena pregunta debe cubrir. El CSV de revisión humana ahora pide
marcar cobertura del aspecto pertinente a cada tipo y número de preguntas innecesarias. Sigue
pendiente medir recuperación de evidencia con el mismo presupuesto de búsquedas.

Estado de esta actualización: notebook regenerado, sintaxis y contrato local comprobados;
**sin nueva corrida GPU ni selección de ganador**. No se modificó el nodo QA de producción.

### Juez opcional de coherencia con Gemini Pro

Después de completar las generaciones y **antes** de abrir `gold_dev.jsonl`, el notebook ofrece
la celda `gemini_judge`. Está desactivada por defecto (`RUN_GEMINI_JUDGE=False`), por lo que no
hace llamadas ni genera cargos sin cambiar expresamente esa opción. Usa `GEMINI_API_KEY` desde
los secretos de Colab, `gemini-2.5-pro` por defecto y la salida JSON estructurada de la API.
No se escribe la clave en Drive ni en los resultados. El modelo es configurable; si se cambia,
deben revisarse acceso, precio y compatibilidad del esquema.

La primera pasada selecciona 24 claims con semilla 42 y compara, sobre los mismos IDs, las
variantes guiadas `typed_schema_2_5` y `typed_schema_4_5`: como máximo 48 solicitudes. Cambiar
`JUDGE_N_CLAIMS` y `JUDGE_MAX_REQUESTS` amplía voluntariamente el gasto. La muestra aleatoria
pequeña **no** garantiza soporte de todos los tipos ni representa la población completa. Cada
solicitud sólo contiene claim, lista de tipos y preguntas; el juez no ve el nombre de la variante,
el gold, las métricas ni la salida de la otra variante. Tampoco usa búsqueda web.

El juez puntúa de 1 a 5 coherencia, anclaje al claim, cobertura de aspectos, no redundancia,
buscabilidad y ajuste a los tipos; señala índices de preguntas innecesarias y problemas críticos.
Se guardan manifiesto, hash del prompt, evaluación, estado y metadatos de tokens. Los errores de
generación y de la API se distinguen: un error de juez **no** equivale a calidad cero. El resumen
da medias descriptivas y diferencia pareada sólo donde ambas respuestas fueron juzgadas. No se
convierte el promedio del juez en un gate ni se considera verdad de terreno. Una revisión humana
ciega de la misma muestra y una prueba de recuperación siguen siendo necesarias.

La API estructurada y los precios se documentan en
[Google AI: Structured outputs](https://ai.google.dev/gemini-api/docs/generate-content/structured-output)
y [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing). En una cuenta de pago,
las llamadas consumen tokens facturables; confirme su modalidad y límites antes de activar el juez.
