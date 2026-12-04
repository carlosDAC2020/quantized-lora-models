# Notebook 03: análisis conjunto AVeriTeC

Archivo: `03_validacion_conjunto_averitec.ipynb`.
Modelo generativo base: `google/gemma-4-E2B-it`, siguiendo la carga del notebook QA del proyecto.
No es EmbeddingGemma y no se entrena un adaptador. La inferencia se ejecuta en Colab con GPU.

## Subir a Drive

1. Notebook a `MyDrive/ltv-LoRa-adapters/factores/suficiencia/`.
2. Carpeta local `databases/suf/conjunto_v1/` completa a
   `MyDrive/ltv-LoRa-adapters/databases/suf/conjunto_v1/`.
3. Configurar el secreto `HF_TOKEN`, aceptar la licencia del modelo y seleccionar GPU.
4. Ejecutar las celdas. Por defecto usa los 500 claims dev; `LIMIT=10` permite un ensayo parcial.
   `LIMIT=None` restaura evaluación completa. Resultados de ensayos y corridas completas se separan.

El modelo recibe afirmación, preguntas y respuestas con IDs/URLs. Los archivos `gold_*.jsonl`
contienen etiquetas y justificaciones originales y se abren solo al evaluar, después de inferencia.
Se excluye la anotación `Unanswerable` del material visible. Las preguntas humanas sí aportan
información; esta prueba no equivale a un pipeline con preguntas generadas y recuperación real.

## Experimentos

- `full`: todas las respuestas disponibles, con su pregunta para conservar contexto.
- `no_answers`: conserva preguntas pero retira todas las respuestas; control de dependencia.
- `remove_one`: retira un bloque respondido elegido determinísticamente, sin consultar gold.
- `half`: conserva la mitad de los bloques respondidos.
- `LEAVE_EACH=True`, opcional: una retirada por cada bloque respondido.

La configuración predeterminada genera 2.000 tareas dev / 1.734 entradas distintas. La caché
comparte entradas idénticas y guarda cada generación. El tiempo depende de la GPU y generación;
no equivale al costo de los notebooks de embeddings. Usa carga 4-bit y falla explícitamente si
no hay GPU. No trunca contextos silenciosamente: marca `too_long` y lo cuenta como fallo.

## Salidas e interpretación

Carpeta: `MyDrive/ltv-LoRa-adapters/outputs/suficiencia_conjunto/<hash_config>/`.
Reanuda si coincide modelo/revisión, datos, prompt, versiones y parámetros.

- `resultado_conjunto.json`: exactitud, macro-F1, recall de las cuatro clases, matriz de confusión,
  fallos, cambios por retirada e intervalo pareado del contraste full/sin respuestas.
- `predicciones.jsonl`: decisiones y salidas originales por claim/variante.
- `generaciones.jsonl`: caché incremental.
- `auditoria_conjunto.csv`: revisión con justificación gold solo después de generar.
- `config.json`: trazabilidad.

La etiqueta original solo califica el conjunto completo. Una retirada no convierte automáticamente
el conjunto en NEI; los cambios se reportan como sensibilidad, no exactitud del subconjunto.
IDs de citas válidos no prueban apoyo semántico. La revisión de explicación y suficiencia del
subconjunto queda vacía para anotación; una revisión de IA debe identificarse como tal.
Buen desempeño tampoco prueba ausencia de memorización. Confirmar con datos nuevos y texto web.

## Regenerar localmente

```powershell
py -3 data/datasets/preparar_suf_conjunto.py
py -3 Notebooks/factores/suficiencia/generar_notebook_conjunto.py --check-data
```

Verificación realizada: preparación con archivos reales, separación de entradas/gold, ejecución de
la celda de datos y construcción de todos los prompts dev, compilación de las celdas Python.
El modelo no se ejecutó localmente; resultados pendientes de Colab.
