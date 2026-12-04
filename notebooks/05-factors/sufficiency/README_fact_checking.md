# Notebook 02: fact checking

Archivo: `02_validacion_fact_checking.ipynb`. Independiente del notebook 01; no lo sobrescribe.

Subir a `MyDrive/ltv-LoRa-adapters/factores/suficiencia/` y abrir con Colab, GPU y secreto HF_TOKEN.
Reutiliza los cuatro JSONL v1 de `MyDrive/ltv-LoRa-adapters/databases/suf/`; no requiere nuevas
subidas de datos ni ejecutar el notebook 01 antes. Aceptar la licencia del modelo con la cuenta
del token. Las instalaciones se hacen en Colab. Cada ejecución crea su propia carpeta de resultados.

## Qué prueba

- A: retrieval, QA y fact checking sobre los mismos pares pregunta/fragmento.
- B: las tres plantillas sobre afirmación/fragmento. Positivos asociados del gold y distractores de
  otros claims, uno aleatorio y otro elegido por proximidad léxica. Las etiquetas son proxies de
  recuperación, no evidencia de que un fragmento sea decisivo ni de que apoye o refute.
- C: cobertura por pregunta y claim, conservando casos Unanswerable y NEI. Compara umbrales
  fijados en train, cobertura total y oráculo. Es un diagnóstico con pool construido con gold,
  no un sistema de búsqueda web ejecutado.
- Auditoría: exporta una muestra sin scores para anotar evidencia decisiva, con los scores en
  otro archivo. Admite `fact_checking_auditoria_anotada.csv` en la carpeta de datos para evaluarla.

Resultados: `MyDrive/ltv-LoRa-adapters/outputs/suficiencia_fact_checking/<corrida>/`.
Archivo principal: `resultado_fact_checking_v2.json`. Incluye revisión exacta del modelo, versiones,
hashes de datos, umbrales, AUC/AP, bootstrap agrupado por claim, distribuciones y correlaciones.
También guarda scores de train/dev, candidatos derivados, cobertura y falsos positivos NEI.

## Límites

Dev ya se analizó antes: resultados exploratorios, confirmar en datos nuevos. Los fragmentos
actuales son respuestas humanas. Los negativos sintéticos pueden ser relevantes por accidente;
la revisión manual es necesaria. Para medir evidencia decisiva de verdad hay que completar esa
anotación. Mejorar A o B no demuestra que el sistema sepa parar. No se entrena LoRA ni se emite
un veredicto a partir del coseno. No hay caché reanudable entre corridas; sí scores parciales guardados.

## Reproducir y verificar localmente

```powershell
py -3 Notebooks/factores/suficiencia/generar_notebook_fact_checking.py --check-data
```

Todas las celdas Python se analizan sintácticamente al generar. `--check-data` ejecuta exactamente
la celda de preparación sobre los cuatro archivos reales y guarda los candidatos de B en
`data/processed/suf/fact_checking_v2/`. No carga modelos localmente.
