# Plan — Clase "LoRA y modelos cuantizados" (maestría)

Versión 4 · 2026-11-20 · Idioma: español, términos técnicos en inglés · Duración: 120 min

## Reglas de contenido

- **Resultados de los adaptadores: solo cifras del paper de triaje más reciente**
  (`papers/triaje/templates/GENERICO_CORTO_ES`, 15-nov-2026): adaptador contra el mismo modelo base con el mismo prompt.
  Nada de few-shot, costos, conjunto de selección (212), versiones antiguas ni reportes previos.
- **Solo los componentes del paper:** CW y CLF (adaptadores adoptados) y QA (adaptador no adoptado; se usa el base con
  prompt). No se muestran ni se mencionan los demás adaptadores del framework.
- **Hardware:** los adaptadores se entrenaron en Google Colab con una **NVIDIA L4 (24 GB)**.
- **Sin mediciones propias:** la clase no depende de ningún notebook. Las cifras de memoria de Gemma 4 E2B son
  **estimaciones** (ficha del modelo: 5,1 B parámetros; capas lineales: 2,34 B, contadas en un adaptador del proyecto;
  bitsandbytes solo cuantiza las capas lineales). Calidad, velocidad y rango bajo se citan de los papers de QLoRA y LoRA,
  del blog de Hugging Face sobre LLM.int8() y de los tamaños GGUF publicados del modelo. Los pesos de las diapositivas
  7 y 9 son simulados (t de Student) y así se rotulan.

## Hilo de la clase

> Ajustar completo Gemma 4 E2B pide del orden de 82 GB (estimación) y la GPU disponible es una L4 de 24 GB en Colab.
> ¿Cómo lo especializo para las decisiones del triaje sin reentrenarlo? ¿Y cuándo no vale la pena hacerlo?

Tres preguntas, tres actos: **¿cómo cabe?** (cuantización) · **¿cómo se especializa?** (LoRA / QLoRA) ·
**¿cuándo conviene?** (resultados del paper de triaje).

## Estructura (24 diapositivas + apéndice)

| # | Acto | Diapositiva | Interacción / animación | Fuente |
|---|---|---|---|---|
| 1 | Apertura (10') | Portada: "Especializar sin reentrenar" | Ajuste completo (≈ 82 GB, estimación) que no cabe en la L4 de 24 GB; QLoRA sí; encajan CW y CLF | estimación |
| 2 | | El triaje: tres decisiones | CW → CLF → QA con un solo modelo base, dibujado paso a paso | paper, introducción |
| 3 | | Tres preguntas guía | Quedan fijas como "mapa" en la barra de progreso | — |
| 4 | I · Cuantización (35') | ¿Dónde se va la memoria? | **Calculadora**: modelo × precisión × (pesos, gradientes, AdamW, activaciones) contra GPUs de 16/24/40/80 GB, con la L4 marcada; solo se cuantiza la parte lineal | ficha HF + estimación |
| 5 | | Formatos: fp32, bf16, fp16, int8, int4 | Cajas de bits (signo/exponente/mantisa) que se encogen | — |
| 6 | | Cuantizar = escalar y redondear | Fórmula absmax animada sobre un vector de 8 pesos | — |
| 7 | | Cada peso se "pega" a un nivel | **Snapping** con pesos simulados (t de Student) | simulación |
| 8 | | Por bloques: un outlier arruina la escala | Arrastras un outlier: escala global vs bloques de 64 | — |
| 9 | | NF4: niveles en los cuantiles de una normal | Histograma simulado + ocupación de niveles NF4 vs INT4 | simulación + paper QLoRA |
| 10 | | Double quantization | Contador de bits/peso: 4,5 → 4,127; ≈ 109 MB en E2B, ≈ 3 GB en 65 B | paper QLoRA + estimación |
| 11 | | ¿Cuánto ocupa y cuánto se pierde? | Memoria estimada (lineal vs embeddings) con la cuenta ingenua marcada; 2,34 B vs 2,76 B; tamaños GGUF; perplejidad y MMLU del paper QLoRA; velocidad de LLM.int8() | estimación + paper QLoRA + blog HF + GGUF |
| 12 | | Quiz 1 | 3 preguntas con revelado | — |
| 13 | II · LoRA (30') | Full fine-tuning: 16 bytes por parámetro | Bloques de VRAM que desbordan la L4; QLoRA ≈ 7 GB | estimación |
| 14 | | La idea: ΔW de bajo rango | **Morph** W → B, A → W' = W + (α/r)·BA | — |
| 15 | | ¿Qué matrices adapta LoRA? | Capa del decoder, 525 matrices (276 decoder + 249 torres), botones de r; k/v solo en 15 de 35 capas | estructura de un adaptador del proyecto |
| 16 | | r, α, dropout, capas lineales | Hiperparámetros del paper con *hover* que explica cada campo | paper, apéndice |
| 17 | | ¿Por qué basta un rango tan bajo? | Espectro ilustrativo: W de rango completo vs ΔW de rango 8; tabla 6 del paper LoRA (r = 1 ≈ r = 64) y amplificación 21,5× | ilustración + paper LoRA |
| 18 | | QLoRA = NF4 congelado + LoRA + AdamW paginado 8 bits | Flujo forward/backward con de-cuantización al vuelo | paper, apéndice + estimación (82 / 10,5 / 7 GB) + paper QLoRA (65 B: 780 → 48 GB) |
| 19 | | Servir: un base, adaptador encendido o apagado | `disable_adapter()`; 3 copias en bf16 (30,6 GB) vs base + 2 adaptadores (10,3 GB) | estimación + paper LoRA |
| 20 | III · Paper de triaje (30') | Un base; el adaptador se enciende por tarea | Cartuchos CW, CLF (adoptados) y QA (no adoptado) sobre el base; salidas base vs adaptador | paper, tabla de ejemplos |
| 21 | | ¿Ajustar o instruir? | Pestañas CW / CLF / QA con cifras base vs adaptador; CW por fuente, CLF por tipo, QA F1 vs preguntas distintas | paper, secciones 4–6 |
| 22 | | Cuando el adaptador falla | Tuits de COVID-19: recall 0,506 → 0,195; CLF se apoya en «evento o propiedad» (causal 19/54 vs 29/54; postura 5/29 vs 13/29) | paper, secciones 4, 5 y discusión |
| 23 | | Lo que el F1 no ve | QA: 56,7 % preguntas distintas, 237/360 con repetición, 10,0 % genéricas, 1,1 % de sí/no; repetir la afirmación dos veces da F1 0,590 | paper, sección 6 |
| 24 | Cierre (15') | Conclusión y recomendaciones + quiz final | Respuesta cerrada → ajustar; abierta → instruir; probar CW en cada fuente nueva; ordenar, no descartar | paper, discusión |
| A1–A3 | Apéndice | Quiz final · código mínimo de QLoRA · referencias | Quiz con revelado; código resaltado por bloques | paper + notebooks de entrenamiento del proyecto |

Momentos en vivo: calculadora de memoria, snapping y outlier arrastrable, quiz 1, botones de r, encender y apagar el adaptador, quiz final.

## Sistema visual

**Concepto: "cuaderno de laboratorio".** Claro por defecto (papel cálido con retícula de puntos), oscuro con la tecla T.

| Rol | Claro | Oscuro | Se usa para |
|---|---|---|---|
| Base congelada (W) | `#64748B` | `#94A3B8` | pesos del modelo base, el sistema "base" |
| LoRA (A, B, ΔW, adaptador) | `#5B4FD6` | `#A39CF4` | todo lo que se entrena, el sistema "adaptador" |
| Bits / cuantización | `#B8700A` | `#F2B544` | niveles, bits, escalas |
| Acierto | `#0F8A6A` | `#4FD1A5` | métricas que mejoran, "se acepta" |
| Error / pérdida | `#D2543A` | `#F08B6E` | error de cuantización, caídas, "no se adopta" |

Tipografía embebida: Space Grotesk (títulos), Inter (texto), JetBrains Mono (números y código, `tabular-nums`).

## Animaciones

El movimiento explica una transformación; 300–600 ms; respeta `prefers-reduced-motion`; tecla R para repetir.
Snapping, morph de matrices, bloques de VRAM, cajas de bits, contadores, cartuchos sobre el base, revelado por
fragmentos, transición entre actos.

## Funciones

← → / espacio (paso a paso) · T tema · P presentador (notas, cronómetro, siguiente) · O vista general · B negro ·
F pantalla completa · R repetir · Ctrl+P a PDF. Enlaces directos `#/n/paso`.

## Arquitectura

Un `index.html` autocontenido (sin CDN, funciona sin internet). Las estimaciones se calculan en el propio JS (bloque `E2B` /
`EST`); fuente editable en `presentacion/_fuente/` (`python build.py` reconstruye `index.html`).

## Pasos

1. Prototipo de 5 diapositivas (1, 7, 14, 20, 21): hecho y corregido con las reglas de arriba.
2. Las 24 diapositivas + apéndice A1–A3, con notas del presentador: hecho (18-nov-2026).
3. Sin notebook (20-nov-2026): portada, 4, 7, 9, 10, 11, 13, 15, 17, 18 y 19 pasan a estimaciones y cifras de papers; guion actualizado.
4. Pendiente: ensayo en proyector 1080p.
