# Guion de la clase · LoRA y modelos cuantizados

Qué decir en cada diapositiva de `index.html`, en lenguaje sencillo, siguiendo el hilo del paper de triaje.
Duración total: unos 120 minutos (108 de exposición y unos 12 para preguntas al final).

## Cómo usar este guion

- **→** marca cuándo avanzar un paso con la flecha o la barra espaciadora. Cada diapositiva revela su contenido por pasos.
- Cada diapositiva trae: **la idea clave** (si solo dices una cosa, que sea esa), **qué decir**, una **imagen para explicarlo**, a veces una **pregunta al grupo** y la **transición** a la siguiente.
- Los tiempos son orientativos. Si vas tarde, recorta en las diapositivas 5, 10 y 15; no en las 13, 19 y 20.
- Las cifras de memoria de Gemma 4 E2B son **estimaciones**: parten de la ficha del modelo (5,1 B parámetros) y de la estructura de un adaptador del proyecto (2,34 B de pesos en capas lineales). Las de calidad, velocidad y rango bajo vienen de los papers de QLoRA y LoRA y del blog de Hugging Face sobre LLM.int8(). Dilo así en clase: "según mi estimación" o "según el paper de...".
- Antes de empezar: abre `index.html`, pulsa **P** para la vista de presentador (notas y cronómetro) y **F** para pantalla completa.

| Bloque | Diapositivas | Minutos |
|---|---|---|
| Apertura | 1–3 | 10 |
| Acto I · Cuantización | 4–11 | 31 |
| Acto II · LoRA y QLoRA | 12–18 | 30 |
| Acto III · Paper de triaje | 19–22 | 30 |
| Cierre | 23, A1–A2 | 7 |
| Preguntas abiertas | A2 proyectada | 12 |

---

## Apertura

### 1 · Especializar sin reentrenar · 3 min

**Idea clave:** entrenar un modelo completo no cabe en la GPU que tenemos; hoy vemos cómo sí se puede especializar.

**Qué decir**

> "Hoy les cuento cómo especializar un modelo de lenguaje sin reentrenarlo entero, con un caso real: mi trabajo de maestría. El modelo es Gemma 4 E2B, de Google: un modelo abierto y pequeño, de 5,1 mil millones de parámetros. Los adaptadores los entrené en Google Colab, con una GPU NVIDIA L4 de 24 GB."

**→** (aparece el bloque rojo que se sale del recuadro)

> "Si quisiera ajustar todos los pesos del modelo, necesitaría del orden de 82 GB. Es una estimación: 16 bytes por parámetro, y todavía sin contar las activaciones. La L4 tiene 24. No cabe ni de cerca."

**→** (el bloque se encoge: QLoRA)

> "Con QLoRA, las capas lineales del modelo se guardan en 4 bits y quedan congeladas. Solo se entrena una pieza pequeña. Mi estimación: unos 7 GB. Ahora sí cabe, y sobra espacio para las activaciones."

**→** (encajan los cartuchos CW y CLF)

> "Y encima van los adaptadores, uno por tarea. En el paper se quedaron dos."

**Imagen para explicarlo:** es como querer reescribir un libro de mil páginas cuando solo necesitas añadirle unas notas al margen.

**Pregunta al grupo:** "¿Quién ha hecho fine-tuning completo de un modelo? ¿Con qué GPU?"

**Transición:** "Antes de la técnica, el problema que queríamos resolver."

---

### 2 · Antes de verificar, hay que decidir qué verificar · 4 min

**Idea clave:** el triaje son tres decisiones en orden, y todas las toma el mismo modelo.

**Qué decir**

> "En una sala de redacción llegan muchas más afirmaciones de las que se pueden verificar. Antes de investigar hay que hacer triaje, igual que en urgencias: decidir qué se atiende y cómo."

**→** CW

> "Primera decisión: ¿merece verificarse? Una afirmación lo merece si es de interés público y además se puede comprobar con evidencia. Ojo: los dos errores no cuestan lo mismo. Si el sistema descarta una afirmación que sí importaba, nunca llega a un verificador. Si deja pasar una que no importaba, solo se pierde un rato de revisión."

**→** CLF

> "Segunda: ¿de qué tipo es? Usamos los cinco tipos de AVeriTeC: evento o propiedad, numérica, causal, verificación de cita y postura. Una afirmación puede tener varios a la vez."

**→** QA

> "Tercera: ¿qué hay que averiguar? El modelo convierte la afirmación en preguntas concretas que un verificador buscaría. Todavía no busca evidencia ni da un veredicto: prepara la investigación."

**→** (aparece la barra del modelo base)

> "Las tres decisiones las toma un solo modelo, Gemma 4 E2B. La pregunta del paper es simple: en cada paso, ¿vale la pena entrenar un adaptador o basta con darle buenas instrucciones al modelo?"

**Transición:** "Para responder eso necesitamos tres cosas."

---

### 3 · Tres preguntas para hoy · 3 min

**Idea clave:** la clase tiene tres actos y cada uno responde una pregunta.

**Qué decir**

> **→** "Uno: ¿cómo cabe? Cuantización: guardar los pesos con menos bits."
> **→** "Dos: ¿cómo se especializa? LoRA y QLoRA: congelar el modelo y entrenar una corrección pequeña."
> **→** "Tres: ¿cuándo conviene? Los resultados del paper: adaptador contra modelo base, con las mismas instrucciones."

> "La barra de abajo les va a mostrar en qué acto estamos."

**Transición:** "Empecemos por la memoria: ¿dónde se va?"

---

## Acto I · Cuantización

### 4 · ¿Dónde se va la memoria? · 5 min

**Idea clave:** lo que hace imposible entrenar no son los pesos sino todo lo que hay que guardar para entrenarlos.

**Qué decir**

> "Esta calculadora solo cuenta pesos y estado de entrenamiento. No cuenta activaciones ni caché, así que la realidad siempre pide un poco más."

> "Para usar el modelo, en inferencia y en bf16, son 2 bytes por parámetro: 5,1 mil millones por 2 da unos 10,2 GB. En la L4 cabe sin problema."

**→** Ajuste completo

> "Para entrenarlo todo, por cada parámetro hay que guardar el peso, su gradiente, una copia de precisión y dos números que usa el optimizador Adam: 16 bytes en total. Son 82 GB. No cabe ni en una A100 de 80."

**→** LoRA

> "Con LoRA, el modelo queda congelado: no necesita gradientes ni optimizador. Solo el adaptador paga esos 16 bytes. Con r = 8 en todas las capas lineales son unos 19 millones de parámetros, el 0,37 % del modelo. Total: unos 10,5 GB."

**→** QLoRA

> "Y con QLoRA, además, las capas lineales se guardan en 4 bits. Pero ojo: en Gemma 4 E2B solo 2,3 de los 5,1 mil millones de parámetros están en capas lineales. El resto son embeddings, y bitsandbytes los deja en 16 bits. Por eso queda en unos 7 GB y no en 3. Lo vemos en detalle en la diapositiva 11."

**Imagen para explicarlo:** leer un libro es barato; editarlo exige tener el original, el borrador, las correcciones y dos libretas de notas, todo a la vez.

**Pregunta al grupo (en vivo):** cambia el modelo a 13 B o 70 B y pregunta "¿con qué GPU entrenarían esto?". En esos modelos genéricos los embeddings pesan poco, así que el 4 bits sí se acerca a la cuarta parte.

**Transición:** "¿Y qué significa guardar un número con menos bits?"

---

### 5 · Menos bits: menos rango o menos precisión · 4 min

**Idea clave:** cada formato reparte sus bits entre rango (qué tan grande puede ser el número) y precisión (cuántos decimales conserva).

**Qué decir**

> "Un número en punto flotante tiene tres partes: el signo, el exponente, que da el rango, y la mantisa, que da la precisión. fp32 usa 32 bits y es la referencia."

**→** bf16 y fp16

> "bf16 usa 16 bits. Conserva los 8 bits de exponente de fp32, así que tiene el mismo rango, pero solo 7 de mantisa: menos precisión. Escriban 0,1: en bf16 queda 0,1000977, un error de 0,1 %."

> "fp16 hace lo contrario: más mantisa, pero solo 5 bits de exponente. Escriban 70 000: en fp16 se vuelve infinito. En bf16 no. Por eso hoy se entrena en bf16: es preferible perder decimales a que un número se desborde."

**→** INT8 e INT4

> "INT8 e INT4 ni siquiera tienen exponente: son enteros, de −128 a 127 o de −8 a 7. ¿Cómo guardo 0,1 en un entero? Necesito una escala."

**Transición:** "Esa escala es la idea central de la cuantización."

---

### 6 · Cuantizar es escalar y redondear · 4 min

**Idea clave:** se busca el valor más grande, se estira todo para que quepa en los enteros disponibles y se redondea.

**Qué decir**

> "Tenemos ocho pesos en bf16."

**→**

> "El más grande en valor absoluto es −1,31. A ese número le decimos absmax, y es el que define la escala: con INT8 tenemos hasta 127, así que multiplicamos todo por 127 / 1,31."

**→**

> "Multiplicamos y redondeamos. Ahora guardamos ocho enteros de 8 bits y un solo número extra: el absmax."

**→**

> "Para usar los pesos se hace la operación inversa: el entero, por absmax, dividido entre 127. La diferencia con el original es el error de cuantización. Con INT8 es muy pequeño: en promedio, 0,002."

**En vivo:** pulsa INT4. "Con solo 15 niveles, el error crece mucho."

**Imagen para explicarlo:** es como ajustar la escala de una báscula al objeto más pesado de la mesa. Funciona bien mientras ninguno sea desproporcionado.

**Transición:** "Veamos esto con pesos reales de Gemma."

---

### 7 · Cada peso se «pega» al nivel más cercano · 4 min

**Idea clave:** cuantizar es obligar a cada peso a escoger entre unos pocos valores posibles.

**Qué decir**

> "Estos son 64 pesos de un bloque, simulados con la forma que suelen tener los pesos de una red, y ya divididos por su absmax, así que todos quedan entre −1 y 1. Siempre hay uno que toca el borde: el que definió la escala."

**→** niveles INT4

> "INT4 ofrece 15 niveles, igualmente espaciados. Fíjense en que casi todos los pesos están cerca de cero, y ahí hay pocos niveles."

**→** se pegan

> "Cada peso salta al nivel más cercano. Las barras rojas son lo que se pierde."

**→** NF4

> "NF4 mueve los niveles: los pone más juntos cerca de cero, donde están los pesos. Con los mismos 4 bits, el error baja: en este ejemplo, de alrededor del 14 % con INT4 a alrededor del 10 % con NF4."

**En vivo:** prueba INT8 (el error casi desaparece) e INT2 (solo 3 niveles: casi todo se aplasta en cero).

**Transición:** "¿Y por qué la escala se calcula por bloques de 64 y no una sola para toda la matriz?"

---

### 8 · Un outlier arruina la escala de todos · 4 min

**Idea clave:** un solo peso enorme deja sin resolución a todos los demás; con una escala por bloque, el daño se queda en su bloque.

**Qué decir**

> "Aquí hay 64 pesos normales con una sola escala para todos. INT4 los representa razonablemente."

**→** aparece el outlier

> "Ahora un peso es 12 veces más grande que el resto. La escala la fija él, y los demás quedan casi todos en cero. En este ejemplo, el error sobre los pesos normales sube por encima del 90 %."

**→** escala por bloque

> "Si cada bloque de 16 pesos tiene su propia escala, solo sufre el bloque del outlier; los otros tres siguen bien. bitsandbytes hace exactamente esto, con bloques de 64. Por eso cada bloque guarda su absmax."

**Imagen para explicarlo:** una foto de grupo con alguien de 2,20 m. Si encuadras para que quepa él, todos los demás salen diminutos. Mejor tomar fotos por grupos.

**En vivo:** mueve el deslizador. Si te preguntan: los LLM sí tienen outliers reales en ciertas dimensiones, y LLM.int8() los separa y los calcula en 16 bits.

**Transición:** "Ya sabemos dónde poner la escala. Ahora: ¿dónde poner los niveles?"

---

### 9 · NF4: niveles donde están los pesos · 4 min

**Idea clave:** los pesos, divididos por su absmax, se parecen a una campana de Gauss; NF4 reparte sus 16 niveles según esa campana.

**Qué decir**

> "Este histograma muestra pesos normalizados por bloque, simulados con la forma típica de una red, con una curva normal encima. Los picos en los extremos son el peso de cada bloque que define la escala."

**→** INT4

> "INT4 reparte sus niveles a la misma distancia. Los de los extremos casi no se usan: son bits desperdiciados. Miren las barras de la derecha: el uso es muy desigual."

**→** NF4

> "NF4 pone los niveles en los cuantiles de la normal: más juntos en el centro. Así cada nivel se usa con una frecuencia parecida. Eso se mide con la entropía, y cuanto más se acerca a 4 bits, mejor se aprovechan. El error relativo también baja."

**Detalle, si preguntan:** NF4 es asimétrico (7 niveles negativos y 8 positivos) para tener un cero exacto.

**Imagen para explicarlo:** una regla con más marcas donde más se mide.

**Transición:** "Queda un detalle: esas escalas por bloque también ocupan memoria."

---

### 10 · Double quantization · 3 min

**Idea clave:** también se pueden cuantizar las escalas; se ahorra un poco por peso, y eso se multiplica por miles de millones de pesos.

**Qué decir**

> "Un bloque NF4 son 64 índices de 4 bits más un absmax de 32 bits: 4,5 bits por peso. Ese medio bit extra es la escala."

**→**

> "QLoRA guarda los absmax en 8 bits, en grupos de 256 bloques, con una sola constante de 32 bits por grupo. Quedan 4,127 bits por peso."

**→**

> "Son 0,373 bits menos por peso. En las capas lineales de Gemma 4 E2B eso son unos 109 MB. Según el paper de QLoRA, en un modelo de 65 B son unos 3 GB. Es la configuración del paper de triaje: NF4 con doble cuantización y cálculo en bf16."

**Imagen para explicarlo:** comprimir también las notas al margen.

**Transición:** "Con todo esto, ¿cuánto ocupa de verdad nuestro modelo, y cuánto se pierde?"

---

### 11 · ¿Cuánto ocupa y cuánto se pierde? · 5 min

**Idea clave:** cuantizar ahorra memoria y casi no cambia la calidad, pero no todo el modelo se cuantiza y no siempre acelera.

**Qué decir**

> "Primero, mi estimación para Gemma 4 E2B: en bf16 son unos 10,2 GB; en INT8, unos 7,9; en NF4 con doble cuantización, unos 6,7. La marca negra es la cuenta ingenua: 5,1 mil millones por 4 bits darían 2,6 GB. No coincide."

**→** ¿por qué no baja a la cuarta parte?

> "bitsandbytes solo cuantiza las capas lineales. En Gemma 4 E2B son 2,34 mil millones de pesos: 1,88 en el decoder, 0,31 en la torre de audio y 0,15 en la de visión. Los otros 2,76 mil millones son embeddings, sobre todo las Per-Layer Embeddings, y se quedan en 16 bits. Otros formatos sí cuantizan los embeddings: los archivos GGUF publicados de este modelo pesan 5,0 GB en 8 bits y 3,3 GB en 4 bits."

**→** ¿cuánto se pierde?

> "Para la calidad me apoyo en el paper de QLoRA. Con 4 bits, el tipo de dato importa: la perplejidad media baja de 34,34 con Int4 a 27,41 con NF4 y doble cuantización. Y al ajustar modelos LLaMA de 7 B a 65 B, el MMLU medio con NF4 fue 53,1, prácticamente igual a los 53,0 de bf16."

**→** ¿y la velocidad?

> "Según el blog de Hugging Face, BLOOM-176B con LLM.int8() fue entre 15 y 23 % más lento que en fp16, y en modelos pequeños la diferencia fue mayor. Hay que des-cuantizar en cada multiplicación. Cuantizar ahorra memoria, no necesariamente tiempo."

**Transición:** "Ya cabe. Ahora: ¿cómo lo especializamos sin tocar sus pesos?"

---

## Acto II · LoRA y QLoRA

### 12 · Ajuste completo: 16 bytes por cada parámetro · 4 min

**Idea clave:** entrenar todo cuesta 16 bytes por parámetro; QLoRA hace que el modelo base no pague casi nada de eso.

**Qué decir**

> "Un solo parámetro: ¿cuántos bytes hay que guardar para entrenarlo?"

**→** "2 bytes del peso en bf16 y 2 de su gradiente."

**→** "Adam guarda además una copia en fp32 (4 bytes) y dos promedios, m y v (4 y 4). Total: 16 bytes."

**→** "Por 5,1 mil millones de parámetros: 81,6 GB. Más de tres veces la L4, y faltan las activaciones."

**→** "Con QLoRA, el modelo base congelado no tiene gradientes ni optimizador, y sus capas lineales se guardan en NF4. Solo los 19 millones de parámetros del adaptador pagan los 16 bytes. Mi estimación: unos 7 GB."

**Transición:** "¿Y qué es exactamente ese adaptador?"

---

### 13 · LoRA: el cambio cabe en dos matrices delgadas · 6 min (la diapositiva más importante del acto)

**Idea clave:** no se toca W; se aprende una corrección ΔW = B·A con muy pocos parámetros.

**Qué decir**

> "Esta es W, la matriz de pesos de una capa, por ejemplo la que calcula las queries en la atención. Está congelada; en QLoRA, además, está en 4 bits."

**→** aparecen A y B

> "LoRA agrega dos matrices delgadas: A, de r por d, y B, de d por r. Solo esas se entrenan. Al empezar, B vale cero, así que el modelo arranca siendo exactamente el original."

**→** ΔW

> "Su producto es una matriz del mismo tamaño que W, pero de rango r. Miren las franjas: no es ruido libre, solo tiene r direcciones de cambio."

**→** se suma

> "Se suma a W con una escala α/r. En el paper, r = 8 y α = 16, así que la escala es 2. Después se puede fusionar con W o dejar aparte para intercambiarla."

**En vivo, con el deslizador:** con d = 2048 y r = 8, la matriz completa tiene 4,2 millones de parámetros y LoRA entrena 32 768: el 0,8 %. Aun con r = 64, es poco más del 6 %.

**Imagen para explicarlo:** post-its pegados en un libro de texto. No reescribes el libro; pegas notas pequeñas donde hace falta, y puedes quitarlas o cambiarlas.

**Pregunta al grupo:** "¿Por qué creen que B empieza en cero y no al azar?" (Para no alterar el modelo antes de entrenar.)

**Transición:** "¿En cuáles matrices del modelo ponemos estas notas?"

---

### 14 · ¿Qué matrices adapta LoRA? · 4 min

**Idea clave:** «todas las capas lineales» significa un par A, B junto a cada matriz de atención y de MLP, en cada una de las 35 capas.

**Qué decir**

> "Una capa del decoder tiene atención (q, k, v y o) y un MLP (gate, up y down). Gemma 4 E2B repite esta capa 35 veces."

**→**

> "Con `target_modules = all-linear`, cada una de esas matrices recibe su propio adaptador. Gemma 4 tiene además dos proyecciones propias de las Per-Layer Embeddings, y all-linear también las toma. Normas, embeddings y la capa de salida quedan fuera."

> "Un detalle curioso: k_proj y v_proj existen solo en 15 de las 35 capas, porque las últimas capas reutilizan las keys y values de capas anteriores."

**→**

> "Un adaptador r = 8 sobre este modelo toca 525 matrices: 276 del decoder y 249 de las torres de audio y visión, que all-linear también incluye. Son unos 19 millones de parámetros, el 0,37 % del modelo, y el archivo pesa unos 76 MB en fp32."

**En vivo:** botones de r: los parámetros crecen en línea recta con r. Con r = 64 serían unos 152 millones, todavía menos del 3 %.

**Transición:** "Veamos la receta completa del paper."

---

### 15 · La receta del paper, campo por campo · 4 min

**Idea clave:** la configuración es la típica de QLoRA, igual para los tres adaptadores; QA probó variantes.

**Qué decir** (puedes hacer clic en cualquier fila)

> **→** "Modelo base: Gemma 4 E2B en NF4, con doble cuantización y cálculo en bf16."
> **→** "Rango 8, α 16 (la corrección se escala por 2), dropout 0,05, en todas las capas lineales."
> **→** "Optimizador AdamW paginado en 8 bits: sus estados ocupan menos y se pasan a la CPU si la GPU se llena. Lote efectivo de 16 y tasa de aprendizaje constante de 2e-4."
> **→** "Lo que cambia por tarea: una época (QA probó tres en una corrida), la longitud de secuencia según el prompt (640, 832 o 1.216 tokens), la semilla y el sobremuestreo de los tipos escasos en CLF."

**Transición:** "¿Por qué funciona algo tan pequeño, con rango 8?"

---

### 16 · ¿Por qué basta un rango tan bajo? · 4 min

**Idea clave:** una matriz de pesos necesita casi todas sus direcciones; el cambio para una tarea, no.

**Qué decir**

> "Los valores singulares dicen cuántas direcciones usa una matriz. Esta gráfica es una ilustración. La curva gris es una matriz de pesos: baja despacio, usa casi todas sus direcciones. No se puede comprimir a rango 8 sin perder mucho."

**→**

> "La curva azul es una corrección LoRA: tiene exactamente r valores distintos de cero, y después nada."

**→** (la evidencia del paper original de LoRA)

> "¿Y alcanza con tan poco? Los autores de LoRA lo probaron en GPT-3, de 175 mil millones de parámetros, adaptando las matrices de queries y values. Con r = 1 obtuvieron 73,4 en WikiSQL y 91,3 en MultiNLI. Con r = 64, 73,5 y 91,4: prácticamente lo mismo. Ellos mismos concluyen que un rango de uno basta para esas dos matrices."

> "Y miraron qué aprende ΔW: no repite las direcciones principales de W, sino que amplifica direcciones que W tiene pero no enfatiza. Con r = 4, las amplifica unas 21,5 veces. La hipótesis de LoRA no es que el modelo sea de bajo rango, sino que el cambio que necesita una tarea lo es."

**Imagen para explicarlo:** un ecualizador. No rehaces la canción; subes unas pocas perillas que ya estaban ahí pero bajas.

**Transición:** "Juntemos las dos ideas: cuantización y LoRA."

---

### 17 · QLoRA: base en 4 bits, adaptador en bf16 · 5 min

**Idea clave:** el modelo base viaja en 4 bits y se des-cuantiza al vuelo; los gradientes solo actualizan A y B.

**Qué decir**

> "Camino de ida por el modelo base: W está guardada en NF4. Para multiplicar, se des-cuantiza a bf16 en ese momento y después se descarta."

**→**

> "Camino de ida por el adaptador: la entrada pasa por A y por B, en bf16, y el resultado se suma con la escala α/r."

**→** (flechas rojas)

> "Camino de vuelta: el gradiente atraviesa la base, porque tiene que llegar a las capas anteriores, pero no se guarda para W. Solo A y B se actualizan, con AdamW paginado en 8 bits."

**→**

> "El costo, estimado para Gemma 4 E2B y sin activaciones: ajuste completo, unos 82 GB; LoRA sobre el modelo en bf16, unos 10,5; QLoRA, unos 7. En el paper de QLoRA, ajustar un modelo de 65 B pasó de más de 780 GB a menos de 48. Eso es lo que permite entrenar en una L4."

**Imagen para explicarlo:** el libro está fotocopiado en baja resolución (4 bits) y las notas al margen, en alta (bf16).

**Transición:** "Ya entrenamos. ¿Cómo se usa después?"

---

### 18 · Servir: fusionar o encender y apagar · 4 min

**Idea clave:** con varias tareas conviene una sola copia del modelo base y adaptadores que se encienden y se apagan.

**Qué decir**

> "Opción A: fusionar. Se calcula W + (α/r)·B·A y queda un modelo normal. El paper de LoRA lo destaca: fusionado, no agrega latencia. Pero si tienes varias tareas, tienes varios modelos completos. Y con la base en 4 bits, primero hay que des-cuantizarla."

> "Opción B: dejar el adaptador aparte. Una sola copia del base en memoria, y cada tarea enciende el suyo o usa el base solo."

**→** código

> "En PEFT es una línea: `from_pretrained` lo enciende y `disable_adapter()` lo apaga y devuelve exactamente el modelo base."

**→**

> "Para el triaje, la cuenta en bf16: fusionar CW y CLF y usar el base para QA son tres copias del modelo, unos 30,6 GB. Un base con dos adaptadores: unos 10,3 GB, porque cada adaptador pesa unos 38 MB. Por eso el paper de LoRA reporta que el checkpoint de GPT-3 175B pasó de 350 GB a 35 MB."

**Imagen para explicarlo:** un cuerpo de cámara con lentes intercambiables.

**Transición:** "Ahora sí, el paper: ¿cuándo conviene ajustar?"

---

## Acto III · Paper de triaje

### 19 · Un modelo base; el adaptador se enciende por tarea · 7 min

**Idea clave:** el mismo modelo, con y sin adaptador, responde distinto, y no siempre mejor.

**Qué decir**

> "Estas son salidas reales que guardamos para el paper: el modelo base y el adaptador, con el mismo prompt. Las afirmaciones están en inglés porque vienen de AVeriTeC."

**→** CW

> "'The Trump administration built the greatest economy in the history of the world.' En AVeriTeC todas las afirmaciones son verificables. El modelo base dice false; con el adaptador dice true. Mismo prompt: la diferencia solo puede venir del entrenamiento."

**→** CLF

> "Otra afirmación: Sean Connery le escribió una carta a Steve Jobs negándose a salir en un comercial de Apple. Los dos aciertan: evento o propiedad. En un solo ejemplo no se ve el valor del adaptador. En 491 afirmaciones, el base deja 77 respuestas ilegibles y el adaptador ninguna."

**→** QA

> "Y aquí el adaptador falla. Pregunta 'What is the claim?', que no sirve para buscar nada, y repite la misma pregunta dos veces. El base escribe cuatro preguntas distintas. ¿Y qué preguntaron las personas? Dónde se publicó primero y qué tipo de sitio es Scoopertino, que es un sitio satírico. Ese era el punto."

**→**

> "Resultado del paper: CW y CLF con adaptador; QA con el modelo base y un buen prompt."

**Transición:** "Veamos los números detrás de esos tres veredictos."

---

### 20 · ¿Ajustar o instruir? Depende de la tarea · 10 min (la diapositiva central)

**Idea clave:** ajustar ayuda cuando la respuesta es corta y cerrada; cuando es abierta, basta con instruir.

**Qué decir**

**CW (paso 0)**

> "En 10.130 afirmaciones de prueba, el F1 de la clase verificable pasa de 0,679 a 0,806. Y no es que el adaptador cambie un error por otro: bajan los dos. Pierde 696 afirmaciones verificables menos (1.203 frente a 1.899) y da 112 falsas alarmas menos."

> "Cambien a Recall y miren por fuente. Gana mucho en los debates de CheckThat (de 0,368 a 0,614) y en AVeriTeC (de 0,686 a 0,931). Pero en los tuits de COVID-19, que no estaban en el entrenamiento, el recall cae de 0,506 a 0,195. Veredicto: se adopta, con cuidado."

**→ CLF**

> "El adaptador es más fiable, no solo más acertado. La coincidencia exacta, es decir, acertar todos los tipos a la vez, pasa de 0,356 a 0,609, y ninguna respuesta es ilegible. Mejora en evento, numérica y cita. En causal y postura casi no cambia. Se adopta."

**→ QA**

> "Este gráfico cruza dos cosas: el F1 contra las preguntas humanas y cuántas preguntas son distintas. El criterio de aceptación, fijado antes de entrenar, es la zona verde: F1 por encima del base y al menos 90 % de preguntas distintas. Las cuatro corridas del adaptador quedan lejos, entre 51 y 57 %. Empata en F1 (0,610 frente a 0,605, una diferencia que no es significativa), pero no se adopta."

**→ Resumen**

> "La conclusión del paper: si la tarea termina en una respuesta corta y cerrada, ajustar compensa. Si la respuesta es abierta, basta con instruir al modelo base."

**Pregunta al grupo:** "¿Por qué creen que el adaptador aprende bien a clasificar y mal a generar preguntas?"

**Transición:** "Miremos con más cuidado dónde falla."

---

### 21 · Cuando el adaptador falla · 6 min

**Idea clave:** los promedios esconden los fallos; hay que mirar por fuente y por tipo.

**Qué decir**

> "Primer caso: los tuits de COVID-19. No aparecían en el entrenamiento, y el adaptador de CW casi no marca nada: el recall cae de 0,506 a 0,195 y el F1, de 0,572 a 0,308."

**→**

> "Segundo, MultiCW, que engaña al revés. El recall baja, pero por 178 afirmaciones positivas que fueron generadas, no escritas por personas. En las 730 escritas por personas, el adaptador mejora: el F1 pasa de 0,524 a 0,745. Antes de concluir algo, hay que mirar de qué está hecho el conjunto."

**→**

> "En CLF, el adaptador se apoya en la clase más frecuente: le asigna 'evento o propiedad' al 96 % de las causales y al 93 % de las de postura. Acierta la causal en 19 de 54 (el base, en 29) y la postura en 5 de 29 (el base, en 13). ¿Es un error o lo que haría una persona? Solo se sabe comparando con anotadores."

**→**

> "La lección del paper: el adaptador hereda los límites de sus datos. Úsenlo con afirmaciones parecidas a las de su entrenamiento, prueben CW en una muestra etiquetada de cada fuente nueva y usen el triaje para ordenar, no para descartar."

**Transición:** "Y en QA había otra trampa: la métrica misma."

---

### 22 · Lo que el F1 no ve · 6 min

**Idea clave:** una métrica de similitud se puede engañar; hay que mirar cómo son las salidas.

**Qué decir**

> "Por similitud con las preguntas humanas, empate: 0,605 el base y 0,610 el adaptador."

**→**

> "Ahora un experimento tonto: en vez de preguntas, devolver dos veces el texto de la afirmación. Saca 0,590, casi lo mismo, sin preguntar nada. Si una métrica premia eso, no basta."

**→** perfil

> "Por eso miramos cómo son las preguntas. El adaptador escribe casi tantas como las personas (2,73 frente a 2,78 por afirmación), pero solo el 56,7 % son distintas, frente a 99,4 % del base y 98,6 % de las personas. Repite una pregunta en 237 de 360 afirmaciones. El 10 % son genéricas, del tipo 'What is the claim?'. Y casi no hace preguntas de sí o no: 1,1 %, cuando las personas hacen 21,4 %."

**Imagen para explicarlo:** un estudiante que en el examen copia el enunciado en la respuesta y saca puntos por parecido.

**Transición:** "Cerremos."

---

## Cierre

### 23 · ¿Ajustar o instruir? · 5 min

**Idea clave:** la decisión depende de la salida; y antes de adoptar un adaptador hay que compararlo bien.

**Qué decir**

> "Una sola pregunta: ¿la tarea termina en una respuesta corta y cerrada? Si sí, como CW y CLF, ajustar con QLoRA: el adaptador aprende la frontera entre clases y el formato que lee el paso siguiente. Si no, como QA, instruir al modelo base."

**→**

> "Antes de adoptar cualquier adaptador: compárenlo contra el mismo modelo base con el mismo prompt; fijen el criterio de aceptación antes de ver resultados; miren los errores por fuente y por tipo; y prueben en una muestra etiquetada de cada fuente nueva."

**→**

> "Las tres preguntas de hoy. ¿Cómo cabe? NF4 con doble cuantización: 4,127 bits por peso en las capas lineales. ¿Cómo se especializa? Base congelada y una corrección de rango 8. ¿Cuándo conviene? Respuesta cerrada: ajustar. Abierta: instruir."

**Transición:** "¿Preguntas?" Abre la conversación; si nadie arranca, usa las de la sección final de este guion.

---

### A1 · QLoRA en 20 líneas · opcional, 2 min

> "Para quien quiera hacerlo: son cuatro bloques. **→** Cargar el modelo en 4 bits. **→** Configurar LoRA. **→** Entrenar. **→** Encender y apagar el adaptador. Es la misma estructura de los notebooks del proyecto."

Aclara que el reparto del lote (2 × 8) es un ejemplo: el paper solo dice "lote efectivo de 16".

### A2 · Referencias

Déjala proyectada durante las preguntas finales.

---

## Preguntas que pueden salir

- **"¿Por qué no usar un modelo más grande en vez de adaptadores?"** Cuesta más memoria y tiempo por afirmación, y el triaje necesita procesar muchas. El paper estudia qué se puede lograr con uno pequeño.
- **"¿LoRA siempre funciona peor que el ajuste completo?"** El paper no compara contra ajuste completo; compara adaptador contra el mismo modelo base con el mismo prompt.
- **"¿Sirve en español?"** No lo sabemos: todo el estudio es en inglés. Es una de las limitaciones declaradas en el paper.
- **"¿Por qué la cuantización no acelera?"** Con bitsandbytes hay que des-cuantizar en cada multiplicación. Otros formatos y kernels sí aceleran, pero no es lo que usamos aquí.
- **"¿Se podría arreglar el adaptador de QA?"** Se probaron cuatro variantes (pérdida, tasa de aprendizaje y épocas) y ninguna pasó el criterio. El paper lo presenta como observación sobre esas cuatro corridas, no como una regla general sobre LoRA.
