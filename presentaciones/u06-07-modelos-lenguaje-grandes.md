---
theme: none
title: "Modelos de lenguaje grandes: más allá del loro estocástico"
unidad: Unidad 6
layout: portada
subtitulo: "Escala, razonamiento, autoaprendizaje, mezcla de expertos y agentes"
fecha: 2026-2
canvasWidth: 1280
aspectRatio: 16/9
routerMode: hash
colorSchema: light
transition: fade
favicon: /marca/favicon.png
fonts:
  sans: Source Sans 3 Variable
  serif: Source Sans 3 Variable
  mono: JetBrains Mono Variable
  provider: none
highlighter: shiki
lineNumbers: false
browserExporter: true
drawings:
  persist: false
info: |
  Reconocimiento de Patrones · Unidad 6 · Licenciatura en Ciencias de la Computación, Universidad de Sonora.
---

# Modelos de lenguaje grandes: más allá del loro estocástico

---
layout: pregunta
---

# Un modelo entrenado solo para predecir la siguiente palabra, ¿puede razonar?

<v-click>

En 2021 la respuesta más citada fue **no**: es un loro estocástico. En 2025, modelos de esa misma familia ganaron oro en la Olimpiada Internacional de Matemáticas escribiendo sus demostraciones en lenguaje natural. ¿Qué cambió?

</v-click>

<!--
Dejar que el grupo opine antes de dar la respuesta. La pregunta se retoma al final con evidencia de los dos lados.
-->

---
layout: caso
caso: Caso · Ética
cifra: 175,000 <small>millones</small>
cifraNota: parámetros de GPT-3 (Brown et al., 2020), entrenado solo para predecir la siguiente palabra.
fuente: E. M. Bender, T. Gebru, A. McMillan-Major y S. Shmitchell, «On the Dangers of Stochastic Parrots», FAccT 2021.
---

# Loros estocásticos

Bender, Gebru y sus coautoras argumentan que un modelo entrenado solo con texto aprende a reproducir la **forma** del lenguaje, sin acceso al **significado**: junta secuencias de palabras que vio, según cómo suelen combinarse. Su fluidez hace que le atribuyamos comprensión e intenciones.

<v-click>

También advierten del costo ambiental de entrenar modelos cada vez más grandes y de los sesgos de corpus tan enormes que nadie puede documentarlos.

</v-click>

<v-click>

Las dos advertencias siguen vigentes. Lo que está en duda es la primera parte: si **solo** reproducen la forma.

</v-click>

<!--
"Shmargaret Shmitchell" es el seudónimo con el que firmó Margaret Mitchell. El artículo se hizo famoso también por la salida de Timnit Gebru de Google en diciembre de 2020, en medio de una disputa sobre su publicación (Mitchell salió en febrero de 2021).
-->

---
layout: seccion
numero: 1
---

# Escala

Un *transformer* que predice la siguiente palabra, cada vez más grande.

---

# Lo mismo que un modelo del *Quijote*, a otra escala

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

Un LLM (*large language model*) es un *transformer* de solo decodificador: autoatención con **máscara causal** que predice el siguiente **token** (un pedazo de palabra), minimizando la entropía cruzada

$$
L(\vth) = -\frac1T \sum_{t=1}^{T} \ln \Prob_{\vth}(x_t \mid x_{<t})
$$

sobre billones de tokens de texto de la web, libros y código.

<div class="pequeno tenue">

$x_t$: el token en la posición $t$; $\vth$: los parámetros. Las etiquetas salen del mismo texto: aprendizaje **autosupervisado**.

</div>
</div>
<div v-click>

**GPT-3** (Brown et al., 2020): 175,000 millones de parámetros. La sorpresa fue el **aprendizaje en contexto**: si en el texto de entrada se le dan unos cuantos ejemplos de una tarea nueva, la resuelve, **sin actualizar ningún peso**.

```text
inglés: cheese → francés: fromage
inglés: house  → francés: maison
inglés: book   → francés:
```

<div class="pequeno tenue">

Nadie lo entrenó para traducir: la tarea se especifica en el propio texto.

</div>
</div>
</div>

---

# Leyes de escala

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

Kaplan et al. (2020): la pérdida de prueba baja como una **ley de potencia** del número de parámetros $N$, de tokens $D$ y del cómputo $C$, a lo largo de más de siete órdenes de magnitud:

$$
L(N) \approx \Big(\frac{N_c}{N}\Big)^{\alpha_N}, \qquad \alpha_N \approx 0.076
$$

<div class="pequeno">

$N_c$: una constante ajustada. En escala log–log es una recta: duplicar el modelo baja la pérdida en una proporción fija, **predecible antes de entrenar**.

</div>
</div>
<div v-click>

**¿Más parámetros o más datos?** Hoffmann et al. (2022) entrenaron más de 400 modelos y concluyeron que hay que crecer los dos al mismo ritmo: por cada duplicación del modelo, el doble de tokens.

<div class="pequeno">

| | parámetros | tokens | MMLU |
|---|---|---|---|
| Gopher | 280,000 M | 300,000 M | 60.0 % |
| Chinchilla | 70,000 M | 1.4 billones | **67.5 %** |

</div>

<div class="pequeno tenue">

El mismo cómputo: Chinchilla es 4 veces más chico y vio 4 veces más datos, unos 20 tokens por parámetro. MMLU: examen de opción múltiple de 57 materias.

</div>
</div>
</div>

---
layout: seccion
numero: 2
---

# De loro a asistente

Aprender de las preferencias de las personas.

---

# Tres etapas de entrenamiento

<div class="flujo" style="margin: 30px 0 34px; justify-content: center">
<div class="bloque">preentrenamiento<br><span class="pequeno tenue">billones de tokens · predecir el siguiente</span></div>
<svg class="flecha" viewBox="0 0 46 16"><path d="M0 8 H40 M32 2 L42 8 L32 14" fill="none" stroke="currentColor" stroke-width="2.5"/></svg>
<div class="bloque bloque--oro" v-click="1">ajuste por instrucciones<br><span class="pequeno tenue">miles de ejemplos escritos por personas</span></div>
<svg class="flecha" viewBox="0 0 46 16" v-click="2"><path d="M0 8 H40 M32 2 L42 8 L32 14" fill="none" stroke="currentColor" stroke-width="2.5"/></svg>
<div class="bloque bloque--clave" v-click="2">aprendizaje por refuerzo<br><span class="pequeno" style="opacity: .8">con preferencias humanas (RLHF)</span></div>
</div>

<div class="cols" style="gap: 40px">
<div class="pequeno">

Un modelo preentrenado **continúa** textos: ante una pregunta, puede responder con otras preguntas, porque así se ven muchas páginas de la web. <span v-click="1">El **ajuste por instrucciones** lo afina con pares (instrucción, buena respuesta).</span>

</div>
<div class="pequeno" v-click="2">

**RLHF**: personas comparan dos respuestas y dicen cuál prefieren. Con esas comparaciones se entrena un **modelo de recompensa**, y el LLM se ajusta por aprendizaje por refuerzo para maximizarla.

</div>
</div>

---

# El modelo de recompensa y el resultado

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

Si para la instrucción $x$ las personas prefirieron la respuesta $y_+$ sobre $y_-$, el modelo de recompensa $r_{\vth}$ se entrena como una **regresión logística** sobre la diferencia:

$$
\ell = -\ln \sigma\big(r_{\vth}(x, y_+) - r_{\vth}(x, y_-)\big)
$$

<div class="pequeno">

$\sigma$: la logística. Después, el LLM $\pi$ maximiza $\E[r(x, y)]$ con un castigo por alejarse demasiado del modelo original (divergencia de Kullback–Leibler), para no «engañar» al modelo de recompensa.

</div>
</div>
<div v-click>

<div class="lema">

InstructGPT de **1,300 millones** de parámetros fue preferido sobre GPT-3 de **175,000 millones**, 100 veces más grande (Ouyang et al., 2022).

</div>

<div class="pequeno" style="margin-top: 18px">

Variantes: **DPO** (Rafailov et al., 2023) optimiza las preferencias directamente, con una pérdida de clasificación, sin modelo de recompensa ni refuerzo. **IA constitucional** (Bai et al., 2022): las comparaciones las hace otro modelo, guiado por una lista de principios.

</div>
</div>
</div>

---
layout: seccion
numero: 3
---

# Razonar

Escribir los pasos antes de responder.

---

# Cadenas de razonamiento

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

Wei et al. (2022): si los ejemplos del texto de entrada incluyen los **pasos intermedios** y no solo la respuesta, el modelo también los escribe… y acierta mucho más.

<div class="pequeno">

| problemas de primaria (GSM8K), PaLM 540B | aciertos |
|---|---|
| solo la respuesta | 17.9 % |
| con cadena de razonamiento | **56.9 %** |

</div>

<v-click>

<div class="pequeno">

Kojima et al. (2022): basta con agregar «*Let's think step by step*»: en MultiArith, de 17.7 % a **78.7 %**.

</div>

</v-click>
</div>
<div v-click>

**¿Por qué ayuda?** Un *transformer* hace la misma cantidad de cómputo por cada token que escribe: un número fijo de bloques. Un problema de varios pasos no cabe en una sola pasada.

<div class="nota">

Al escribir los pasos, el modelo usa su propio texto como **memoria de trabajo**: cada token escrito es una pasada más por la red. Más tokens, más cómputo.

</div>

<div class="pequeno tenue" v-click>

**Autoconsistencia** (Wang et al., 2022): muestrear varias cadenas y votar por la respuesta más frecuente: +17.9 puntos más en GSM8K.

</div>
</div>
</div>

---

# Modelos que razonan: pensar más, acertar más

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

En 2024 aparecen modelos **entrenados** para escribir cadenas de razonamiento largas antes de responder: reconsiderar, probar otro camino, verificar.

<div class="pequeno">

| AIME 2024 (examen de matemáticas de preparatoria avanzada) | aciertos |
|---|---|
| GPT-4o | 12 % |
| o1, un intento | 74 % |
| o1, consenso de 64 intentos | 83 % |

</div>

<div class="pequeno tenue">

OpenAI, «Learning to reason with LLMs», septiembre de 2024.

</div>
</div>
<div v-click>

Dos formas nuevas de gastar cómputo:

- **al entrenar**: más aprendizaje por refuerzo;
- **al responder**: dejarlo pensar más tokens.

<div class="lema" style="margin-top: 14px">

Las dos mejoran el desempeño de forma consistente: una nueva **ley de escala**, la del cómputo en tiempo de prueba.

</div>
</div>
</div>

---
clicks: 2
---

# Refuerzo con recompensas verificables

<div style="width: 86%; margin: -10px auto 0">
<RLVerificable :paso="$clicks" />
</div>

<div class="cols" style="gap: 40px; margin-top: -6px">
<div class="pequeno">

Para problemas con respuesta **comprobable** (matemáticas, código con pruebas), la recompensa no la da una persona: la da un **verificador** automático. No hace falta escribir cómo razonar, solo saber reconocer la respuesta correcta.

</div>
<div class="pequeno" v-click="2">

**GRPO** (Shao et al., 2024): la ventaja del intento $i$ de un grupo de $G$ es $A_i = (r_i - \bar r)/s_r$, con $\bar r$ y $s_r$ la media y la desviación estándar de las recompensas del grupo. Se suben las probabilidades de los tokens de los intentos con $A_i > 0$ y se bajan las de los demás.

</div>
</div>

---

# DeepSeek-R1-Zero: razonar sin ejemplos de razonamiento

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

DeepSeek (enero de 2025; *Nature*, septiembre de 2025) tomó un modelo preentrenado y le aplicó **solo** refuerzo con recompensas por reglas: ¿la respuesta es correcta?, ¿el razonamiento va entre etiquetas `<think>`?

<div class="pequeno">

| AIME 2024 | aciertos |
|---|---|
| antes del refuerzo | 15.6 % |
| después | **71.0 %** |
| con voto de mayoría | 86.7 % |

</div>

<div class="pequeno tenue">

Cifras de la versión de arXiv (DeepSeek-AI, 2025). El refuerzo de R1 costó unos 294,000 dólares.

</div>
</div>
<div v-click>

Nadie le enseñó a verificar ni a corregirse. Las cadenas se hicieron **más largas** solas, y a la mitad del entrenamiento aparecieron frases como «espera, revisemos este paso»: el «momento ajá» del artículo.

<div class="caja caja--idea" style="margin-top: 14px">

El modelo descubrió **estrategias** de razonamiento porque lo premiaban por acertar, no porque las imitara de un texto. Un loro no cambia de estrategia para acertar.

</div>
</div>
</div>

---
layout: seccion
numero: 4
---

# Aprender de sí mismo

Cuando hay un verificador, el modelo puede generar sus propios datos.

---

# La lección de AlphaGo Zero

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

AlphaGo Zero (Silver et al., 2017) aprendió go **sin una sola partida humana**: jugando contra sí mismo. Las reglas del juego deciden quién ganó; con eso basta.

<div class="pequeno">

A los 3 días le ganó **100 a 0** a la versión que había vencido a Lee Sedol, entrenada con partidas humanas.

</div>
</div>
<div v-click>

Para el lenguaje, el «árbitro» es un verificador:

- **matemáticas**: un asistente de demostración como **Lean**, que revisa cada paso de una prueba formal;
- **código**: ejecutar las pruebas;
- **respuestas numéricas**: compararlas con la correcta.

<div class="nota">

Donde hay verificador, el modelo no está limitado a imitar los datos humanos: puede **generar** problemas y soluciones, quedarse con lo que pasa la verificación y aprender de eso.

</div>
</div>
</div>

---

# Automejora: ejemplos

<div class="pequeno" style="font-size: 19px">

| sistema | qué genera | quién verifica | resultado |
|---|---|---|---|
| **STaR** (Zelikman et al., 2022) | razonamientos para preguntas con respuesta conocida | la respuesta correcta | iguala a un modelo 30 veces mayor (CommonsenseQA) |
| **AlphaGeometry** (Trinh et al., 2024) | 100 millones de teoremas de geometría sintéticos | un motor de deducción simbólica | 25 de 30 problemas olímpicos; el medallista de oro promedio, 25.9 |
| **AlphaProof** (Hubert et al., 2025) | demostraciones de 80 millones de enunciados | Lean | plata en la IMO 2024 (28 de 42 puntos) |
| **Absolute Zero** (Zhao et al., 2025) | sus propios problemas de programación, y sus soluciones | un intérprete de Python | +10 puntos en código y matemáticas con cero datos humanos (preimpresión) |

</div>

<v-click>

<div class="pequeno tenue" style="margin-top: 14px">

El límite: sin forma automática de saber si algo está bien (un ensayo, un consejo médico), sigue haciendo falta el juicio humano.

</div>

</v-click>

---
layout: seccion
numero: 5
---

# Mezcla de expertos

Muchos parámetros, pocos activos.

---

# Una capa con varios expertos

<div class="cols" style="grid-template-columns: 3fr 2fr; gap: 36px">
<div>

<MezclaExpertos />

<div class="pequeno tenue">Clic en un token. Puntajes ilustrativos.</div>
</div>
<div>

En cada bloque, el MLP se cambia por $E$ MLP **expertos** y un **enrutador** lineal que, para cada token $\mathbf x$, elige los $k$ de mayor puntaje (Shazeer et al., 2017):

$$
\mathbf y = \sum_{e \in \text{top}_k} g_e(\mathbf x)\, \operatorname{MLP}_e(\mathbf x)
$$

<div class="pequeno">

$g_e$: la softmax de los puntajes $\vW_r\mathbf x$ restringida a los $k$ elegidos. Los demás expertos **no se calculan**.

</div>

<v-click>

<div class="pequeno">

Cada token usa una fracción de la red: la capacidad crece sin que crezca el cómputo por token. Truco necesario: una pérdida que **reparte la carga**, para que el enrutador no mande todo a los mismos expertos.

</div>

</v-click>
</div>
</div>

---

# Parámetros totales contra activos

<div class="cols" style="grid-template-columns: 3fr 2fr; gap: 36px">
<div class="pequeno" style="font-size: 19px">

| modelo | totales | activos por token | expertos |
|---|---|---|---|
| Mixtral 8x7B (2023) | 46.7 mil M | 12.9 mil M | 2 de 8 |
| DeepSeek-V3 (2024) | 671 mil M | 37 mil M | 8 de 256 + 1 |
| Kimi K2 (2025) | 1 billón | 32 mil M | 8 de 384 + 1 |
| gpt-oss-120b (2025) | 117 mil M | 5.1 mil M | |
| DeepSeek-V4-Pro (2026) | 1.6 billones | 49 mil M | |

<div class="tenue">

«mil M»: miles de millones. «+ 1»: un experto compartido que siempre se usa. Todos son de pesos abiertos.

</div>
</div>
<div v-click>

En los modelos recientes, cada token activa entre el **3 % y el 6 %** de los parámetros.

<div class="caja caja--idea" style="margin-top: 14px">

DeepSeek-V3: el entrenamiento final costó 2.8 millones de horas de GPU, unos **5.6 millones de dólares** (sin contar la investigación previa). Un modelo denso del mismo tamaño habría costado muchas veces más.

</div>
</div>
</div>

---
layout: seccion
numero: 6
---

# Herramientas y agentes

Del modelo que contesta al que actúa.

---

# Recuperar y usar herramientas

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

Lo que un LLM «sabe» quedó congelado en sus pesos el día que terminó de entrenar, y no es bueno para aritmética exacta. Solución: dejarlo **consultar**.

- **Recuperación** (RAG; Lewis et al., 2020): buscar los documentos relevantes y ponerlos en su texto de entrada antes de responder.
- **Herramientas** (Toolformer; Schick et al., 2023): el modelo escribe una llamada, `calculadora(400 / 1400)`, y el resultado se inserta en el texto.

</div>
<div v-click>

**ReAct** (Yao et al., 2022): intercalar **razonamiento** y **acción**.

```text
Pensamiento: necesito la población de Hermosillo.
Acción: buscar("población Hermosillo censo 2020")
Observación: 936,263 habitantes.
Pensamiento: ahora puedo calcular…
```

<div class="pequeno tenue">

Cada observación entra al contexto y el modelo decide el siguiente paso. Con uno o dos ejemplos, +34 puntos de éxito en tareas de un entorno simulado (ALFWorld).

</div>
</div>
</div>

---

# Un agente

<div class="cols" style="grid-template-columns: 3fr 2fr; gap: 36px">
<div>

<AgenteCiclo />

</div>
<div>

Un **agente** es un LLM en un ciclo: razona, usa una herramienta, observa el resultado, y repite hasta terminar. Así arregla un programa: lee el código, corre las pruebas, edita, vuelve a correrlas.

<v-click>

<div class="pequeno">

METR (Kwa et al., 2025) midió la duración de las tareas que los agentes completan la mitad de las veces, en tiempo de un experto humano: se **duplica cada 7 meses** desde 2019. En 2025 eran tareas de una hora; a mediados de 2026, de unas 12 horas.

</div>

</v-click>
</div>
</div>

<!--
Las cifras de METR: Claude 3.7 Sonnet unos 59 minutos (marzo de 2025); Claude Opus 4.6, 719 minutos (actualización de septiembre de 2026). METR advierte que arriba de 16 horas su medición ya no es confiable. Con solo los modelos desde 2023, la duplicación es cada ~4 meses.
-->

---

# Varios agentes

<div class="cols" style="grid-template-columns: 3fr 2fr; gap: 36px">
<div>

<AgenteCiclo modo="varios" />

</div>
<div>

Un **orquestador** divide la tarea, varios **subagentes** la trabajan en paralelo, cada uno con su contexto limpio, y el orquestador junta los resultados.

<v-click>

<div class="pequeno">

En el sistema de investigación de Anthropic (junio de 2025), el equipo de agentes superó por **90 %** a un solo agente en su evaluación interna, a cambio de gastar unas **15 veces** más tokens que una conversación.

</div>

</v-click>

<v-click>

<div class="pequeno tenue">

No siempre ayuda: Cemri et al. (2025) catalogaron 14 formas de falla de estos sistemas (malentendidos entre agentes, tareas que nadie verifica, terminar antes de tiempo).

</div>

</v-click>
</div>
</div>

---

# Programar: un ejemplo medible

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

**SWE-bench Verified**: 500 problemas reales de proyectos de GitHub. El agente recibe el repositorio y la descripción del error; se califica corriendo las pruebas del proyecto.

<div class="pequeno">

| fecha | mejor resultado reportado |
|---|---|
| agosto de 2024 | 33 % (GPT-4o) |
| octubre de 2024 | 49 % (Claude 3.5 Sonnet) |
| mayo de 2025 | 73 % (Claude Sonnet 4) |
| abril de 2026 | **94 %** (Claude Mythos Preview) |

</div>

<div class="pequeno tenue">Cifras de las empresas que crearon la prueba y los modelos.</div>
</div>
<div v-click>

<Caja tipo="cuidado" nombre="cuando una prueba se satura">

En febrero de 2026 OpenAI dejó de usarla: en los problemas que auditó, muchas pruebas estaban mal hechas, y parte de los problemas pudo haberse filtrado a los datos de entrenamiento. Cada prueba «difícil» dura meses, no años; hay que cambiarlas y leer las cifras con cuidado.

</Caja>
</div>
</div>

---
layout: seccion
numero: 7
---

# ¿Siguen siendo loros?

La evidencia de los dos lados.

---

# Por dentro hay modelos del mundo

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

**Othello-GPT** (Li et al., 2023): un *transformer* entrenado solo con listas de jugadas de Othello, sin ver nunca un tablero, juega con 0.01 % de jugadas ilegales.

<div class="pequeno">

Con un clasificador sobre sus activaciones se lee el estado del tablero. Y si se **modifica** esa representación interna, el modelo cambia sus jugadas de acuerdo con el tablero modificado: la usa de verdad.

</div>
</div>
<div v-click>

**Mirar dentro de un LLM** (Anthropic, 2025, con Claude 3.5 Haiku):

<div class="pequeno">

- Al escribir un verso que rima, **elige la palabra final antes** de escribir el verso; si se le quita ese plan, escribe otro verso.
- «¿Capital del estado donde está Dallas?»: pasa internamente por **Texas** y luego **Austin**; si se cambia Texas por California, contesta Sacramento.
- Pero al preguntarle cómo sumó 36 + 59, describe el método escolar con acarreo, que **no es** el que usó por dentro.

</div>
</div>
</div>

---

# Resultados que la forma no explica

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

- **IMO 2025**: Gemini Deep Think obtuvo **oro** (35 de 42), calificado por la propia olimpiada, con demostraciones en lenguaje natural y dentro de las 4.5 horas del examen. Un año antes, la plata había requerido traducir los problemas a Lean y días de cómputo.
- **ICPC 2025** (mundial de programación universitaria): 10 de 12 problemas, incluido uno que **ningún equipo humano** resolvió.
- **AlphaEvolve** (2025): multiplicar matrices complejas de 4 × 4 con **48** multiplicaciones; lo mejor desde Strassen (1969) era 49.

</div>
<div v-click>

**2026**, según los propios laboratorios:

<div class="pequeno">

- Decenas de agentes formalizaron en Lean la demostración del **último teorema de Fermat** (la de Wiles) en 11 días: unos 13 millones de líneas, revisadas por el matemático Kevin Buzzard.
- Terence Tao lleva un registro de **problemas de Erdős** abiertos resueltos por IA sin ayuda humana; en el primer semestre de 2026 ya había más de una docena.

</div>

<div class="pequeno tenue">

Un verificador formal no se deja impresionar por la fluidez: o la demostración es correcta o no lo es.

</div>
</div>
</div>

<!--
Fuentes: Google DeepMind (21 jul 2025, IMO; 17 sep 2025, ICPC; 14 may 2025, AlphaEvolve); Anthropic, «Formalizing Fermat's Last Theorem» (4 sep 2026); wiki de T. Tao «AI contributions to Erdős problems» (GitHub, teorth/erdosproblems). Ojo con el caso Erdős de octubre de 2025: se anunció que GPT-5 había resuelto 10 problemas y resultó que había encontrado soluciones ya publicadas. Por eso conviene citar el registro de Tao, que separa lo nuevo de lo que ya estaba en la literatura.
-->

---

# Lo que todavía no

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 40px">
<div class="pequeno">

- **Alucinan.** En preguntas sobre personas, o3 inventó datos en el 33 % de los casos, el doble que o1 (16 %). Kalai et al. (2025): el entrenamiento y las evaluaciones premian **adivinar** en lugar de decir «no sé».
- **Su razonamiento escrito no siempre es el real.** Cuando usan una pista que se les dio, Claude 3.7 Sonnet la menciona solo 25 % de las veces y DeepSeek-R1, 39 % (Anthropic, 2025).
- **Generalizan raro.** GPT-4 sabe que la madre de Tom Cruise es Mary Lee Pfeiffer (79 %), pero no quién es el hijo de Mary Lee Pfeiffer (33 %) (Berglund et al., 2023).

</div>
<div class="pequeno">

- **Se caen con la complejidad.** Shojaee et al. (Apple, 2025): en rompecabezas como las torres de Hanoi, la exactitud se desploma pasado cierto tamaño. Lo discutido: parte de la caída se debe al límite de tokens de salida.
- **Cuestan energía.** Los centros de datos consumieron unos 415 TWh en 2024, 1.5 % de la electricidad del mundo, y la Agencia Internacional de Energía proyecta más del doble para 2030.
- **Heredan los sesgos** de sus datos, como advertían Bender y Gebru.

</div>
</div>

---

# Entonces, ¿loro estocástico?

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

<div style="font-size: 23px">

El argumento del loro: si solo se entrena para imitar la **forma** del texto, solo puede reproducir la forma.

<v-click>

Tres cosas lo debilitaron:

1. **Por dentro** se encuentran representaciones del mundo y pasos de razonamiento que el modelo usa.
2. El entrenamiento ya **no es solo imitar**: el refuerzo premia acertar, y el modelo descubre estrategias que nadie le escribió.
3. Con **verificadores** y **herramientas**, sus resultados se comprueban fuera del lenguaje: una demostración en Lean, un programa que pasa sus pruebas.

</v-click>
</div>
</div>
<div v-click>

<div class="lema">

Ya no es un loro: es un sistema que razona, usa herramientas y se puede verificar. Pero no es infalible: inventa datos, explica mal lo que hizo por dentro y falla de formas inesperadas.

</div>

<div class="pequeno" style="margin-top: 18px">

La pregunta útil para quien lo usa ya no es «¿entiende?», sino **¿qué puede hacer que yo pueda verificar, y dónde falla?**

</div>
</div>
</div>

---

# Para llevarse

<div class="cols cols-6-4" style="flex: 1">
<div style="font-size: 23px; line-height: 1.4">

1. Un LLM es un *transformer* de solo decodificador que predice el siguiente token; su pérdida baja como **ley de potencia** con parámetros, datos y cómputo.
2. **Ajuste por instrucciones** y **RLHF** convierten un modelo que continúa textos en un asistente.
3. Las **cadenas de razonamiento** dan más cómputo por pregunta; el **refuerzo con recompensas verificables** enseña a razonar sin ejemplos de cómo hacerlo.
4. Con un **verificador**, el modelo puede generar sus propios datos y mejorar, como AlphaGo Zero.
5. **Mezcla de expertos**: muchos parámetros, pocos activos por token. **Agentes**: el modelo en un ciclo con herramientas.

</div>
<div>

### Para practicar

<div class="pequeno">

**Libreta:** *Un modelo de lenguaje del Quijote, letra por letra* (Unidad 6, ejemplo 7): el mismo objetivo de entrenamiento que un LLM, en miniatura.

**Lectura:** S. J. D. Prince, *Understanding Deep Learning*, capítulo 12; A. Karpathy, «Let's build GPT» (video, 2023); DeepSeek-AI, «DeepSeek-R1» (*Nature*, 2025); Anthropic, «On the Biology of a Large Language Model» (2025).

</div>
</div>
</div>
