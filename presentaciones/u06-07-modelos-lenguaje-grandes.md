---
theme: none
title: "Modelos de lenguaje grandes"
unidad: Unidad 6
layout: portada
subtitulo: "De un transformer del Quijote a un asistente"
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

# Modelos de lenguaje grandes

---
layout: pregunta
---

# Este texto lo escribió un *transformer* de 436,828 parámetros entrenado con el *Quijote*. ¿Qué le falta para contestar preguntas como un asistente?

<div class="pequeno" style="font-family: var(--f-codigo); font-size: 19px; line-height: 1.45; margin-top: 20px; color: var(--marino)">

—Sancho amigo —dijo don Quijote—, les que este la verdad de la verdad que que vuesa merced que lo es debía de su corte en tantado, y comero su padre la dado de las maestras cuentas razones cosas…

</div>

<v-click>

Menos de lo que parece. Un modelo como ChatGPT, Claude o Gemini es, por dentro, un *transformer* que predice el siguiente símbolo, como este. Lo que cambia son cuatro cosas.

</v-click>

<!--
El texto es de la libreta u06-e07 (temperatura 0.8, empezando con «—Sancho amigo —dijo don Quijote—,»). Dejar que el grupo proponga qué le falta: más datos, más parámetros, «que entienda», que sepa que le están preguntando algo… Casi todo lo que digan cae en alguno de los cuatro pasos de la siguiente lámina.
-->

---

# La receta, en cuatro pasos

<div style="width: 96%; margin: 10px auto 0">
<RecetaLLM />
</div>

<div class="cols" style="gap: 48px; margin-top: 18px">
<div>

Un **LLM** (*large language model*, modelo de lenguaje grande) es un *transformer* de solo decodificador, con máscara causal, entrenado para predecir el siguiente **token**. Igual que el nuestro.

</div>
<div v-click>

Para no perder el hilo, en cada paso le haremos la **misma pregunta**, fácil para cualquier persona:

<div class="lema" style="margin-top: 8px">¿Cuántas erres tiene «ferrocarril»?</div>

</div>
</div>

<!--
La pregunta es la versión en español de «¿cuántas erres tiene strawberry?», que en 2024 se hizo famosa porque los mejores modelos contestaban mal. La respuesta es 4: f-e-r-r-o-c-a-r-r-i-l. Va a servir para ver qué aporta cada paso, y por qué una pregunta tan fácil es difícil para estos modelos.
-->

---

# Paso 1 · Tokens

<div style="width: 96%; margin: 0 auto">
<RecetaLLM :paso="1" />
</div>

<div class="lema" style="margin-top: 26px">

Nuestro modelo lee **letra por letra**. ¿Por qué no **palabra por palabra**?

</div>

---

# Ni letras ni palabras

<div class="cols" style="grid-template-columns: 1fr 1fr 1fr; gap: 36px">
<div>

### Letras

<div class="pequeno">

Bastan **91** símbolos para todo el *Quijote*. Pero las secuencias son largas: 128 letras de contexto son apenas unas 20 palabras, y el modelo gasta su capacidad en deletrear.

</div>
</div>
<div v-click>

### Palabras

<div class="pequeno">

El 90 % inicial del *Quijote* tiene **21,733** palabras distintas, y 10,717 aparecen una sola vez. En el 10 % final, el **4 %** de las palabras nunca se había visto. ¿Y «ferrocarril»? No aparece en todo el libro.

</div>
</div>
<div v-click>

### Pedazos

<div class="pequeno">

Lo mejor de los dos: las palabras **frecuentes**, enteras; las **raras**, armadas con pedazos. Así ninguna palabra es desconocida y las secuencias son cortas.

</div>
</div>
</div>

<div v-click class="lema" style="margin-top: 30px">

Un **token** es uno de esos pedazos. El vocabulario se **aprende** de los datos, contando.

</div>

<!--
Cifras calculadas con el Quijote de la libreta (mismo corte 90/10 que los modelos). Una palabra que nunca se vio no tiene renglón en la matriz de encajes: el modelo no la puede leer ni escribir. Con letras ese problema no existe, pero el contexto se acaba enseguida.
-->

---

# BPE: juntar el par más frecuente

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 40px">
<div class="pequeno">

**Codificación por pares de bytes** (BPE; Sennrich et al., 2016): empezar con las letras como tokens; contar cada par de tokens vecinos; unir el **par más frecuente** en un token nuevo, y repetir.

</div>
<div class="pequeno">

Las primeras uniones en el *Quijote* («·» es un espacio):

<div style="font-family: var(--f-codigo); font-size: 19px; line-height: 1.5; margin-top: 4px">

·d &nbsp; ue &nbsp; en &nbsp; ·l &nbsp; es &nbsp; ·a &nbsp; que &nbsp; os &nbsp; ·s &nbsp; er &nbsp; ·c &nbsp; ·de

</div>
</div>
</div>

<div style="margin-top: 10px">
<TokensBPE />
</div>

<!--
Ir dando clic en los botones de izquierda a derecha. Con 1,000 uniones, «lugar», «nombre» y «quiero» ya son un solo token; «ferrocarril», que no está en el libro, se arma con pedazos. El tokenizador se entrenó con el 90 % inicial del Quijote; «letras por token» se mide en el 10 % final. Los tokenizadores de los LLM se entrenan igual, con textos de muchos idiomas y código, y tienen entre 100,000 y 200,000 tokens.
-->

---

# Lo que ve el modelo

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

Con 5,000 uniones:

<div style="font-family: var(--f-codigo); font-size: 26px; margin: 14px 0 18px">

<span class="ficha">·fer</span> <span class="ficha">ro</span> <span class="ficha">car</span> <span class="ficha">ril</span>

</div>

Cada token es un **número** del vocabulario y un **renglón** de la matriz de encajes, como cada letra en nuestro modelo. A la salida, la softmax reparte la probabilidad entre todos los tokens del vocabulario.

</div>
<div v-click>

El modelo **no ve las letras** de dentro de un token: para él, `car` es un símbolo, tan indivisible como la letra `c`.

<div class="nota" style="margin-top: 16px">

Para contar las erres de «ferrocarril», el modelo tendría que haber aprendido cómo se deletrea cada uno de sus tokens. Se puede aprender, pero solo de manera indirecta.

</div>

<div class="pequeno tenue" style="margin-top: 14px">

Los tokenizadores se entrenan con más inglés que español: una misma frase suele costar más tokens en español.

</div>
</div>
</div>

<style>
.ficha { background: #EFF2F9; border: 1.5px solid #9AA7CF; border-radius: 6px; padding: 2px 8px; }
</style>

---

# Paso 2 · Escala

<div style="width: 96%; margin: 0 auto">
<RecetaLLM :paso="2" />
</div>

<div class="lema" style="margin-top: 26px">

¿Qué pasa si hacemos el mismo modelo un millón de veces más grande, y lo entrenamos con casi todo el texto que hay?

</div>

---

# El mismo modelo, mucho más grande

<div style="width: 94%; margin: -6px auto 0">
<EscalaModelos />
</div>

<div class="pequeno" v-click style="margin-top: 6px">

| | bloques | dimensión $d$ | cabezas | contexto |
|---|---|---|---|---|
| nuestro *transformer* | 2 | 128 | 4 | 128 letras |
| GPT-3 | 96 | 12,288 | 96 | 2,048 tokens |

</div>

<!--
Escala logarítmica: cada línea vertical es 10 veces la anterior. GPT-3 tiene 400,000 veces más parámetros que nuestro transformer y vio 50,000 veces más tokens (y cada token es más que una letra). Fuentes: Brown et al. (2020), Hoffmann et al. (2022), Meta (2024, «The Llama 3 Herd of Models»). Los modelos comerciales más recientes no publican estas cifras.
-->

---

# ¿Qué hay que saber para predecir el siguiente token?

<div class="cols" style="grid-template-columns: 3fr 2fr; gap: 40px">
<div style="font-size: 23px; line-height: 1.7">

- «En un lugar de la Mancha, de cuyo nombre no quiero ___» <span v-click="1" class="tenue">→ memoria</span>
- «La capital de Sonora es ___» <span v-click="2" class="tenue">→ datos del mundo</span>
- «Tenía 12 pesos y gasté 5; me quedan ___» <span v-click="3" class="tenue">→ aritmética</span>
- «Ana le prestó su libro a Luis porque él no tenía. Al día siguiente, ___ se lo devolvió.» <span v-click="4" class="tenue">→ quién es quién</span>
- «`def cuadrado(x): return x ___`» <span v-click="5" class="tenue">→ programación</span>

</div>
<div v-click="6">

<div class="lema">

Para predecir muy bien un texto hay que modelar lo que lo produjo.

</div>

<div class="pequeno" style="margin-top: 18px">

La tarea es la misma que la de nuestro modelo. Con pocos parámetros, la pérdida baja aprendiendo ortografía y gramática; con muchos, sigue bajando porque aprende **hechos, cuentas y razonamientos**.

</div>
</div>
</div>

<!--
Pedir al grupo que complete cada frase antes de mostrar qué tipo de conocimiento hace falta. Ninguna de estas tareas se le pidió al modelo de manera explícita: todas están escondidas dentro de «predecir el siguiente token».
-->

---

# Leyes de escala

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 40px">
<div>

<LeyEscala />

</div>
<div>

Kaplan et al. (2020) entrenaron cientos de modelos: la pérdida de prueba baja como una **ley de potencia** del número de parámetros $N$:

$$
L(N) = \Big(\frac{N_c}{N}\Big)^{0.076}
$$

<div class="pequeno">

$N_c$: una constante ajustada. En escala log–log es una **recta**: duplicar el modelo baja la pérdida en una proporción fija. Lo mismo pasa con los datos y el cómputo.

</div>

<v-click>

<div class="nota pequeno">

La consecuencia: se puede **predecir** cuánto mejorará un modelo **antes** de gastar millones en entrenarlo. Hoffmann et al. (2022) afinaron la receta: unos **20 tokens por parámetro**.

</div>

</v-click>
</div>
</div>

<!--
La recta continua es el intervalo donde midieron (de unos mil a 1,500 millones de parámetros); la punteada es extrapolación. Chinchilla (70,000 millones de parámetros, 1.4 billones de tokens) superó a Gopher, cuatro veces más grande, con el mismo cómputo, porque vio cuatro veces más datos. La pérdida está en nats por token.
-->

---

# Aprender en contexto

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

La sorpresa de GPT-3 (Brown et al., 2020): si en el texto de entrada van unos cuantos **ejemplos** de una tarea nueva, la resuelve **sin cambiar ningún peso**.

```text
inglés: cheese → francés: fromage
inglés: house  → francés: maison
inglés: book   → francés:
```

<div class="pequeno tenue">

Nadie lo entrenó para traducir: la tarea se describe en el propio texto, y el modelo la continúa.

</div>
</div>
<div v-click>

Pero si le hacemos la pregunta, tal cual:

<Ferrocarril :etapa="1" />

<div class="pequeno" style="margin-top: 14px">

Sabe mucho, pero **no contesta**: continúa el documento. En la web, después de una pregunta suelen venir… más preguntas.

</div>
</div>
</div>

---

# Paso 3 · Conversar

<div style="width: 96%; margin: 0 auto">
<RecetaLLM :paso="3" />
</div>

<div class="lema" style="margin-top: 26px">

¿Cómo convertimos un modelo que **continúa textos** en uno que **contesta**?

</div>

---

# Una conversación es un documento

<ChatDocumento />

<div class="cols" style="gap: 48px; margin-top: 26px">
<div>

Para el modelo, una conversación es un solo texto, con **tokens especiales** que marcan quién habla. Para responder, el sistema escribe hasta `<|asistente|>` y el modelo continúa hasta escribir `<|fin|>`.

</div>
<div v-click>

**Ajuste por instrucciones**: seguir entrenando con conversaciones **escritas por personas**, con la misma pérdida, pero solo en los tokens de la respuesta (en azul):

$$
L(\vth) = -\frac{1}{|R|} \sum_{t \in R} \ln \Prob_{\vth}(x_t \mid x_{<t})
$$

<div class="pequeno tenue">

$x_t$: el token en la posición $t$; $R$: las posiciones de la respuesta. InstructGPT usó unas 13,000 (Ouyang et al., 2022).

</div>
</div>
</div>

<style>
code { font-variant-ligatures: none; }
</style>

<!--
Los nombres de los tokens especiales cambian de un modelo a otro; aquí se inventaron en español. Lo importante: no hay nada nuevo en la arquitectura ni en la pérdida, solo en los datos. Por eso basta con unos miles de ejemplos: el modelo ya sabe el idioma y los hechos, solo aprende el formato y el papel de asistente.
-->

---

# ¿Cuál respuesta es mejor?

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

Escribir una respuesta ideal es caro; **comparar** dos es fácil. Se le dan a una persona dos respuestas $y_+$ y $y_-$ para la misma instrucción $x$, y elige la mejor.

<v-click>

Con miles de comparaciones se entrena un **modelo de recompensa** $r_{\vth}$, como una **regresión logística** sobre la diferencia:

$$
\ell = -\ln \sigma\big(r_{\vth}(x, y_+) - r_{\vth}(x, y_-)\big)
$$

<div class="pequeno tenue">

$\sigma$: la logística. Así se aprende a darle mayor puntaje a la respuesta preferida.

</div>

</v-click>
</div>
<div v-click>

Después, el LLM se ajusta por **aprendizaje por refuerzo** para escribir respuestas con recompensa alta, sin alejarse demasiado del modelo original. Es el **RLHF** (*reinforcement learning from human feedback*).

<div class="lema" style="margin-top: 16px">

Las personas prefirieron las respuestas de InstructGPT, de **1,300 millones** de parámetros, sobre las de GPT-3, de **175,000 millones** (Ouyang et al., 2022).

</div>
</div>
</div>

<!--
El castigo por alejarse del modelo original es una divergencia de Kullback–Leibler; sin él, el modelo aprende a «engañar» al modelo de recompensa con respuestas raras que este califica alto. Una variante popular, DPO (Rafailov et al., 2023), optimiza las preferencias directamente, sin modelo de recompensa ni refuerzo.
-->

---

# Volvamos a «ferrocarril»

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

<Ferrocarril :etapa="2" />

<div class="pequeno" style="margin-top: 18px">

Ahora sí contesta, con seguridad y amabilidad… y **mal**: son 4.

</div>
</div>
<div v-click>

Dos razones:

1. **Tokens.** El modelo ve <span style="font-family: var(--f-codigo)">·fer ro car ril</span>, no las letras.
2. **Una sola pasada.** El primer token de la cifra sale de **una** pasada por la red: un número fijo de bloques. Contar letras dentro de tokens no cabe ahí.

<div class="nota" style="margin-top: 14px">

Y el ajuste por preferencias premia sonar útil y seguro. Una respuesta falsa, dicha con fluidez, es una **alucinación**.

</div>
</div>
</div>

---

# Paso 4 · Pensar y actuar

<div style="width: 96%; margin: 0 auto">
<RecetaLLM :paso="4" />
</div>

<div class="lema" style="margin-top: 26px">

Si una pasada por la red no alcanza, ¿cómo le damos **más tiempo para pensar**?

</div>

---

# Escribir los pasos

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

Cada token que el modelo escribe es **una pasada más** por la red, y queda en el contexto para las siguientes. Escribir los pasos intermedios le da **más cómputo** y una **memoria de trabajo**.

<div class="pequeno">

| problemas de primaria (GSM8K), PaLM 540B | aciertos |
|---|---|
| solo la respuesta | 17.9 % |
| con los pasos intermedios | **56.9 %** |

<div class="tenue">

Cadena de razonamiento: los ejemplos del texto de entrada incluyen los pasos, y el modelo los imita (Wei et al., 2022).

</div>
</div>
</div>
<div v-click>

<Ferrocarril :etapa="3" />

<div class="pequeno" style="margin-top: 16px">

Al deletrear, cada letra se vuelve un token que el modelo **sí ve**. Contar ya es fácil.

</div>
</div>
</div>

---
clicks: 2
---

# Premiar el acierto

<div style="width: 86%; margin: -10px auto 0">
<RLVerificable :paso="$clicks" />
</div>

<div class="cols" style="gap: 40px; margin-top: -6px">
<div class="pequeno">

¿Y si en lugar de imitar pasos escritos por personas, lo dejamos **intentar** y premiamos los intentos correctos? Para matemáticas o programación, la recompensa la da un **verificador** automático, no una persona.

</div>
<div class="pequeno" v-click="2">

**GRPO** (Shao et al., 2024): la ventaja del intento $i$ de un grupo es $A_i = (r_i - \bar r)/s_r$, con $r_i$ su recompensa y $\bar r$, $s_r$ la media y la desviación estándar del grupo. Se suben las probabilidades de los tokens de los intentos con $A_i > 0$ y se bajan las de los demás.

</div>
</div>

<!--
La diferencia con el RLHF: aquí no hace falta una persona por intento, así que se pueden generar millones de intentos. Basta saber reconocer la respuesta correcta, no cómo se llega a ella.
-->

---

# DeepSeek-R1-Zero: aprender a razonar sin ejemplos

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

DeepSeek (2025) tomó un modelo preentrenado y le aplicó **solo** refuerzo con recompensas verificables: ¿la respuesta final es correcta?

<div class="pequeno">

| examen de matemáticas AIME 2024 | aciertos |
|---|---|
| antes del refuerzo | 15.6 % |
| después | **71.0 %** |

</div>
</div>
<div v-click>

Nadie le enseñó a razonar. Sus respuestas se hicieron **más largas** solas, y a la mitad del entrenamiento aparecieron frases como «espera, revisemos este paso».

<div class="lema" style="margin-top: 14px">

El modelo descubrió estrategias porque lo premiaban por acertar, no porque las imitara.

</div>

<div class="pequeno tenue" style="margin-top: 12px">

Así se entrenan los modelos que «razonan»: escriben miles de tokens antes de responder.

</div>
</div>
</div>

<!--
Cifras de DeepSeek-AI, «DeepSeek-R1» (arXiv, enero de 2025; publicado en Nature en septiembre de 2025). Con voto de mayoría de 64 intentos llega a 86.7 %. La recompensa también revisaba el formato: el razonamiento entre etiquetas <think>.
-->

---

# Herramientas

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

Hay cosas que un programa hace mejor: contar, calcular, buscar un dato actualizado. La idea: que el modelo **escriba la llamada** a una herramienta como texto.

1. El modelo escribe la llamada y se detiene.
2. El sistema la **ejecuta** fuera del modelo.
3. El resultado se pega al contexto, y el modelo continúa.

<div class="pequeno tenue">

Toolformer (Schick et al., 2023). Si la herramienta es un buscador, el modelo responde con documentos que no estaban en sus datos de entrenamiento.

</div>
</div>
<div v-click>

<Ferrocarril :etapa="4" />

<div class="pequeno" style="margin-top: 16px">

El modelo no cuenta: **decide** que hay que contar y **escribe** el programa que lo hace. El resultado es exacto.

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

Un **agente** es el modelo en un **ciclo**: razona, usa una herramienta, observa el resultado y repite hasta terminar. Así arregla un programa: lee el código, corre las pruebas, edita, vuelve a correrlas.

<v-click>

<div class="pequeno">

METR (Kwa et al., 2025) mide la duración de las tareas que los agentes completan la mitad de las veces, en horas de un experto humano: se **duplica cada 7 meses** desde 2019.

</div>

</v-click>
</div>
</div>

<!--
Con los modelos de 2024 en adelante, la duplicación es más rápida (unos 4 meses). Cifras de METR: alrededor de una hora a inicios de 2025; según su actualización de septiembre de 2026, unas 12 horas. Lo que no cambió: todo sigue siendo predecir el siguiente token; el ciclo y las herramientas los pone el programa que rodea al modelo.
-->

---

# Lo que todavía falla

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 40px">
<div class="pequeno">

- **Alucinan.** En preguntas sobre personas, o3 inventó datos en el 33 % de los casos. El entrenamiento y las evaluaciones premian **adivinar** en lugar de decir «no sé» (Kalai et al., 2025).
- **Su razonamiento escrito no siempre es el real.** Cuando usan una pista que se les dio, Claude 3.7 Sonnet la menciona solo 25 % de las veces y DeepSeek-R1, 39 % (Anthropic, 2025).
- **Generalizan raro.** GPT-4 sabe que la madre de Tom Cruise es Mary Lee Pfeiffer (79 %), pero no quién es el hijo de Mary Lee Pfeiffer (33 %) (Berglund et al., 2023).

</div>
<div class="pequeno">

- **Heredan los sesgos** de sus datos: billones de tokens que nadie puede revisar uno por uno.
- **Cuestan energía.** Los centros de datos consumieron unos 415 TWh en 2024, 1.5 % de la electricidad del mundo, y la Agencia Internacional de Energía proyecta más del doble para 2030.

<div class="nota" style="margin-top: 16px">

La pregunta útil al usarlos: **¿cómo verifico lo que me dijo?**

</div>
</div>
</div>

---

# ¿Un loro estocástico?

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

Bender, Gebru y coautoras (2021): un modelo entrenado solo con texto aprende la **forma** del lenguaje, no su **significado**: junta palabras según cómo suelen combinarse, como un loro. Su fluidez nos hace atribuirle comprensión.

<div class="pequeno tenue">

E. M. Bender, T. Gebru, A. McMillan-Major y S. Shmitchell, «On the Dangers of Stochastic Parrots», FAccT 2021.

</div>
</div>
<div v-click>

Lo que se ha encontrado al **mirar por dentro**:

<div class="pequeno">

- Un *transformer* entrenado solo con jugadas de Othello, sin ver nunca un tablero, lleva dentro una **representación del tablero**, y la usa (Li et al., 2023).
- «¿Capital del estado donde está Dallas?»: Claude 3.5 Haiku pasa internamente por **Texas** y luego por **Austin**; si se cambia Texas por California, contesta Sacramento (Anthropic, 2025).
- Al escribir un verso que rima, elige la palabra final **antes** de escribir el verso.

</div>
</div>
</div>

<div v-click class="lema" style="margin-top: 18px">

¿Entiende? Discútanlo. Lo que sí sabemos: predecir el siguiente token, a esta escala, obliga a construir algo más que la forma.

</div>

<!--
Las dos advertencias de Bender y Gebru, sesgos y costo ambiental, siguen vigentes (lámina anterior). Lo discutido es si «solo» reproducen la forma. «Shmargaret Shmitchell» es el seudónimo con el que firmó Margaret Mitchell.
-->

---

# Para llevarse

<div class="cols cols-6-4" style="flex: 1">
<div style="font-size: 23px; line-height: 1.4">

1. Un LLM es un *transformer* que predice el siguiente **token**: un pedazo de palabra aprendido con BPE.
2. **Escala**: la pérdida baja como ley de potencia con parámetros y datos; para predecir bien hay que aprender hechos y razonamientos.
3. **Conversar**: ajuste con conversaciones escritas por personas y refuerzo con sus **preferencias**.
4. **Pensar y actuar**: escribir los pasos da más cómputo; el refuerzo con **verificadores** enseña a razonar; las **herramientas** hacen lo que la red no puede.
5. Alucinan y fallan de formas raras: hay que **verificar**.

</div>
<div>

### Para practicar

<div class="pequeno">

**Libreta:** *Un modelo de lenguaje del Quijote, letra por letra* (Unidad 6, ejemplo 7): el mismo objetivo de entrenamiento que un LLM, en miniatura.

**Lectura:** S. J. D. Prince, *Understanding Deep Learning*, capítulo 12; A. Karpathy, «Let's build GPT» y «Let's build the GPT Tokenizer» (videos, 2023 y 2024); L. Ouyang et al., «Training language models to follow instructions with human feedback» (2022).

</div>
</div>
</div>
