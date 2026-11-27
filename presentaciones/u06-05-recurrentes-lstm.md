---
theme: none
title: "Redes recurrentes y LSTM"
unidad: Unidad 6
layout: portada
subtitulo: "Un modelo de lenguaje del Quijote, letra por letra"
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

# Redes recurrentes y LSTM

---
layout: pregunta
---

# «En un lugar de la Man…» ¿Qué letra sigue? ¿Y después de «dijo »?

<v-click>

La primera, casi segura: una «c». La segunda puede ser casi cualquiera. Un **modelo de lenguaje** es eso: una distribución de probabilidad para lo que sigue, dado lo que ya se leyó.

</v-click>

<!--
Dejar que el grupo conteste en voz alta. La idea que hay que sacar: la incertidumbre depende del contexto, y a veces el contexto útil está lejos ("dijo" pide un sujeto; quién habla se decidió líneas atrás).
-->

---

# Predecir la siguiente letra

<div class="cols" style="grid-template-columns: minmax(0, 9fr) minmax(0, 11fr); gap: 40px">
<div>

**Datos:** el *Quijote* completo (Proyecto Gutenberg), **2,110,727 caracteres** de **92 símbolos**: letras, acentos, puntuación, rayas de diálogo, espacios y saltos de línea.

<v-click>

**Partición por posición, no al azar:** el primer 90 % (1,899,654 letras) para entrenar; el último 10 % (los capítulos LIX a LXXIV de la segunda parte) para validar.

</v-click>

<v-click>

<div class="pequeno tenue">

Partir letra por letra al azar dejaría a las vecinas de cada letra de validación en el entrenamiento: mediríamos memoria, no predicción.

</div>

</v-click>
</div>
<div>

<v-click>

Con $x_t$ la letra en la posición $t = 1, \dots, T$ (subíndice $t$, como en una serie de tiempo) y $x_{<t}$ las anteriores, por la regla de la cadena, **sin suponer nada**:

$$
\Prob(x_1, \dots, x_T) = \prod_{t=1}^{T} \Prob(x_t \mid x_{<t}) .
$$

</v-click>

<v-click>

Cada factor es un clasificador de 92 clases cuya «etiqueta» es la letra que sigue (aprendizaje **autosupervisado**); se entrena minimizando la **entropía cruzada** promedio ($\vth$: los parámetros):

$$
L(\vth) = -\frac1T \sum_{t=1}^{T} \ln \Prob_{\vth}(x_t \mid x_{<t}) .
$$

</v-click>
</div>
</div>

---

# Perplejidad: el número efectivo de opciones

<div class="cols" style="grid-template-columns: 9fr 11fr; gap: 48px">
<div>

$$
\text{perplejidad} = e^{L} = \Big(\prod_{t=1}^{T} \frac{1}{\Prob_{\vth}(x_t \mid x_{<t})}\Big)^{1/T}
$$

con $L$ la entropía cruzada promedio en las $T$ letras. Si el modelo duda **por igual entre $m$ opciones** (y la correcta está entre ellas), la perplejidad es exactamente $m$.

<v-clicks>

- No saber nada (uniforme): **92**.
- Solo las frecuencias de cada letra: **21.1**.
- Mirar la letra anterior (bigrama): **10.0**.

</v-clicks>

<div v-click class="pequeno tenue">

En bits por carácter: $\log_2(\text{perplejidad})$.

</div>
</div>
<div>

<SiguienteLetra />

</div>
</div>

<!--
Las gráficas son del bigrama de Laplace. Después de una "q" hay prácticamente una sola opción (perplejidad local 1.04); después de un espacio, una veintena (21.8). La perplejidad de un modelo es el promedio geométrico de esas dudas sobre todo el texto.
-->

---

# $n$-gramas: contar contextos

<div class="cols" style="grid-template-columns: 11fr 9fr; gap: 40px">
<div>

<div style="width: 90%; margin: 0 auto">
<NgramasCurva v-if="$clicks < 1" :suave="false" />
<NgramasCurva v-else />
</div>

<div v-click="2" class="nota">

Con 7 letras de contexto, el **18 %** de los 7-gramas de validación nunca aparece en 1.9 millones de letras. «dijo don Quijo» y «dijo don Quij» son filas **sin relación**: hace falta compartir información entre contextos parecidos.

</div>
</div>
<div>

Un $n$-grama usa como contexto $c$ las $n - 1$ letras anteriores, con el **suavizado de Laplace** de Bayes ingenuo:

$$
\hat \Prob(x \mid c) = \frac{\#(c, x) + \alpha}{\#(c) + \alpha V} ,
$$

con $\#(c, x)$ las veces que la letra $x$ sigue al contexto $c$, $\#(c)$ las veces que aparece $c$, $V = 92$ símbolos y $\alpha > 0$ el suavizado.

<div v-click="1">

Con $\alpha = 0.01$ el mejor es $n = 5$: **4.40**. Después, la validación empeora: la curva típica del sobreajuste.

</div>
</div>
</div>

<!--
Elegimos α mirando la validación; con rigor habría que reservar un tercer conjunto. El 5-grama con α = 0.01 guarda 137,848 conteos distintos: es un rival serio y lo usaremos como línea base.
-->

---
layout: seccion
numero: 1
---

# Redes recurrentes

Un estado que resume todo lo leído.

---
clicks: 4
---

# Leer letra por letra, con memoria

<div style="width: 92%; margin: -8px auto 0">
<RNNDesenrollada :paso="$clicks" />
</div>

<div class="cols" style="gap: 40px; margin-top: -4px">
<div class="pequeno">

Una **red recurrente** (RNN) lee una letra $x_t$ a la vez y actualiza un **estado** $\mathbf h_t$: un vector que resume todo lo leído hasta ahí. Con el estado predice la letra que sigue.

</div>
<div class="pequeno" v-click="1">

Desenrollada en el tiempo es una red de $T$ capas, una por letra, pero con **los mismos pesos** $\vW, \mathbf U, \mathbf A$ en todas: lo que aprende sobre «a» después de «M» le sirve en cualquier posición del texto.

</div>
</div>

<!--
Avanzar letra por letra: en cada paso la red recibe una letra y el estado anterior, y produce el nuevo estado y una predicción. La flecha horizontal es la memoria. La comparación útil: igual que una convolución usa el mismo filtro en cada posición de la imagen, la RNN usa la misma celda en cada posición del texto.
-->

---

# Las ecuaciones de un paso

<div class="cols" style="grid-template-columns: 11fr 9fr; gap: 48px">
<div>

$$
\mathbf{h}_t = \tanh\big(\vW\mathbf{h}_{t-1} + \mathbf U\mathbf{e}_{x_t} + \mathbf{b}_h\big)
$$

$$
\Prob(x_{t+1} \mid x_{\le t}) = \operatorname{softmax}\big(\mathbf A\mathbf{h}_t + \mathbf{b}_y\big)
$$

<div class="pequeno">

- $\mathbf h_t \in \R^m$: el estado tras leer la letra $t$; $\mathbf h_0 = \mathbf 0$.
- $\mathbf{e}_{x_t} \in \R^d$: el **encaje** de la letra, un renglón aprendido de una matriz $\mathbf E$ de $V \times d$ (lo mismo que multiplicar el vector *one-hot* de la letra por $\mathbf E$).
- $\vW$ ($m \times m$) mezcla la memoria; $\mathbf U$ ($m \times d$) mete la letra nueva; $\mathbf A$ ($V \times m$) y la softmax dan las $V$ probabilidades; $\mathbf b_h, \mathbf b_y$ son sesgos.

</div>
</div>
<div>

<v-click>

**El número de parámetros no depende de $T$.** Con $V = 92$ símbolos, $d = 64$ y $m = 256$:

<div class="pequeno">

| | tamaño | parámetros |
|---|---|---|
| $\mathbf E$ | $92 \times 64$ | 5,888 |
| $\mathbf U$ | $256 \times 64$ | 16,384 |
| $\vW$ | $256 \times 256$ | 65,536 |
| $\mathbf A$, $\mathbf b_h$, $\mathbf b_y$ | | 23,900 |

</div>

</v-click>

<v-click>

<div class="pequeno tenue">

La misma red lee una palabra o una novela entera: solo cambia cuántas veces se aplica el paso.

</div>

</v-click>
</div>
</div>

---
clicks: 3
---

# Una RNN diminuta, con números

<RNNJuguete :paso="$clicks" />

---
layout: seccion
numero: 2
---

# Retropropagación en el tiempo

Desenrollar la red y aplicar la regla de la cadena.

---
clicks: 5
---

# El gradiente regresa letra por letra

<div style="width: 86%; margin: -12px auto 0">
<RNNDesenrollada modo="atras" :paso="$clicks" />
</div>

<div class="cols" style="gap: 40px; margin-top: -6px">
<div class="pequeno">

La pérdida de la ventana es $L = \frac1T\sum_t \ell_t$, con $\ell_t = -\ln \Prob(x_{t+1} \mid x_{\le t})$. Desenrollada, la RNN es un grafo de cómputo: se retropropaga **del final al principio** (*backpropagation through time*, BPTT).

</div>
<div class="pequeno">

<span v-click="1">Cada estado recibe gradiente por **dos caminos**: de su predicción y del estado siguiente, que ya acumuló lo que viene después.</span> <span v-click="5">Como $\vW, \mathbf U, \mathbf A$ son **los mismos** en todas las columnas, su gradiente **suma** lo que aporta cada una.</span>

</div>
</div>

---

# Las cuentas de la retropropagación en el tiempo

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

Llamemos $\boldsymbol\delta_t = \partial L / \partial \mathbf h_t$. Se calcula **hacia atrás**, de $t = T$ a $t = 1$:

$$
\boldsymbol\delta_t = \underbrace{\frac1T\frac{\partial \ell_t}{\partial \mathbf h_t}}_{\text{su predicción}} + \underbrace{\Big(\frac{\partial \mathbf h_{t+1}}{\partial \mathbf h_t}\Big)\!\T \boldsymbol\delta_{t+1}}_{\text{lo que viene después}}
$$

$$
\frac{\partial \mathbf h_{t+1}}{\partial \mathbf h_t} = \operatorname{diag}\big(1 - \mathbf h_{t+1}^2\big)\,\vW
$$

<div class="pequeno">

con $\boldsymbol\delta_{T+1} = \mathbf 0$; $1 - h^2$ es la derivada de $\tanh$, entrada por entrada.

</div>
</div>
<div>

<v-click>

Con $\boldsymbol\gamma_t = (1 - \mathbf h_t^2) \odot \boldsymbol\delta_t$ el gradiente que llega a la entrada de la $\tanh$ ($\odot$: producto entrada por entrada), los pesos compartidos **suman** sobre el tiempo:

$$
\frac{\partial L}{\partial \vW} = \sum_{t=1}^{T} \boldsymbol\gamma_t\, \mathbf h_{t-1}\T,
\qquad
\frac{\partial L}{\partial \mathbf U} = \sum_{t=1}^{T} \boldsymbol\gamma_t\, \mathbf e_{x_t}\T,
\qquad
\frac{\partial L}{\partial \mathbf b_h} = \sum_{t=1}^{T} \boldsymbol\gamma_t .
$$

</v-click>

<v-click>

<div class="pequeno tenue">

Es la retropropagación de siempre en el grafo desenrollado; nadie la programa a mano: la diferenciación automática de PyTorch la hace sola. Pero hay que **guardar los $T$ estados** del paso hacia adelante: la memoria crece con $T$.

</div>

</v-click>
</div>
</div>

---
clicks: 3
---

# La retropropagación en el tiempo, con números

<BPTTJuguete :paso="$clicks" />

---

# En la práctica: ventanas

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

No se desenrolla el *Quijote* entero (2.1 millones de pasos): se cortan **ventanas** de $T$ letras y se retropropaga solo dentro de cada una (**BPTT truncada**).

<v-click>

<div class="pequeno">

**Nuestro entrenamiento:** minilotes de 32 ventanas de $T = 128$ letras, tomadas al azar del texto de entrenamiento; en cada ventana la red predice las 128 letras siguientes a la vez (la entrada desplazada una letra). El estado empieza en $\mathbf 0$ en cada ventana.

</div>

</v-click>
</div>
<div>

<v-click>

<Caja tipo="cuidado" nombre="consecuencias">

- La red **no puede** usar nada a más de 128 letras: no está en su ventana.
- Las primeras letras de una ventana casi no tienen contexto. Por eso evaluamos solo las últimas 64 de cada ventana de validación.
- Que la dependencia quepa en la ventana no basta: el gradiente tiene que **llegar** de un extremo al otro.

</Caja>

</v-click>
</div>
</div>

---

# El gradiente es un producto de jacobianas

<div class="cols" style="grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 48px">
<div>

Si desenrollamos la recurrencia de $\boldsymbol\delta_t$, lo que la última predicción le dice al estado $t$ pasa por **todos** los pasos intermedios:

$$
\frac{\partial \mathbf{h}_T}{\partial \mathbf{h}_t} = \prod_{s=t+1}^{T} \operatorname{diag}\big(1 - \mathbf{h}_s^2\big)\, \vW .
$$

<div class="pequeno">

Un producto de $T - t$ matrices, una por cada letra de distancia.

</div>
</div>
<div v-click>

Como $0 < 1 - h^2 \le 1$, cada factor tiene norma a lo más $\norm{\vW}_2$, el mayor valor singular de $\vW$. Entonces

$$
\Big\lVert\frac{\partial \mathbf{h}_T}{\partial \mathbf{h}_t}\Big\rVert_2 \le \norm{\vW}_2^{\,T-t} :
$$

una cota **exponencial** en la distancia. Si $\norm{\vW}_2 < 1$, lo lejano no llega. Si los valores singulares son mayores que 1, el producto puede crecer sin control.

</div>
</div>

---

# El gradiente se desvanece o explota

<div class="cols" style="grid-template-columns: minmax(0, 3fr) minmax(0, 2fr); gap: 40px">
<div>

<JacobianasRNN />

</div>
<div>

RNN de 256 unidades con $\vW = \rho\,\mathbf O$: $\mathbf O$ ortogonal y $\rho$ su escala, que fija $\norm{\vW}_2 = \rho$.

<v-click>

Con $\rho = 0.8$, $\norm{\partial \mathbf h_T / \partial \mathbf h_t}$ cae a $10^{-10}$ a 50 letras; con $\rho = 3$, sube a $10^{13}$ a 100.

</v-click>

<v-click>

<div class="pequeno">

Es el mismo desvanecimiento de las redes profundas, agravado: aquí se multiplica **la misma** matriz una y otra vez.

</div>

</v-click>
</div>
</div>

<!--
Con ρ = 1 también se desvanece: las derivadas de tanh son menores que 1. La franja buena (aquí cerca de ρ = 1.5) es angosta y depende de cuánto se saturan las tanh, o sea, de los datos.
-->

---

# Contra la explosión: recortar el gradiente

<div class="cols" style="grid-template-columns: 9fr 11fr; gap: 40px">
<div>

Si la norma del gradiente completo $\mathbf g$ (respecto a todos los parámetros) pasa de un umbral $\gamma$, se reescala:

$$
\mathbf{g} \leftarrow \mathbf{g} \cdot \min\Big(1, \frac{\gamma}{\norm{\mathbf{g}}}\Big) .
$$

La dirección se conserva; el paso no se dispara.

<v-click>

En nuestra LSTM, con $\gamma = 1$: mediana **0.13**, y el recorte actuó en **2 de 1,200 pasos**, los dos al principio.

</v-click>

<v-click>

<div class="nota">

Es un seguro barato. Contra el **desvanecimiento** no sirve reescalar: hay que cambiar la arquitectura.

</div>

</v-click>
</div>
<div>

<NormaRecorte />

</div>
</div>

---

# La RNN simple en el *Quijote*

<div class="cols" style="grid-template-columns: 11fr 9fr; gap: 40px">
<div>

<GradienteDistancia :series="['rnn_simple']" />

</div>
<div>

Una RNN de 256 unidades, con las mismas ventanas y los mismos 1,200 pasos que usaremos para la LSTM: 111,964 parámetros.

<v-click>

Perplejidad de validación **4.17**: ya le gana al 5-grama (4.40) con menos parámetros. Compartir información entre contextos parecidos funciona.

</v-click>

<v-click>

<div class="pequeno">

Pero mide cuánto influye cada letra anterior en el gradiente de la última predicción: $6.7 \times 10^{-6}$ a 30 letras, $3 \times 10^{-11}$ a 60 y $3 \times 10^{-22}$ a 120. Aprende de las **últimas letras** y casi nada de más atrás.

</div>

</v-click>
</div>
</div>

<!--
La tasa de aprendizaje se eligió entre 0.002, 0.005, 0.01 y 0.02 (la mejor fue 0.01). La medición: norma del gradiente de la pérdida de la última letra respecto del encaje de cada letra anterior, relativa a la de la propia posición, promedio de 64 ventanas de validación.
-->

---
layout: seccion
numero: 3
---

# LSTM

Una memoria que se borra multiplicando y se escribe sumando.

---

# La idea: una cinta de memoria con válvulas

<div class="cols" style="grid-template-columns: 3fr 2fr; gap: 36px">
<div>

<LSTMCelda resalta="celda" />

</div>
<div>

La **LSTM** (*long short-term memory*; Hochreiter y Schmidhuber, 1997) agrega al estado $\mathbf h_t$ una **celda** $\mathbf c_t$: la cinta dorada de arriba.

<v-click>

<div class="pequeno">

En la cinta no hay matrices ni $\tanh$: en cada paso solo se **borra** una parte (multiplicando por un número entre 0 y 1) y se **escribe** algo nuevo (sumando).

</div>

</v-click>

<v-click>

<div class="pequeno">

Cuánto borrar, cuánto escribir y cuánto leer lo deciden tres **compuertas**: vectores con valores en $(0, 1)$ que la red calcula en cada paso a partir de $\mathbf h_{t-1}$ y la letra nueva. Son válvulas **aprendidas**.

</div>

</v-click>
</div>
</div>

<div class="pequeno tenue" style="margin-top: -8px">Diagrama adaptado de C. Olah, «Understanding LSTM Networks» (2015).</div>

---

# 1 · La compuerta de olvido: ¿qué borro?

<div class="cols" style="grid-template-columns: 3fr 2fr; gap: 36px">
<div>

<LSTMCelda resalta="olvido" />

</div>
<div>

$$
\mathbf f_t = \sigma\big(\vW_f \mathbf h_{t-1} + \mathbf U_f \mathbf e_{x_t} + \mathbf b_f\big)
$$

<div class="pequeno">

$\sigma$: la logística, aplicada entrada por entrada, así que cada $f_{t,j} \in (0, 1)$. $\vW_f, \mathbf U_f, \mathbf b_f$: pesos y sesgo propios de esta compuerta.

</div>

<v-click>

<div class="pequeno">

Multiplica a la celda: $f_{t,j} \approx 1$ **conserva** la entrada $j$ de la memoria; $f_{t,j} \approx 0$ la **borra**.

</div>

</v-click>

<v-click>

<div class="nota">

Ejemplo: al cerrar un inciso «—dijo Sancho—», ya no hace falta recordar que estábamos dentro del inciso.

</div>

</v-click>
</div>
</div>

---

# 2 · Entrada y candidato: ¿qué escribo?

<div class="cols" style="grid-template-columns: 3fr 2fr; gap: 36px">
<div>

<LSTMCelda resalta="entrada" />

</div>
<div>

$$
\begin{aligned}
\mathbf i_t &= \sigma\big(\vW_i \mathbf h_{t-1} + \mathbf U_i \mathbf e_{x_t} + \mathbf b_i\big) \\
\tilde{\mathbf c}_t &= \tanh\big(\vW_c \mathbf h_{t-1} + \mathbf U_c \mathbf e_{x_t} + \mathbf b_c\big)
\end{aligned}
$$

<div class="pequeno">

El **candidato** $\tilde{\mathbf c}_t$, con valores en $(-1, 1)$, es lo que se podría escribir; la compuerta de **entrada** $\mathbf i_t \in (0, 1)$ decide cuánto de él se escribe de verdad.

</div>

<v-click>

<div class="nota">

Ejemplo: al leer una raya «—» después de un salto de línea, escribir «empezó un diálogo».

</div>

</v-click>
</div>
</div>

---

# 3 · Actualizar la celda: borrar y escribir

<div class="cols" style="grid-template-columns: 3fr 2fr; gap: 36px">
<div>

<LSTMCelda resalta="actualiza" />

</div>
<div>

$$
\mathbf c_t = \mathbf f_t \odot \mathbf c_{t-1} + \mathbf i_t \odot \tilde{\mathbf c}_t
$$

<div class="pequeno">

$\odot$: producto entrada por entrada.

</div>

<v-click>

<div class="pequeno">

| | $c_{t-1}$ | $f_t$ | $i_t$ | $\tilde c_t$ | $c_t$ |
|---|---|---|---|---|---|
| conservar | 0.8 | 1.0 | 0.0 | 0.7 | **0.80** |
| reemplazar | −0.5 | 0.1 | 0.9 | 0.6 | **0.49** |
| mezclar | 0.3 | 0.9 | 0.5 | −0.4 | **0.07** |

</div>

</v-click>

<v-click>

<div class="pequeno tenue">

Tres entradas de una celda: la primera se queda igual, la segunda se reemplaza y la tercera combina lo viejo con lo nuevo.

</div>

</v-click>
</div>
</div>

---

# 4 · La compuerta de salida: ¿qué leo?

<div class="cols" style="grid-template-columns: 3fr 2fr; gap: 36px">
<div>

<LSTMCelda resalta="salida" />

</div>
<div>

$$
\begin{aligned}
\mathbf o_t &= \sigma\big(\vW_o \mathbf h_{t-1} + \mathbf U_o \mathbf e_{x_t} + \mathbf b_o\big) \\
\mathbf h_t &= \mathbf o_t \odot \tanh(\mathbf c_t)
\end{aligned}
$$

<div class="pequeno">

La celda guarda más de lo que hace falta **ahora**. La compuerta de salida decide qué parte de la memoria se usa en este paso: $\mathbf h_t$ va a la predicción, $\operatorname{softmax}(\mathbf A\mathbf h_t + \mathbf b_y)$, y al paso siguiente.

</div>

<v-click>

<div class="nota">

Ejemplo: «estoy en un diálogo» importa al llegar a un salto de línea; a media palabra, casi no.

</div>

</v-click>
</div>
</div>

---

# La LSTM completa

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 40px">
<div>

<LSTMCelda />

<div class="pequeno tenue">

Diagrama adaptado de C. Olah (2015).

</div>
</div>
<div>

$$
\begin{aligned}
\mathbf f_t &= \sigma(\vW_f \mathbf h_{t-1} + \mathbf U_f \mathbf e_{x_t} + \mathbf b_f) && \text{olvido}\\
\mathbf i_t &= \sigma(\vW_i \mathbf h_{t-1} + \mathbf U_i \mathbf e_{x_t} + \mathbf b_i) && \text{entrada}\\
\tilde{\mathbf c}_t &= \tanh(\vW_c \mathbf h_{t-1} + \mathbf U_c \mathbf e_{x_t} + \mathbf b_c) && \text{candidato}\\
\mathbf o_t &= \sigma(\vW_o \mathbf h_{t-1} + \mathbf U_o \mathbf e_{x_t} + \mathbf b_o) && \text{salida}\\
\mathbf c_t &= \mathbf f_t \odot \mathbf c_{t-1} + \mathbf i_t \odot \tilde{\mathbf c}_t && \text{celda}\\
\mathbf h_t &= \mathbf o_t \odot \tanh(\mathbf c_t) && \text{estado}
\end{aligned}
$$

<v-click>

<div class="pequeno">

Cuatro capas en lugar de una: **4 veces** los parámetros de una RNN con el mismo estado, $4m(m + d + 1)$. Con $m = 256$ y $d = 64$, 328,704 (PyTorch guarda dos sesgos por capa: 329,728).

</div>

</v-click>
</div>
</div>

---

# Por qué no se desvanece: la autopista

<div class="cols" style="grid-template-columns: 3fr 2fr; gap: 36px">
<div>

<LSTMCelda resalta="celda" gradiente />

</div>
<div>

Por el camino de la cinta,

$$
\frac{\partial \mathbf{c}_t}{\partial \mathbf{c}_{t-1}} = \operatorname{diag}(\mathbf{f}_t) :
$$

**sin $\vW$ ni $\tanh$**. Si $f_{t,j} \approx 1$ durante muchos pasos, el gradiente viaja por la entrada $j$ casi intacto.

<v-click>

<div class="pequeno">

Y la red **aprende** cuándo abrir y cuándo cerrar esa autopista. Truco común: iniciar $\mathbf b_f$ en 1, para que al principio la celda recuerde de más (Jozefowicz, Zaremba y Sutskever, 2015).

</div>

</v-click>

<v-click>

<div class="pequeno tenue">

Es la misma idea que las conexiones residuales, donde cada bloque suma a su entrada $\va$ una corrección $F(\va)$: $\partial(\va + F(\va))/\partial\va = \mathbf I + \cdots$

</div>

</v-click>
</div>
</div>

<!--
Hay otros caminos: f, i y o dependen de h_{t-1}, y por ahí sí pasan W y las tanh. La autopista es el camino directo de c_{t-1} a c_t; basta con que exista uno bueno para que el gradiente llegue.
-->

---

# La autopista, medida

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 36px">
<div>

<HistOlvido />

</div>
<div v-click>

<GradienteDistancia :series="['rnn_simple', 'lstm']" />

</div>
</div>

<div class="cols" style="gap: 36px; margin-top: -4px">
<div class="pequeno">

Sin entrenar, la compuerta de olvido de todas las unidades vale alrededor de $\sigma(0) = 0.5$. Entrenada, **107 de 256** unidades tienen un promedio mayor que 0.9: recuerdan por muchos pasos.

</div>
<div class="pequeno" v-click>

A 120 letras, la influencia en el gradiente es $1.5 \times 10^{-5}$ en la LSTM contra $3 \times 10^{-22}$ en la RNN simple: lo lejano sí llega.

</div>
</div>

---

# ¿Qué guarda la celda?

<LSTMUnidades />

<div class="pequeno tenue" style="margin-top: 6px">

Buscamos entre las 256 unidades de la LSTM entrenada la que mejor sigue cada propiedad. Nadie le dio estas propiedades: le sirvieron para predecir. El diálogo no lo sigue ninguna unidad sola (la mejor, $r = 0.20$): estará repartido entre varias.

</div>

---

# GRU: la versión ligera

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

Cho et al. (2014) juntaron celda y estado, y olvido y entrada, en una sola compuerta de **actualización** $\mathbf z_t$:

$$
\begin{aligned}
\mathbf z_t &= \sigma(\vW_z \mathbf h_{t-1} + \mathbf U_z \mathbf e_{x_t} + \mathbf b_z) \\
\mathbf r_t &= \sigma(\vW_r \mathbf h_{t-1} + \mathbf U_r \mathbf e_{x_t} + \mathbf b_r) \\
\tilde{\mathbf h}_t &= \tanh\big(\vW_h (\mathbf r_t \odot \mathbf h_{t-1}) + \mathbf U_h \mathbf e_{x_t} + \mathbf b_h\big) \\
\mathbf h_t &= (1 - \mathbf z_t) \odot \mathbf h_{t-1} + \mathbf z_t \odot \tilde{\mathbf h}_t
\end{aligned}
$$

<div class="pequeno">

$\mathbf r_t$: compuerta de **reinicio**, cuánto del estado anterior usar para el candidato $\tilde{\mathbf h}_t$.

</div>
</div>
<div>

<v-click>

La última línea es la autopista: si $z_{t,j} \approx 0$, la entrada $j$ del estado pasa **tal cual**.

</v-click>

<v-click>

<div class="pequeno">

Tres capas en lugar de cuatro: 25 % menos parámetros. En la práctica, LSTM y GRU suelen empatar (Chung et al., 2014; Jozefowicz et al., 2015); la LSTM sigue siendo la referencia.

</div>

</v-click>

<v-click>

```python
nn.RNN(64, 256)    # 82,432 parámetros
nn.GRU(64, 256)    # 247,296
nn.LSTM(64, 256)   # 329,728
```

</v-click>
</div>
</div>

---

# Resultados en validación

<div class="cols" style="grid-template-columns: 9fr 11fr; gap: 36px">
<div class="pequeno">

| modelo | parámetros | perplejidad |
|---|---|---|
| uniforme | 0 | 92 |
| unigrama | 92 | 21.13 |
| bigrama (Laplace) | 8,464 | 10.02 |
| 5-grama ($\alpha = 0.01$) | 137,848 | 4.40 |
| RNN simple | 111,964 | 4.17 |
| LSTM | 359,260 | **3.96** |

<div class="tenue">

Las mismas 211,008 letras de validación. En los $n$-gramas, «parámetros» son los conteos que hay que guardar. La LSTM: 1.99 bits por carácter.

</div>
</div>
<div>

<CurvasLenguaje :modelos="['rnn', 'lstm']" />

<v-click>

<div class="pequeno">

Con unos minutos de CPU, la LSTM baja de 4 opciones efectivas por letra. Y lo que gana sobre la RNN simple viene de usar contexto más lejano.

</div>

</v-click>
</div>
</div>

---
layout: pregunta
---

# La LSTM carga todo lo leído en un vector de 256 números y lo lleva paso a paso. ¿Hay otra forma?

<v-click>

En lugar de **cargar** el pasado, ir a **buscar** en él lo que haga falta, directamente, sin importar a qué distancia esté. Es la idea de la **atención**.

</v-click>

---

# Para llevarse

<div class="cols cols-6-4" style="flex: 1">
<div style="font-size: 23px; line-height: 1.4">

1. Un modelo de lenguaje factoriza $\Prob(x_1, \dots, x_T) = \prod_t \Prob(x_t \mid x_{<t})$; la **perplejidad** $e^L$ es el número efectivo de opciones. Los $n$-gramas no comparten información entre contextos.
2. Una RNN aplica **la misma celda** en cada letra y lleva un **estado** $\mathbf h_t$; sus parámetros no dependen de la longitud.
3. Se entrena con **retropropagación en el tiempo**: el grafo desenrollado, recorrido de atrás hacia adelante; los pesos compartidos suman las contribuciones de cada paso.
4. El gradiente es un **producto de jacobianas**: se desvanece o explota. El recorte es un seguro contra la explosión.
5. La **LSTM** agrega una celda que se borra multiplicando y se escribe sumando, controlada por compuertas aprendidas: una autopista para el gradiente.

</div>
<div>

### Para practicar

<div class="pequeno">

**Libreta:** *Un modelo de lenguaje del Quijote, letra por letra* (Unidad 6, ejemplo 7).

**Lectura:** I. Goodfellow, Y. Bengio y A. Courville, *Deep Learning*, capítulo 10; C. Olah, «Understanding LSTM Networks» (2015); A. Karpathy, «The Unreasonable Effectiveness of Recurrent Neural Networks» (2015); A. Zhang et al., *Dive into Deep Learning*, capítulos 9 y 10.

</div>
</div>
</div>
