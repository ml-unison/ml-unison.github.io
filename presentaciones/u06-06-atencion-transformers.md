---
theme: none
title: "Seq2seq, atención y transformers"
unidad: Unidad 6
layout: portada
subtitulo: "De traducir con un solo vector a «Attention is all you need»"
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

# Seq2seq, atención y *transformers*

---
layout: pregunta
---

# «El gato negro duerme.» → «The black cat sleeps.» ¿Qué tiene de difícil para una máquina?

<v-click>

Las dos oraciones no miden lo mismo, el **orden** cambia («gato negro» → «black cat») y a veces una palabra se vuelve varias. No basta con traducir palabra por palabra: hay que **leer toda la oración** y luego **escribir otra**.

</v-click>

<!--
Pedir más ejemplos al grupo: «me lo dio» → «he gave it to me» (3 palabras → 5, con el orden al revés); «tengo hambre» → «I am hungry».
-->

---
layout: seccion
numero: 1
---

# Codificador y decodificador

Leer una oración y escribir otra.

---

# Traducir es un modelo de lenguaje… condicionado

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

Un modelo de lenguaje predice la siguiente palabra dadas las anteriores. Para traducir, se predice la siguiente palabra de la traducción $\mathbf y$ dadas las anteriores **y la oración fuente** $\mathbf x$:

$$
\Prob(y_1, \dots, y_T \mid \mathbf x) = \prod_{t=1}^{T} \Prob(y_t \mid y_{<t}, \mathbf x) .
$$

<div class="pequeno">

$\mathbf x = (x_1, \dots, x_S)$: las $S$ palabras de la fuente; $y_1, \dots, y_T$: las $T$ de la traducción, que termina con una palabra especial `<fin>`. $S$ y $T$ pueden ser distintas.

</div>
</div>
<div>

<v-click>

<div class="lema">

**Secuencia a secuencia** (*seq2seq*): una red que **lee** la fuente (el codificador) y otra que **escribe** la traducción palabra por palabra (el decodificador).

</div>

</v-click>

<v-click>

<div class="pequeno" style="margin-top: 20px">

Cho et al. (2014) y Sutskever, Vinyals y Le (2014), con redes recurrentes. El mismo esquema sirve para resumir textos, transcribir audio o describir imágenes.

</div>

</v-click>
</div>
</div>

---
clicks: 6
---

# El codificador lee; el decodificador escribe

<Seq2SeqDiagrama :paso="$clicks" />

<div class="pequeno" style="margin-top: -10px">

<span v-click="1">El último estado del codificador, $\mathbf c = \mathbf h_S$, es **toda** la oración fuente en un solo vector: el **contexto**.</span> <span v-click="2">El decodificador arranca de $\mathbf c$ y en cada paso recibe la palabra que acaba de escribir; se detiene al escribir `<fin>`.</span>

</div>

<!--
Avanzar palabra por palabra en el decodificador. La línea punteada: lo que escribe en un paso es su entrada en el siguiente.
-->

---

# Las ecuaciones

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

**Codificador.** Una red recurrente lee la fuente:

$$
\mathbf h_s = \operatorname{RNN}_{\text{cod}}\big(\mathbf h_{s-1}, \mathbf e_{x_s}\big), \quad s = 1, \dots, S,
$$

y el contexto es su último estado: $\mathbf c = \mathbf h_S$.

<div class="pequeno">

$\mathbf e_{x_s}$: el encaje de la palabra $x_s$, un vector aprendido. $\operatorname{RNN}$: un paso de una red recurrente; aquí una **GRU**, una versión ligera de la LSTM con compuertas. Si el codificador es bidireccional, $\mathbf c$ junta el último estado de cada sentido.

</div>
</div>
<div>

**Decodificador.** Otra red recurrente, con sus propios pesos, que empieza en $\mathbf s_0 = \mathbf c$:

$$
\begin{aligned}
\mathbf s_t &= \operatorname{RNN}_{\text{dec}}\big(\mathbf s_{t-1}, [\mathbf e_{y_{t-1}}; \mathbf c]\big) \\
\Prob(y_t \mid y_{<t}, \mathbf x) &= \operatorname{softmax}\big(\mathbf A \mathbf s_t + \mathbf b\big)
\end{aligned}
$$

<div class="pequeno">

$[\,\cdot\,;\,\cdot\,]$: concatenar vectores; $y_0$ = `<ini>`. $\mathbf A$, $\mathbf b$: la capa de salida, una probabilidad por palabra del vocabulario inglés.

</div>
</div>
</div>

---

# Entrenar y traducir

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

**Entrenar: forzamiento del maestro.** Al decodificador se le da como entrada la palabra **correcta** anterior, no la que él predijo. La pérdida es la entropía cruzada de cada palabra de la traducción:

$$
L(\vth) = -\frac1M \sum_{i=1}^{M} \sum_{t=1}^{T_i} \ln \Prob_{\vth}\big(y^{(i)}_t \mid y^{(i)}_{<t}, \mathbf x^{(i)}\big)
$$

<div class="pequeno">

$M$ pares de oraciones; $T_i$, la longitud de la traducción $i$; $\vth$, todos los parámetros. Así las $T$ predicciones de una oración se entrenan a la vez.

</div>
</div>
<div v-click>

**Traducir: decodificar.** Ahora no hay respuesta correcta: cada palabra escrita se vuelve la entrada del paso siguiente.

<div class="pequeno">

- **Voraz**: en cada paso, la palabra más probable.
- **Búsqueda en haz** (*beam search*): mantener las $k$ traducciones parciales más probables y extender todas; al final, la de mayor probabilidad total. Corrige errores tempranos de la voraz.

</div>

<div class="pequeno tenue" v-click>

Al entrenar nunca ve sus propios errores; al traducir, un error lo arrastra en todos los pasos siguientes.

</div>
</div>
</div>

---

# Nuestro traductor: Tatoeba

<div class="cols" style="grid-template-columns: 2fr 3fr; gap: 36px">
<div class="pequeno">

**Datos:** 144,215 pares de oraciones español–inglés de Tatoeba (CC BY), escritas y traducidas por voluntarios. Usamos las 82,063 cuyas palabras están entre las 4,000 más frecuentes del español y las 3,000 del inglés.

**Partición por oración en español**, sin fuga: 70,025 pares para entrenar, 4,012 para validar y 7,416 oraciones de prueba.

**Modelo:** encajes de 128, codificador GRU **bidireccional** (lee la oración en los dos sentidos) y decodificador GRU de 256; 2.6 millones de parámetros. Cuatro épocas en CPU.

</div>
<div>

<TraductorEjemplos />

</div>
</div>

<!--
Las traducciones son de oraciones de prueba al azar de 4, 8, 12 y 19 palabras. La corta sale casi bien; la de 8 falla por una palabra rara («stomachache» sale «pain»); en las largas, el modelo sin atención inventa. Libreta: ejemplo 8 de la Unidad 6.
-->

---

# ¿Cómo se califica una traducción? BLEU

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

Hay muchas traducciones correctas, así que no se exige igualdad: se cuentan los **$n$-gramas** (palabras, pares, ternas y cuartetas) de la traducción que también aparecen en la referencia.

$$
\text{BLEU} = \text{BP} \cdot \exp\Big(\frac14 \sum_{n=1}^{4} \ln p_n\Big)
$$

<div class="pequeno">

$p_n$: fracción de los $n$-gramas de la traducción que están en la referencia (cada uno cuenta a lo más tantas veces como aparece allá). $\text{BP} \le 1$ castiga las traducciones más **cortas** que la referencia. Papineni et al. (2002).

</div>
</div>
<div v-click>

<div class="pequeno">

Referencia: «the black cat sleeps».

| traducción | $p_1$ | $p_2$ | $p_3$ | BP |
|---|---|---|---|---|
| the black cat sleeps | 4/4 | 3/3 | 2/2 | 1 |
| the cat sleeps | 3/3 | 1/2 | 0/1 | 0.72 |
| sleeps black the cat | 4/4 | 0/3 | 0/2 | 1 |

</div>

<div class="pequeno tenue" style="margin-top: 16px">

La primera vale 100. En las otras, algún $p_n$ es 0 y el BLEU de la oración sale 0: por eso los conteos se suman sobre **todo** el conjunto de prueba antes de calcularlo. Se reporta de 0 a 100. Es tosco, pero barato y se correlaciona con el juicio humano.

</div>
</div>
</div>

---

# El cuello de botella: oraciones largas

<div class="cols" style="grid-template-columns: 3fr 2fr; gap: 36px">
<div>

<BLEULongitud :modelos="['sin']" />

</div>
<div>

BLEU global en prueba: **43.8**. Pero depende mucho de la longitud: **60.5** con 1 a 4 palabras, **21.6** con 13 a 15.

<v-click>

Toda la oración tiene que caber en un vector $\mathbf c$ de tamaño fijo. Una oración corta cabe; una larga, no: el decodificador olvida u **inventa** el resto.

</v-click>

<v-click>

<div class="pequeno tenue">

Cho et al. (2014) observaron lo mismo en su traductor: la calidad caía rápido con la longitud de la oración.

</div>

</v-click>
</div>
</div>

---
layout: seccion
numero: 2
---

# Atención

En cada paso, volver a mirar toda la oración fuente.

---
clicks: 7
---

# Atención: un contexto distinto en cada paso

<div style="width: 96%; margin: -8px auto 0">
<TraductorAtencionPasos :paso="$clicks" />
</div>

<div class="pequeno" style="margin-top: -8px">

Bahdanau, Cho y Bengio (2015): el codificador ya no entrega un solo vector sino **todos** sus estados $\mathbf h_1, \dots, \mathbf h_S$. En cada paso $t$, el decodificador los **pondera** con pesos $\alpha_{ts}$ y usa su promedio $\mathbf c_t = \sum_s \alpha_{ts}\mathbf h_s$. Los pesos son de nuestro traductor.

</div>

---

# La atención como red neuronal

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

Para cada palabra fuente $s$, una **red de una capa oculta** califica qué tan útil es para el paso $t$, mirando el estado del decodificador y el del codificador:

$$
e_{ts} = \mathbf v\T \tanh\big(\vW_a \mathbf s_{t} + \mathbf U_a \mathbf h_s\big)
$$

$$
\alpha_{ts} = \frac{e^{e_{ts}}}{\sum_{s'=1}^{S} e^{e_{ts'}}},
\qquad
\mathbf c_t = \sum_{s=1}^{S} \alpha_{ts}\, \mathbf h_s
$$

<div class="pequeno">

$\vW_a$, $\mathbf U_a$, $\mathbf v$: pesos de la red de atención, aprendidos con todo lo demás. Los $\alpha_{ts}$ son positivos y suman 1: un promedio ponderado. Bahdanau usaba $\mathbf s_{t-1}$; con $\mathbf s_t$ (Luong et al., 2015) se entrena más rápido, y así lo hace nuestro traductor.

</div>
</div>
<div v-click>

<AtencionPaso modelo="aditiva" />

</div>
</div>

<!--
Se llama atención aditiva: se suman las dos proyecciones antes de la tanh. Todo es diferenciable, así que no hace falta decirle a la red qué palabra mirar: lo aprende minimizando la entropía cruzada de la traducción.
-->

---

# Lo que aprendió a mirar

<TraductorAlineacion modelo="aditiva" />

---

# La atención rompe el cuello de botella

<div class="cols" style="grid-template-columns: 3fr 2fr; gap: 36px">
<div>

<BLEULongitud :modelos="['sin', 'aditiva']" />

</div>
<div>

| | BLEU | parámetros |
|---|---|---|
| sin atención | 43.8 | 2,557,372 |
| atención aditiva | **55.7** | 2,688,956 |

<div class="pequeno">

Con 5 % más parámetros, 12 puntos más de BLEU. Y la ventaja crece con la longitud: con 13 a 15 palabras, la atención casi **duplica** el BLEU (41.9 contra 21.6).

</div>

<div class="pequeno tenue" v-click>

Los dos se entrenaron igual: mismas épocas, misma semilla y misma base.

</div>
</div>
</div>

---
layout: seccion
numero: 3
---

# Consultas, claves y valores

La atención como una búsqueda en un diccionario.

---

# Una búsqueda suave en un diccionario

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

Un diccionario compara la **consulta** con cada **clave** y devuelve el **valor** de la que coincide. La atención lo hace en versión suave y diferenciable: devuelve un promedio de **todos** los valores, ponderado por qué tanto se parece cada clave a la consulta.

<v-click>

$$
\alpha_{ts} = \operatorname{softmax}_s\Big(\frac{\mathbf{q}_t\T \mathbf{k}_s}{\sqrt{d_k}}\Big),
\qquad
\text{salida}_t = \sum_{s} \alpha_{ts}\, \mathbf{v}_s .
$$

<div class="pequeno">

$\mathbf q_t$: consulta del paso $t$; $\mathbf k_s$, $\mathbf v_s$: clave y valor de la posición $s$; $d_k$: la dimensión de consultas y claves; $\operatorname{softmax}_s$: la softmax sobre las $S$ posiciones.

</div>

</v-click>
</div>
<div v-click>

En el traductor, con proyecciones lineales aprendidas:

$$
\mathbf q_t = \vW_Q \mathbf s_t, \quad \mathbf k_s = \vW_K \mathbf h_s, \quad \mathbf v_s = \vW_V \mathbf h_s .
$$

<div class="pequeno">

El puntaje deja de ser una red: es un **producto punto**, una medida de similitud. Luong, Pham y Manning (2015).

</div>

<div class="caja caja--idea" style="margin-top: 14px">

**Tres papeles separados.** $\mathbf q$: qué estoy buscando. $\mathbf k$: con qué me anuncio. $\mathbf v$: qué entrego si me eligen. Cada uno con su propia matriz.

</div>
</div>
</div>

---

# ¿Por qué funciona el producto punto?

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

$\mathbf q\T\mathbf k = \norm{\mathbf q}\norm{\mathbf k}\cos\theta$: grande si apuntan en la misma dirección. Las matrices $\vW_Q, \vW_K$ aprenden **qué dirección** significa «me sirves».

<v-click>

<div class="pequeno">

- **Diferenciable**: el gradiente llega a todas las posiciones, no solo a la elegida.
- **Barato**: para todos los pasos a la vez es una multiplicación de matrices, $\mathbf Q\mathbf K\T$, justo lo que una GPU hace mejor.
- **Sin distancia**: la posición 1 y la $S$ están a un solo paso de la consulta.

</div>

</v-click>
</div>
<div v-click>

<AtencionPaso modelo="punto" />

</div>
</div>

---

# Aditiva contra producto punto

<div class="cols" style="grid-template-columns: 3fr 2fr; gap: 36px">
<div>

<BLEULongitud :modelos="['sin', 'aditiva', 'producto']" />

</div>
<div>

| | BLEU | pérdida de validación |
|---|---|---|
| sin atención | 43.8 | 1.092 |
| aditiva | 55.7 | 0.822 |
| producto punto | 55.1 | 0.866 |

<div class="pequeno">

**Empate.** El producto punto no necesita la capa oculta, y para todos los pasos a la vez es una sola multiplicación de matrices. Por eso es el que se usa en los *transformers*.

</div>

<div class="pequeno tenue">

Con 16 o más palabras solo hay 49 oraciones de prueba: la diferencia ahí (31.4 contra 33.6) no es confiable.

</div>
</div>
</div>

---

# ¿Por qué dividir entre $\sqrt{d_k}$?

<div class="cols" style="grid-template-columns: 9fr 11fr; gap: 40px">
<div>

Si las $d_k$ componentes $q_j, k_j$ de $\mathbf{q}$ y $\mathbf{k}$ son independientes, con media 0 y varianza 1:

$$
\Var(q_j k_j) = \E[q_j^2]\,\E[k_j^2] = 1
\;\Rightarrow\;
\Var(\mathbf{q}\T\mathbf{k}) = d_k .
$$

<v-click>

Con $d_k = 64$ los puntajes andan en $\pm 8$: el softmax se vuelve casi *one-hot*, y su jacobiana $\operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}\T$, con $\mathbf p$ los pesos que produce, se acerca a **cero**: no fluye el gradiente.

</v-click>

<v-click>

Dividir entre $\sqrt{d_k}$ devuelve los puntajes a varianza 1 **para cualquier dimensión**. El mismo razonamiento que la inicialización de Xavier y He.

</v-click>
</div>
<div v-click>

<EscalaRaiz />

<div class="pequeno tenue">

2,000 consultas, 64 claves cada una, $\mathbf{q}, \mathbf{k} \sim \mathcal N(\mathbf 0, \mathbf I)$ (normal estándar). Con $d_k = 1024$ sin escalar, el 95 % del peso va a una sola clave y la jacobiana mide 0.065, contra 0.18 escalando.

</div>
</div>
</div>


---
layout: seccion
numero: 4
---

# *Attention is all you need*

Quitar la recurrencia y quedarse solo con la atención.

---

# El problema que queda: la recurrencia

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

Con atención, el traductor ya no depende de un solo vector. Pero codificador y decodificador **siguen siendo recurrentes**:

- $\mathbf h_s$ necesita a $\mathbf h_{s-1}$: no se puede calcular en paralelo, y una GPU tiene miles de núcleos esperando.
- Dentro de la fuente, dos palabras a distancia $n$ siguen conectadas por $n$ pasos de recurrencia.

</div>
<div v-click>

Vaswani et al. (2017): ¿y si **cada palabra atiende a todas las demás de su misma oración**, sin recurrencia?

<div class="pequeno" style="margin-top: 12px">

| capa | costo | pasos en serie | camino más largo |
|---|---|---|---|
| autoatención | $O(n^2 d)$ | $O(1)$ | $O(1)$ |
| recurrente | $O(n d^2)$ | $O(n)$ | $O(n)$ |
| convolucional | $O(k n d^2)$ | $O(1)$ | $O(\log_k n)$ |

</div>

<div class="pequeno tenue">

$n$: longitud de la secuencia; $d$: dimensión de las representaciones; $k$: ancho del filtro. Tabla 1 del artículo.

</div>
</div>
</div>

---

# Autoatención: cada palabra consulta a las demás

<div class="cols" style="grid-template-columns: 3fr 2fr; gap: 36px">
<div>

<AutoatencionDiagrama />

</div>
<div>

Cada palabra $x_i$ de la oración produce su consulta, su clave y su valor **con las mismas tres matrices**:

$$
\mathbf q_i = \vW_Q \mathbf e_i, \quad \mathbf k_i = \vW_K \mathbf e_i, \quad \mathbf v_i = \vW_V \mathbf e_i
$$

<div class="pequeno">

Su nueva representación es el promedio de los valores de **toda** la oración, ponderado por $\operatorname{softmax}(\mathbf q_i\T\mathbf k_j / \sqrt{d_k})$. «Duerme» puede ir a buscar a su sujeto, «gato», aunque estén lejos.

</div>

<div class="pequeno tenue">

Pesos dibujados a mano, para ilustrar.

</div>
</div>
</div>

---

# En forma de matrices

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

Con las $n$ palabras de la oración como renglones de $\vX \in \R^{n \times d}$:

$$
\mathbf Q = \vX\vW_Q, \qquad \mathbf K = \vX\vW_K, \qquad \mathbf V = \vX\vW_V
$$

$$
\operatorname{Atención}(\mathbf Q, \mathbf K, \mathbf V) = \operatorname{softmax}\Big(\frac{\mathbf Q\mathbf K\T}{\sqrt{d_k}}\Big)\mathbf V
$$

<div class="pequeno">

$\vW_Q, \vW_K \in \R^{d \times d_k}$, $\vW_V \in \R^{d \times d_v}$. La softmax se aplica a cada renglón. (Aquí las proyecciones multiplican por la derecha porque las palabras son renglones.)

</div>
</div>
<div>

<v-click>

<div class="pequeno">

| matriz | tamaño | qué es |
|---|---|---|
| $\mathbf Q\mathbf K\T$ | $n \times n$ | el puntaje de cada par de palabras |
| softmax | $n \times n$ | los pesos $\alpha_{ij}$; cada renglón suma 1 |
| $\cdot\,\mathbf V$ | $n \times d_v$ | una nueva representación por palabra |

</div>

</v-click>

<v-click>

<div class="nota">

Todo son multiplicaciones de matrices: las $n$ posiciones se calculan **a la vez**. El precio: la matriz $n \times n$, cuadrática en la longitud.

</div>

</v-click>
</div>
</div>

---

# Varias cabezas

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

Una sola atención promedia: si una palabra necesita a su sujeto **y** a su objeto, una sola distribución $\alpha$ los mezcla. Mejor $H$ atenciones en paralelo, cada una con sus matrices:

$$
\text{cabeza}_h = \operatorname{Atención}\big(\vX\vW_Q^{(h)}, \vX\vW_K^{(h)}, \vX\vW_V^{(h)}\big)
$$

$$
\operatorname{VariasCabezas}(\vX) = \big[\text{cabeza}_1; \dots; \text{cabeza}_H\big]\, \vW_O
$$

<div class="pequeno">

$[\,\cdot\,; \dots]$: concatenar por columnas; $\vW_O$ mezcla las cabezas. Con $d_k = d_v = d/H$ cuesta lo mismo que una sola cabeza de dimensión $d$.

</div>
</div>
<div v-click>

<div class="pequeno">

En el artículo: $d = 512$ y $H = 8$ cabezas de $d_k = 64$.

</div>

<div class="caja caja--idea" style="margin-top: 14px">

Nadie le dice a cada cabeza qué buscar. Al entrenar, unas se especializan en la palabra anterior, otras en el verbo de la oración, otras en a quién se refiere un pronombre. Más adelante lo veremos en un modelo nuestro.

</div>
</div>
</div>

---

# La posición: la atención no sabe de orden

<div class="cols" style="grid-template-columns: 9fr 11fr; gap: 40px">
<div>

Si se revuelven las palabras, la autoatención da las mismas salidas, revueltas igual: un **conjunto**, no una secuencia. Para que «el perro mordió al cartero» no sea lo mismo que «el cartero mordió al perro», se suma a cada encaje un vector que depende de su posición $p$:

$$
\begin{aligned}
\text{PE}_{p,\,2j} &= \sin\big(p / 10000^{2j/d}\big) \\
\text{PE}_{p,\,2j+1} &= \cos\big(p / 10000^{2j/d}\big)
\end{aligned}
$$

<div class="pequeno">

$j = 0, \dots, d/2 - 1$: cada par de coordenadas es un reloj con su propia frecuencia, de rápido a lento. También se pueden **aprender** (un encaje por posición).

</div>
</div>
<div>

<CodificacionPosicional />

</div>
</div>

---

# El bloque: atención, MLP y atajos

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

Un bloque *transformer* repite dos pasos, con un **atajo** (conexión residual) y una **normalización de capa** (NC) en cada uno. Con $\mathbf R$ la secuencia representada, un renglón por posición:

$$
\begin{aligned}
\mathbf R &\leftarrow \mathbf R + \operatorname{VariasCabezas}\big(\operatorname{NC}(\mathbf R)\big) \\
\mathbf R &\leftarrow \mathbf R + \operatorname{MLP}\big(\operatorname{NC}(\mathbf R)\big)
\end{aligned}
$$

<div class="pequeno">

NC: a cada renglón le resta su media y lo divide entre su desviación estándar, con escala y desplazamiento aprendidos. El MLP se aplica a cada posición por separado, con capa oculta de $4d$.

</div>
</div>
<div>

<v-click>

- La **atención** mezcla información **entre** posiciones.
- El **MLP** la procesa **dentro** de cada posición.
- Los **atajos** dejan pasar el gradiente por bloques apilados, como en las ResNet.

</v-click>

<v-click>

<div class="pequeno tenue">

El artículo normaliza después de sumar; los modelos actuales, antes (como aquí): entrena más estable con muchos bloques.

</div>

</v-click>
</div>
</div>

---
clicks: 4
---

# La arquitectura completa

<div class="cols" style="grid-template-columns: 6fr 5fr; gap: 32px">
<div style="margin-top: -18px">

<TransformerArquitectura :paso="$clicks" />

</div>
<div class="pequeno">

**Codificador**: $N$ bloques de autoatención y MLP sobre la oración fuente, todas sus palabras a la vez.

<div v-click="2">

**Decodificador**: autoatención **enmascarada**: la palabra $t$ solo puede ver las palabras $< t$ de la traducción (las que ya escribió).

</div>

<div v-click="3">

**Atención cruzada**: las consultas vienen del decodificador; las claves y los valores, de la salida del codificador. Es la atención del traductor recurrente, sin recurrencia.

</div>

<div v-click="4">

**Salida**: una capa lineal y una softmax sobre el vocabulario. En el artículo, $N = 6$.

</div>

<div class="tenue" style="margin-top: 10px">

Adaptado de Vaswani et al. (2017), fig. 1.

</div>
</div>
</div>

---

# La máscara causal

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

Al entrenar, el decodificador recibe la traducción **completa** y predice todas sus palabras a la vez. Para que la palabra $t$ no haga trampa mirando las siguientes:

$$
\operatorname{softmax}\Big(\frac{\mathbf Q\mathbf K\T}{\sqrt{d_k}} + \mathbf C\Big)\mathbf V,
\qquad
C_{ts} = \begin{cases} 0 & s \le t \\ -\infty & s > t \end{cases}
$$

<div class="pequeno">

$e^{-\infty} = 0$: el peso de toda posición futura es exactamente cero. La matriz de pesos queda **triangular inferior**.

</div>
</div>
<div v-click>

<div class="caja caja--idea">

Tres familias: **codificador–decodificador** (traducción: el artículo original, T5); solo **codificador**, sin máscara (BERT: entender y clasificar texto); solo **decodificador**, con máscara (GPT: generar texto).

</div>

<div class="pequeno" style="margin-top: 16px">

Los grandes modelos de lenguaje actuales son de la tercera familia: un modelo de lenguaje que predice la siguiente palabra, como el del *Quijote* que sigue.

</div>
</div>
</div>

---

# Lo que logró el artículo

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

En la traducción inglés→alemán y inglés→francés de WMT 2014, el *transformer* superó a los mejores sistemas, incluidos ensambles, **con una fracción del cómputo**:

<div class="pequeno">

| | inglés→alemán | inglés→francés |
|---|---|---|
| mejor anterior (un modelo) | 25.16 | 40.46 |
| *transformer* grande | **28.4** | **41.8** |

</div>

<div class="pequeno tenue">

BLEU en newstest2014 (tabla 2 de Vaswani et al., 2017). El modelo grande se entrenó 3.5 días en 8 GPU P100.

</div>
</div>
<div v-click>

<div class="caja caja--idea">

La recurrencia obligaba a procesar palabra por palabra; la atención procesa la oración completa de una vez. Eso permitió entrenar con **mucho más texto** en el mismo tiempo, y de ahí salieron BERT, GPT y todos los modelos de lenguaje actuales.

</div>

<div class="pequeno tenue" style="margin-top: 14px">

Hoy el *transformer* también se usa en imágenes (*Vision Transformer*), audio, proteínas (AlphaFold) y series de tiempo.

</div>
</div>
</div>

<!--
Mejor anterior con un solo modelo: ConvS2S (Gehring et al., 2017) en inglés→alemán (25.16) y en inglés→francés (40.46), según la tabla 2 del artículo. Los ensambles anteriores llegaban a 26.36 y 41.29. La cifra 41.8 es de la versión revisada del artículo (la primera decía 41.0).
-->

---
layout: seccion
numero: 5
---

# Un *transformer* del *Quijote*

Solo el decodificador: un modelo de lenguaje, letra por letra.

---

# El problema: predecir la siguiente letra

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

**Datos:** el *Quijote* completo (Proyecto Gutenberg), 2,110,727 caracteres de 92 símbolos. El primer 90 % para entrenar, el último 10 % (capítulos LIX a LXXIV de la segunda parte) para validar.

$$
\Prob(x_1, \dots, x_T) = \prod_{t=1}^{T} \Prob(x_t \mid x_{<t})
$$

<div class="pequeno">

$x_t$: la letra en la posición $t$; $x_{<t}$: las anteriores.

</div>
</div>
<div v-click>

Se mide con la **perplejidad**, $e^{L}$, con $L$ la entropía cruzada promedio por letra: el número efectivo de opciones entre las que duda el modelo.

<div class="pequeno">

- No saber nada (uniforme): 92.
- Contar contextos de 4 letras (5-grama): 4.40.
- Una LSTM con 359,260 parámetros: 3.96.

</div>

<div class="pequeno tenue">

Las tres cifras son de validación, con las mismas letras calificadas.

</div>
</div>
</div>

---

# Nuestro *transformer*: solo el decodificador

<div class="cols" style="grid-template-columns: minmax(0, 3fr) minmax(0, 2fr); gap: 36px">
<div>

Sin codificador ni atención cruzada: bloques de autoatención **enmascarada** y MLP sobre ventanas de $T = 128$ letras.

<div style="font-size: 22px">

<v-clicks>

- Encaje de cada letra de dimensión $d = 128$, más un encaje de **posición aprendido**.
- 2 bloques, cada uno con $H = 4$ cabezas de $d_k = 32$; 436,828 parámetros.
- Por la máscara causal, las 128 predicciones de una ventana salen de **una sola pasada**.
- La atención está escrita a mano en la libreta: `softmax(Q @ K.T / sqrt(dk) + C) @ V`.

</v-clicks>

</div>
</div>
<div>

<div style="width: 380px; margin: 0 auto">
<MapaAtencion :bloque="1" :cabeza="2" :botones="false" />
</div>

<div class="pequeno tenue">

Pesos $\alpha_{ts}$ (renglón: consulta $t$; columna: letra atendida $s$) de una cabeza sobre las últimas 40 letras de una frase: triangular por la máscara.

</div>
</div>
</div>

<!--
Nuestro transformer: d = 128, 4 cabezas (d_k = 32), 2 bloques, contexto de 128 letras, 436,828 parámetros. La atención está escrita a mano en la libreta, sin los módulos de PyTorch que la traen hecha. Esta cabeza (bloque 1, cabeza 2) pone el 97 % del peso en la letra anterior: es casi un bigrama aprendido.
-->

---

# ¿Qué aprendió cada cabeza?

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 40px">
<div class="pequeno">

Peso promedio en 64 ventanas de validación (cabeza 1.2 = bloque 1, cabeza 2); $t-1$, $t-2$, $t-3$: una, dos y tres letras antes de la posición $t$:

| cabeza | $t-1$ | $t-2$ | $t-3$ | inicio de palabra | saltos de línea |
|---|---|---|---|---|---|
| 1.1 | 0.02 | 0.05 | **0.62** | 0.13 | 0.02 |
| 1.2 | **0.97** | 0.00 | 0.00 | 0.18 | 0.02 |
| 1.3 | 0.01 | **0.93** | 0.01 | 0.16 | 0.02 |
| 2.2 | 0.06 | 0.09 | 0.08 | **0.36** | 0.02 |
| 2.4 | 0.03 | 0.03 | 0.03 | 0.03 | **0.61** |

<v-click>

Nadie programó estas reglas: salieron de minimizar la entropía cruzada.

</v-click>
</div>
<div>

<div style="width: 440px; margin: 0 auto">
<MapaAtencion :bloque="2" :cabeza="2" />
</div>

</div>
</div>

<style>
:root .slidev-layout td { padding-top: 10px; padding-bottom: 10px; }
</style>

<!--
Bloque.cabeza. Los saltos de línea son el 1.9 % de los caracteres, y la cabeza 2.4 les pone el 61 % de su peso: mide cuánto lleva la línea actual. El texto de Gutenberg tiene saltos de línea cada 70 a 75 caracteres, y por eso el texto generado también los tiene. Las cabezas 1.4, 2.1 y 2.3 (omitidas en la tabla) reparten el peso sin un patrón tan claro. Los botones cambian de cabeza.
-->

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
| LSTM | 359,260 | 3.96 |
| *transformer* | 436,828 | **3.90** |

<div class="tenue">

Las mismas 211,008 letras de validación. En los $n$-gramas, «parámetros» son los conteos que hay que guardar. 1.96 bits por carácter.

</div>
</div>
<div>

<CurvasLenguaje />

<v-click>

<div class="pequeno">

La LSTM arranca mucho más rápido (6.1 contra 10.3 a los 100 pasos): la recurrencia ya «sabe» que lo reciente importa. Con minutos de CPU, la diferencia final no permite declarar ganador.

</div>

</v-click>
</div>
</div>

---

# El camino corto de la atención

<div class="cols" style="grid-template-columns: 11fr 9fr; gap: 40px">
<div>

<GradienteDistancia :series="['lstm', 'tf']" />

</div>
<div>

La misma medición de antes, ahora con las dos redes entrenadas.

<v-click>

En las dos, lo cercano influye más: para predecir la siguiente letra, es lo que más importa.

</v-click>

<v-click>

Pero a 120 letras, en el *transformer* la influencia es $2.8 \times 10^{-3}$: **casi 200 veces** la de la LSTM. Ninguna letra de la ventana está a más de un paso de atención.

</v-click>
</div>
</div>

---

# ¿Dónde duda el modelo?

Sorpresa $-\log_2 \Prob(x_t \mid x_{<t})$ del *transformer* en cada letra $x_t$ de una frase de validación, en bits:

<SorpresaLetras />

<v-clicks>

- Lo caro es **empezar** una palabra («q» de «que»: 6.2 bits) y las palabras raras: «Durmamos» cuesta 29 bits en total.
- Dentro de una palabra común, casi nada: la «u» y la «e» de «que» cuestan 0.0 y 0.07 bits.
- «—dijo Sancho»: la única duda es la «S» (2.1 bits), entre Sancho y don Quijote.

</v-clicks>

<!--
Frase del capítulo LIX de la segunda parte (validación). Promedio en la frase: 1.72 bits por letra, menos que los 1.96 del promedio de validación. Los espacios son baratos: saber que una palabra terminó es fácil. Pasar el ratón sobre una letra muestra sus bits.
-->

---

# Generar texto: la temperatura

<div class="cols" style="grid-template-columns: 6fr 14fr; gap: 36px">
<div>

Se muestrea una letra de $\Prob(x_t \mid x_{<t})$, se agrega al contexto y se repite. La **temperatura** $\tau$ divide los *logits* $z_k$, uno por cada símbolo $k$:

$$
p_k(\tau) = \frac{e^{z_k/\tau}}{\sum_{k'} e^{z_{k'}/\tau}} .
$$

<div class="pequeno">

$\tau \to 0$: siempre la más probable. $\tau = 1$: el modelo tal cual. $\tau > 1$: más plana, hacia la uniforme.

</div>
</div>
<div>

<TextoTemperatura />

</div>
</div>

<!--
Mismo inicio y misma semilla para las tres temperaturas. Con 0.5: frases hechas del libro, palabras reales, sin sentido. Con 0.8: «vuesa merced», un turno de diálogo con raya, palabras inventadas pronunciables. Con 1.2: las palabras se descomponen. Las líneas miden entre 60 y 80 caracteres, como en el archivo de Gutenberg: es la cabeza 2.4, la de los saltos de línea.
-->

---

# Para llevarse

<div class="cols cols-6-4" style="flex: 1">
<div style="font-size: 23px; line-height: 1.4">

1. **Seq2seq**: un codificador lee la fuente y un decodificador escribe la traducción palabra por palabra; se entrena con forzamiento del maestro.
2. Un solo vector de contexto es un **cuello de botella**: la calidad cae con la longitud de la oración.
3. **Atención**: en cada paso, un promedio de todos los estados de la fuente, con pesos que calcula una red (aditiva) o un producto punto entre **consultas y claves**, escalado por $\sqrt{d_k}$.
4. **Transformer**: autoatención de varias cabezas, posición, atajos y MLP, sin recurrencia; todo en paralelo, a cambio de un costo $O(n^2)$.
5. Solo el decodificador, con máscara causal, es un modelo de lenguaje: la base de los modelos actuales.

</div>
<div>

### Para practicar

<div class="pequeno">

**Libretas:** *Un traductor con atención* (ejemplo 8) y *Un modelo de lenguaje del Quijote, letra por letra* (ejemplo 7), de la Unidad 6.

**Lectura:** A. Vaswani et al., «Attention is all you need», NeurIPS 2017; D. Bahdanau, K. Cho y Y. Bengio, «Neural machine translation by jointly learning to align and translate», ICLR 2015; J. Alammar, «The Illustrated Transformer» (2018); S. J. D. Prince, *Understanding Deep Learning*, capítulo 12.

</div>
</div>
</div>
