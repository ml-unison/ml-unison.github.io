---
theme: none
title: "Interpretabilidad y explicabilidad"
unidad: Unidad 5
layout: portada
subtitulo: "Modelos que se pueden leer y explicaciones de cajas negras, con las casas de Ames"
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
  Reconocimiento de Patrones · Unidad 5 · Licenciatura en Ciencias de la Computación, Universidad de Sonora.
---

# Interpretabilidad y explicabilidad

---
layout: pregunta
---

# Un modelo predice muy bien qué pacientes con neumonía van a morir. ¿Lo usarías para decidir a quién hospitalizar?

<v-click>

Antes habría que saber **qué aprendió**. Un buen error de prueba no basta: los datos de prueba tienen los mismos sesgos que los de entrenamiento.

</v-click>

<!--
Dejar que el grupo responda. Lo normal es que digan que sí, si el error de prueba es bueno. La siguiente lámina muestra por qué no.
-->

---
layout: caso
caso: Caso · Salud
cifra: asma
cifraNota: según el modelo, tener asma reducía el riesgo de morir de neumonía.
fuente: G. F. Cooper et al., Artificial Intelligence in Medicine 9 (1997); R. Caruana et al., «Intelligible models for healthcare», KDD (2015).
---

# El asma que «protegía»

A mediados de los noventa se entrenaron varios modelos para estimar el riesgo de muerte de pacientes con neumonía y decidir a quién internar. Uno era un sistema de **reglas**, y se podía leer: **tener asma ⇒ menor riesgo**.

<v-click>

Era cierto en los datos: a los pacientes con asma se les internaba de inmediato, a menudo en terapia intensiva, y ese cuidado los salvaba. Usado para decidir, el modelo los habría mandado a casa.

</v-click>

<v-click>

Las redes neuronales del proyecto eran más exactas y **no se usaron**: nadie podía leer si habían aprendido lo mismo. Veinte años después, Caruana et al. ajustaron un modelo aditivo, que también se lee, y la regla volvió a aparecer.

</v-click>

<!--
El modelo no está "mal": describe correctamente los datos. El problema es que los datos son el resultado de una política de tratamiento, y el modelo se iba a usar para cambiar esa política. Es un sesgo que ninguna métrica de prueba delata. Lo importante para hoy: la regla se encontró porque el modelo de reglas se podía leer completo. Caruana et al. usaron modelos aditivos generalizados con interacciones de pares (GA2M) y encontraron además que el dolor de pecho y las enfermedades del corazón también "bajaban" el riesgo, por la misma razón.
-->

---

# ¿Para qué entender qué aprendió un modelo?

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 56px">
<div>

<v-clicks>

- **Depurar:** encontrar el asma, las fugas de información (atributos que no se tendrán al predecir) o un atributo mal codificado.
- **Confianza:** un médico o un valuador no usa lo que no entiende.
- **Ciencia:** descubrir qué patrones hay en los datos.
- **Regulación:** en crédito, por ejemplo, hay que darle al solicitante rechazado las razones principales.

</v-clicks>

</div>
<div v-click>

Hay dos caminos, y no son lo mismo:

1. Usar un modelo que **se pueda leer** completo, como el sistema de reglas del asma.
2. Usar un modelo que no se puede leer, como las redes del proyecto, y **explicarlo desde afuera** después de entrenarlo.

El primero se llama **interpretabilidad**; el segundo, **explicabilidad**.

</div>
</div>

<!--
Preguntar: ¿qué camino tomaron en el hospital? El primero: se quedaron con lo que podían leer. Hoy vemos los dos, en ese orden: no tiene sentido hablar de explicar una caja negra sin saber antes qué es un modelo que no la necesita.
-->

---

# Dos palabras, dos cosas distintas

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 56px">
<div>

### Interpretabilidad

Es una propiedad **del modelo**: una persona puede leerlo completo y seguir cómo produce cada predicción.

<v-click>

No hace falta nada más: **el modelo es la explicación**, y es exacta por construcción. Lo que se lee es lo que el modelo hace, para todos los datos.

</v-click>

</div>
<div v-click>

### Explicabilidad

El modelo **no** se puede leer: 600 árboles, o millones de pesos. Después de entrenarlo se calcula **otro objeto** (un número por atributo, una curva, un reparto) que resume un aspecto de él.

<v-click>

Es una explicación ***post hoc***: un **resumen** del modelo, no el modelo. Muchos modelos distintos dan el mismo resumen, y dos explicaciones del mismo modelo pueden no coincidir.

</v-click>

</div>
</div>

<div v-click class="nota">

En muchos textos y bibliotecas las dos palabras se usan como sinónimos (Molnar, 2022, lo advierte). Aquí seguimos a Rudin (2019): un modelo interpretable no necesita que lo expliquen, y explicar una caja negra no la vuelve interpretable.

</div>

<!--
Ésta es la idea central de la clase. Insistir: interpretabilidad es una propiedad del modelo; explicabilidad es algo que se le agrega desde afuera a un modelo que no la tiene. Las siglas XAI (explainable AI) se refieren casi siempre al segundo camino. La confusión de términos es real en la literatura: Doshi-Velez y Kim (2017) definen interpretabilidad de manera muy amplia; Lipton (2018) separa la transparencia del modelo de las explicaciones post hoc, que es la distinción que usamos aquí.
-->

---

# El problema de hoy: el precio de las casas de Ames

<div class="cols cols-6-4 cols-centro" style="flex: 1">
<div>

- 1,456 ventas de casas de Ames, Iowa (2006–2010); 1,164 para entrenar y 292 de prueba.
- 12 atributos legibles: área habitable, calidad general, año de construcción, sótano, cochera, terreno, baños, barrio…
- Predecimos $\ln(\text{precio})$: el error se lee como error relativo, y los efectos, como **factores**.
- Dos modelos: una regresión **ridge**, y *gradient boosting* (LightGBM, 600 árboles de 8 hojas).

</div>
<div>

| modelo | RECM (CV) | RECM (prueba) |
|---|---|---|
| ridge | 0.125 ± 0.002 | 0.138 |
| LightGBM | 0.128 ± 0.004 | 0.141 |

<p class="pequeno tenue">Validación cruzada de 5 particiones en entrenamiento (± error estándar). Una RECM de 0.13 en logaritmo es un error típico de 13 % del precio.</p>

</div>
</div>

<!--
La partición entrenamiento/prueba es fija (80/20). El barrio entra al boosting como el precio mediano de su barrio en entrenamiento (codificación por la respuesta, solo con entrenamiento); a ridge, en one-hot. Las áreas, en metros cuadrados. Preguntar: ¿cuál de los dos se puede leer? Empatan en error.
-->

---
layout: seccion
numero: 1
---

# Modelos interpretables

Pocos modelos se pueden leer completos.

---

# ¿Cuándo se puede leer un modelo?

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 56px">
<div>

Una prueba práctica: te doy el modelo y una casa. ¿Puedes calcular tú la predicción y decir **por qué** salió así?

<v-clicks>

- **Simulable:** una persona calcula la predicción a mano, en un tiempo razonable.
- **Descomponible:** cada parte (un coeficiente, una división, una regla) significa algo por sí sola.

</v-clicks>

<p class="pequeno tenue" v-click>Z. C. Lipton, «The mythos of model interpretability», Communications of the ACM 61 (2018).</p>

</div>
<div>

<div v-click>

Lo que lo hace posible son **restricciones** al modelo (Rudin, 2019):

- **pocos** términos, reglas o atributos;
- atributos **con significado** (área, calidad; no pixeles ni componentes principales);
- efectos que se **suman** uno por uno;
- a veces, **monotonía**: más deudas nunca bajan el riesgo.

</div>

<div v-click class="nota">

No es una etiqueta de la familia: una regresión lineal con 500 atributos correlacionados ya no se lee, y un árbol de profundidad 20 tampoco.

</div>
</div>
</div>

<!--
La interpretabilidad depende también de quién lee: un valuador lee "calidad general" sin problema; nadie lee el componente principal 7. Por eso los atributos con significado son parte de la definición, no un detalle.
-->

---

# Los pocos modelos que se pueden leer

<div class="cols legibles" style="grid-template-columns: 1fr 1fr; gap: 20px 56px">
<div>

### Lineales dispersos

Regresión lineal o logística con **pocos** coeficientes distintos de cero (*sparse*; lasso, Unidad 3). Cada uno se lee con los demás atributos fijos.

</div>
<div v-click>

### Árboles chicos y reglas

Un árbol de pocos niveles, o una lista de reglas «si… entonces…». Cada predicción es un camino que se recorre a mano.

</div>
<div v-click>

### Puntajes

Enteros que se suman de memoria. CHADS₂, riesgo de embolia con fibrilación auricular (Gage et al., 2001): 1 punto por insuficiencia cardiaca, hipertensión, 75 años o más y diabetes; 2 por embolia previa.

</div>
<div v-click>

### Modelos aditivos (GAM)

$g\big(\E[y]\big) = \beta_0 + \sum_j f_j(x_j)$: una **curva** por atributo, que se dibuja y se lee (Hastie y Tibshirani, 1986). Es lo que usó Caruana.

</div>
</div>

<div v-click class="nota">

Fuera de la lista: bosques aleatorios, *boosting*, SVM con kernel, redes neuronales. Pueden ser más exactos, pero nadie los puede leer completos.

</div>

<style>
.legibles p { font-size: 22px; line-height: 1.4; margin-top: 4px; }
.legibles h3 { margin-bottom: 0; }
</style>

<!--
CHADS2: C (congestive heart failure), H (hypertension), A (age ≥ 75), D (diabetes), S2 (stroke o ataque isquémico transitorio previo, 2 puntos). Con 0 puntos el riesgo anual es bajo; con 2 o más se recomienda anticoagular. Rudin y Ustun (RiskSLIM) aprenden puntajes así de los datos, con optimización entera. Los GAM generalizan a los GLM de la Unidad 4: cambian cada término lineal w_j x_j por una función f_j(x_j). Los EBM de la biblioteca interpret son GAM ajustados con boosting.
-->

---

# El modelo ridge completo, en una lámina

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div class="tabla-chica">

| un cambio de… | multiplica el precio por |
|---|---|
| +1 punto de calidad general | 1.067 |
| +1 auto de cochera | 1.052 |
| +1 punto de condición | 1.050 |
| +1 chimenea | 1.047 |
| +1 nivel de cocina | 1.041 |
| +10 % de área habitable | 1.036 |
| +10 % de terreno | 1.012 |
| +10 % de sótano | 1.005 |
| +1 año de construcción | 1.003 |
| +1 baño | 1.003 |
| +1 año de remodelación | 1.001 |
| el barrio | de 0.91 a 1.11 |

</div>
<div>

Esto **no es una explicación: es el modelo**. Precio = precio de referencia × un factor por atributo; con la lista de barrios, se calcula a mano.

<v-clicks>

- Se lee **con los demás fijos**. Los baños casi no suman porque van con el área: los atributos correlacionados se reparten el efecto.
- Describe lo que hace el modelo, no lo que pasaría al **construir** una chimenea.
- Y empata con el *boosting*: 0.138 contra 0.141.

</v-clicks>

</div>
</div>

<style>
.tabla-chica table { font-size: 18px; }
.tabla-chica td { padding: 1px 14px 1px 0; }
.tabla-chica th { padding-bottom: 4px; }
</style>

<!--
El factor del barrio es relativo al barrio típico (la mediana de los 25 factores): el más barato es IDOTRR (junto a las vías del tren, 0.91) y el más caro Stone Brook (1.11). Ridge (alfa = 10) encoge los coeficientes; con lasso quedarían menos atributos y se leería aún más fácil. Las áreas entran en logaritmo: por eso su efecto es por 10 % más, no por metro cuadrado. Los dos cuidados de la derecha (los demás fijos, y no es causal) valen igual para las explicaciones post hoc que veremos después.
-->

---

# Un árbol que cabe en una lámina

<div class="cols" style="grid-template-columns: 7fr 3fr; gap: 28px">
<div>

<ArbolAmes />

</div>
<div>

Profundidad 3; precio en miles de dólares.

<v-click>

Se recorre a mano: calidad 8 y 200 m², 335 mil.

</v-click>

<v-click>

Pero se equivoca un **23 %** en prueba; ridge, un 14 %.

</v-click>

<p class="pequeno" v-click>Profundidad 2, 3 y 4: RECM 0.248, 0.230 y 0.204, con 4, 8 y 16 hojas. Aquí leer cuesta exactitud; con ridge, no.</p>

</div>
</div>

<!--
El barrio es el precio mediano del barrio en entrenamiento, en miles de dólares. La predicción de cada hoja es e elevado al promedio del logaritmo del precio de sus casas (un promedio geométrico). El árbol elige primero la calidad, luego el barrio o la calidad otra vez, y al final el área: se puede discutir con un valuador. Moraleja: la interpretabilidad no siempre cuesta exactitud, pero a veces sí; hay que medirlo.
-->

---
layout: cita
autor: C. Rudin, Nature Machine Intelligence 1 (2019)
nota: "En Ames, el modelo que se lee (ridge) empata con la caja negra. Cuando es así, no hay nada que explicar. Pero no siempre empatan (imágenes, texto, interacciones fuertes), y entonces queda una caja negra y hay que explicarla, sabiendo que la explicación es otra cosa."
---

*Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead.*

<!--
El título del artículo es la tesis. Rudin argumenta que en datos tabulares con atributos bien construidos los modelos interpretables suelen empatar con las cajas negras, y que las explicaciones post hoc pueden ser engañosas. Aquí lo comprobamos: empate. La moraleja práctica es probar siempre el modelo interpretable antes. Desde aquí, el resto de la clase es explicabilidad: el modelo LightGBM, que no se puede leer.
-->

---
layout: seccion
numero: 2
---

# Explicar una caja negra

Importancia por permutación y dependencia parcial.

---

# ¿Qué es una explicación *post hoc*?

<div class="cols" style="grid-template-columns: 11fr 9fr; gap: 48px">
<div>

El LightGBM tiene 600 árboles y 4,800 hojas: nadie lo lee. Lo único que podemos hacer es **preguntarle**: darle datos y ver qué predice.

<div v-click>

| pregunta | alcance | herramienta |
|---|---|---|
| ¿Qué atributos usa? | global | importancia por permutación |
| ¿Cómo cambia la predicción con un atributo? | global y por casa | dependencia parcial, ICE |
| ¿Por qué esta predicción? | local | valores de Shapley |

</div>
</div>
<div>

<v-clicks>

- **Global:** describe el modelo en todos los datos. **Local:** una sola predicción.
- **Agnósticas al modelo:** solo usan $\hat f$ como caja negra, así que sirven para cualquiera.
- Cada una **resume** una función de 12 atributos en un número o una curva, y algo se pierde. Muchos modelos distintos dan el mismo resumen.

</v-clicks>

</div>
</div>

<!--
Comparar con las dos láminas anteriores: allá leíamos el modelo; aquí le hacemos preguntas y resumimos sus respuestas. Una explicación responde una pregunta; ninguna es "el" modelo. Por eso conviene saber qué pregunta responde cada herramienta, y cuándo su respuesta puede engañar.
-->

---

# Importancia por permutación

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 40px">
<div>

**Barajar** la columna $j$ en prueba rompe su relación con $y$ sin cambiar su distribución:

$$
I_j = \frac1R \sum_{r=1}^{R} L\big(\vy, \hat f(\vX^{\pi_r}_{(j)})\big) - L\big(\vy, \hat f(\vX)\big)
$$

<div class="pequeno tenue">

$\vX$, $\vy$: datos de prueba; $\vX^{\pi_r}_{(j)}$: $\vX$ con la columna $j$ barajada (permutación $\pi_r$, $R$ barajadas); $L$: pérdida en prueba (aquí, la RECM).

</div>

<div class="pequeno">

<v-clicks>

- Sirve para **cualquier** modelo (Breiman, 2001; Fisher, Rudin y Dominici, 2019).
- Se mide **en prueba**: lo que el modelo usa para generalizar, no lo que memorizó.
- Barajar el área sube la RECM de 0.141 a 0.212. Barajar los baños no cambia nada: el modelo ya sabe el área.

</v-clicks>

</div>

</div>
<div>

<PermutacionGemela />

</div>
</div>

<!--
R = 10 permutaciones por atributo. La pérdida L es la RECM en logaritmo del precio. La importancia de los baños casi nula no quiere decir que los baños no se relacionen con el precio: quiere decir que, dados los demás atributos (sobre todo el área), no agregan información.
-->

---

# Dos atributos casi iguales se reparten la importancia

<PermutacionGemela :gemela="true" />

<div class="cols" style="gap: 40px; margin-top: 4px">
<div class="pequeno">

Agregamos el área **declarada por el vendedor** (error de 3 %, correlación 0.996). Mismo error, RECM 0.142; la importancia del área cae de 0.071 a 0.042.

</div>
<div class="pequeno" v-click>

Al barajar una, queda la otra: se mide lo que se pierde **dados los demás**, no la información que aporta. Remedio: barajar **grupos**.

</div>
</div>

<!--
Además, barajar el área crea casas que no existen: 300 metros cuadrados con un baño. El modelo nunca vio casas así y su respuesta ahí es arbitraria. Eso lo vemos con más claridad en la sección siguiente.
-->

---

# Dependencia parcial: el mismo valor para todas las casas

<div class="cols" style="grid-template-columns: 4fr 6fr; gap: 36px">
<div>

$$
\hat f_S(x_S) = \frac1M \sum_{i=1}^{M} \hat f\big(x_S, \vx_C^{(i)}\big)
$$

<div class="pequeno">

$x_S$: el valor que fijamos del atributo de interés; $\vx_C^{(i)}$: los demás atributos de la casa $i$, entre las $M$ casas. Friedman (2001). Estima $\E_{X_C}\big[\hat f(x_S, X_C)\big]$, con $X_C$ los demás atributos al azar.

<v-clicks>

- Cada sumando, como función de $x_S$, es una curva **ICE**: qué le pasaría a **esa** casa si solo cambiara su área (Goldstein et al., 2015).
- PDP = promedio de las ICE. Curvas paralelas: sin interacciones.
- De 64 a 286 m², el precio se multiplica por **1.63**; de 1896 a 2009, por 1.23.

</v-clicks>

</div>
</div>
<div>

<CurvasICE />

</div>
</div>

<!--
Usar los botones para cambiar al año de construcción y para ocultar las curvas ICE. Las escaleras son la huella de los árboles: solo aprenden funciones escalonadas. Arriba de 260 metros cuadrados se aplana porque no hay casas: ningún árbol tiene datos para seguir subiendo. Las ICE son casi paralelas en escala logarítmica: el efecto del área es un factor común, que es justo lo que supone el modelo lineal en logaritmo.
-->

---

# El precio de promediar: casas que no existen

<div class="cols cols-6-4" style="gap: 36px">
<div>

<CasasSinteticas />

</div>
<div>

Para calcular $\hat f_S(250\text{ m}^2)$, la PDP le pone 250 m² a **todas** las casas, también a las chicas y sencillas.

<v-clicks>

- Casas reales de 250 m² o más: 31; con calidad 5 o menos: **una**.
- Puntos que la PDP promedia en 250 m² con calidad 5 o menos: **36 %**.

</v-clicks>

<div v-click class="nota">

Con atributos correlacionados, la PDP mezcla extrapolaciones con predicciones razonables. Los efectos locales acumulados (ALE; Apley y Zhu, 2020) promedian solo sobre casas parecidas.

</div>
</div>
</div>

<!--
Cada punto rojo es una casa real a la que se le cambió el área por 250 o 300 metros cuadrados. El modelo nunca vio esa región; lo que predice ahí lo dictan los árboles, que simplemente extienden el último escalón. La importancia por permutación y SHAP intervencional tienen el mismo problema.
-->

---
layout: seccion
numero: 3
---

# Explicar una predicción

Valores de Shapley: repartir una predicción entre los atributos.

---

# Un juego cooperativo

<div class="cols" style="grid-template-columns: 11fr 9fr; gap: 44px">
<div>

¿Por qué **esta** casa vale lo que el modelo dice? Los atributos son **jugadores**; una **coalición** $S$ es lo que sabemos de la casa. Lo que «gana» una coalición:

$$
v(S) = \E\big[\hat f(\vx_S, X_C)\big] \approx \frac{1}{100} \sum_{i=1}^{100} \hat f\big(\vx_S, \vx_C^{(i)}\big)
$$

con $\vx_S$ los valores de la casa en los atributos de $S$, y los demás atributos ($C$) tomados de 100 casas de **fondo**.

<v-click>

Modelo de juguete: tres atributos, precio en miles de dólares. La casa: 180 m², calidad 8, construida en 2009. Hay que repartir $322.3 - 179.8 = 142.5$.

</v-click>

</div>
<div class="tabla-chica" v-click>

| coalición $S$ | $v(S)$ |
|---|---|
| ∅ | 179.8 |
| área | 200.0 |
| calidad | 234.2 |
| año | 226.5 |
| área, calidad | 264.8 |
| área, año | 254.2 |
| calidad, año | 281.0 |
| las tres | **322.3** = $\hat f(\vx)$ |

</div>
</div>

<style>
.tabla-chica table { font-size: 20px; }
.tabla-chica td { padding: 6px 14px 6px 0; }
.tabla-chica th { padding-bottom: 8px; }
</style>

<!--
v(vacío) es la predicción promedio del modelo en el fondo; v de todos es la predicción para la casa. Es la misma idea de la dependencia parcial, pero fijando varios atributos a la vez.
-->

---

# Seis órdenes de llegada, un promedio

<OrdenesShapley />

<div class="pequeno" style="margin-top: 8px">

Cada atributo recibe lo que su llegada **agrega**. El área aporta 20.2 si llega primero y 41.3 si llega al último: en dólares, el metro cuadrado vale más en una casa de calidad 8. El valor de Shapley promedia los $3! = 6$ órdenes: área 30.2, calidad 60.7, año 51.6.

</div>

<!--
Leer un renglón: la casa promedio vale 179.8; si primero sabemos el área, sube a 200.0 (contribución 20.2); luego la calidad, a 264.8 (64.8); luego el año, a 322.3 (57.5). Todos los renglones terminan en el mismo punto: cambia el reparto, no el total. La biblioteca shap da exactamente los mismos tres números.
-->

---

# El valor de Shapley (1953)

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 32px">
<div>

<div class="pequeno">

Cuatro propiedades de un reparto justo $\phi_1, \dots, \phi_n$ entre los $n$ atributos, con $v(S)$ lo que gana la coalición $S$:

</div>

<v-clicks>

1. **Eficiencia:** $\sum_j \phi_j = v(\text{todos}) - v(\varnothing)$.
2. **Simetría:** si $j$ y $j'$ aportan igual a toda coalición, $\phi_j = \phi_{j'}$.
3. **Jugador nulo:** si $j$ nunca aporta, $\phi_j = 0$.
4. **Aditividad:** el reparto del juego suma $v + v'$ es la suma de los repartos.

</v-clicks>

</div>
<div v-click>

<Caja tipo="teorema" nombre="Shapley, 1953">

Hay un **único** reparto que cumple las cuatro:

$$
\phi_j = \sum_{S \subseteq \{1, \dots, n\} \setminus \{j\}} \frac{|S|!\,(n - |S| - 1)!}{n!}\,\big[v(S \cup \{j\}) - v(S)\big]
$$

</Caja>

<div class="pequeno">

El peso es la fracción de los $n!$ órdenes en los que, justo antes de $j$, llegaron exactamente los de $S$: la fórmula es el promedio sobre órdenes de la lámina anterior.

</div>
</div>
</div>

<!--
Shapley la propuso para repartir ganancias entre jugadores de un juego cooperativo; le dieron el Nobel de Economía en 2012 (junto con A. Roth), aunque por su trabajo en asignaciones estables. Idea de la unicidad: los juegos "de unanimidad" (ganan 1 si S contiene a un conjunto T) forman una base de todos los juegos; simetría, jugador nulo y eficiencia fijan el reparto en cada uno, y la aditividad lo extiende.
-->

---

# SHAP: Shapley para explicar predicciones

<div class="cols" style="grid-template-columns: 1fr 1fr; gap: 48px">
<div>

Lundberg y Lee (2017): con el juego $v_{\vx}(S) = \E\big[\hat f(\vx_S, X_C)\big]$ (**intervencional**: los atributos $C$ fuera de $S$ se toman al azar del fondo),

$$
\hat f(\vx) = \phi_0 + \sum_{j=1}^{n} \phi_j(\vx), \qquad \phi_0 = \E\big[\hat f(X)\big],
$$

con $\phi_j(\vx)$ la parte de la predicción que le toca al atributo $j$ y $\phi_0$ la predicción promedio.

<v-click>

<Caja tipo="ejemplo" nombre="modelo lineal">

Si $\hat f(\vx) = \vw\T\vx + b$, con pesos $w_j$ y sesgo $b$, la contribución de $j$ es la misma en **cualquier** coalición, así que $\phi_j = w_j\big(x_j - \E[X_j]\big)$.

</Caja>

</v-click>
</div>
<div>

<v-click>

**El costo.** Con 12 atributos hay $2^{12} = 4{,}096$ coaliciones; con 100 casas de fondo, 409,600 predicciones por casa explicada: unos 3 segundos.

</v-click>

<v-click>

**TreeSHAP** (Lundberg et al., 2020) aprovecha que cada camino de un árbol usa pocos atributos: valores **exactos** en tiempo polinomial, en unos milisegundos.

</v-click>

<v-click>

<div class="nota">

Verificado en la libreta: la enumeración y `shap` difieren en a lo más $2.5 \times 10^{-7}$.

</div>

</v-click>
</div>
</div>

<!--
Para un modelo lineal, SHAP solo repite lo que ya se leía en los coeficientes: a un modelo interpretable no le hace falta una explicación. Intervencional: fijamos los atributos de S y tomamos los demás de su distribución marginal, como si interviniéramos la casa. La alternativa "observacional" condiciona en X_S = x_S, que es más difícil de estimar. Sin fondo, TreeExplainer usa la versión tree_path_dependent, que aproxima la condicional con las cuentas de los árboles. Para modelos que no son árboles, KernelSHAP muestrea coaliciones (mucho más lento).
-->

---

# Por qué esta casa vale 267 mil dólares

<CascadaSHAP />

<div class="pequeno tenue" style="margin-top: 4px">

245 m², construida en 1880 y remodelada en 2003, en un barrio barato. Los $\phi_j$ se suman en logaritmo ($\phi_j$: valor SHAP del atributo $j$); en dólares, cada atributo **multiplica** el precio por $e^{\phi_j}$.

</div>

<!--
Leer de arriba abajo: la referencia es e^{phi_0}, el precio "promedio" (geométrico) del modelo. El área la encarece 34 %, la antigüedad la abarata 11 %. Preguntar: ¿le daríamos esta explicación a un comprador? ¿Qué podría discutir? Por ejemplo, que la remodelación de 2003 apenas cuenta (×1.02, dentro de "otros"). Los factores no dependen del orden de las barras; los dólares que "suma" cada uno sí dependerían.
-->

---

# Todas las casas a la vez: el enjambre

<div class="cols" style="grid-template-columns: 7fr 3fr; gap: 28px">
<div>

<EnjambreSHAP />

</div>
<div class="pequeno">

Un punto por casa de prueba y atributo. Los atributos se ordenan por $\frac1M \sum_{i=1}^{M} \lvert\phi_j(\vx^{(i)})\rvert$, el tamaño medio de su valor SHAP en las $M$ casas.

<v-clicks>

- **Dirección:** en área y calidad, lo rojo (valores altos) sube el precio.
- **Forma:** las casas muy grandes reciben hasta $e^{0.32} \approx 1.38$.
- **Dispersión:** un mismo valor con efectos distintos es la huella de las **interacciones**.

</v-clicks>

</div>
</div>

<!--
La importancia SHAP media y la de permutación ordenan parecido pero no igual: una mide cuánto se mueve la predicción, la otra cuánto empeora el error sin el atributo. La remodelación, por ejemplo, mueve bastante la predicción pero casi no empeora el error al barajarla: la información se recupera del año de construcción.
-->

---

# Un atributo, casa por casa

<div class="cols" style="grid-template-columns: 6fr 4fr; gap: 36px">
<div>

<DependenciaSHAP />

</div>
<div>

$\phi_{\text{área}}$ contra el área: como la dependencia parcial, pero con **casas reales** y con la dispersión a la vista.

<v-click>

Arriba de 180 m², las casas de mejor calidad quedan **por encima** de la curva: en una casa buena, cada metro cuadrado vale un poco más. Es una **interacción** que la PDP promedia y esconde.

</v-click>

</div>
</div>

<!--
Por debajo de 150 metros cuadrados los colores se mezclan: ahí los dos efectos son casi independientes. La PDP está desplazada verticalmente para que su promedio en las casas de prueba coincida con el de los valores SHAP (la PDP está en otra escala: no tiene el término phi_0 restado).
-->

---

# Lo que una explicación no dice

<div class="cols" style="grid-template-columns: 1fr 1fr 1fr; gap: 36px">
<div>

### Modelo ≠ mundo

SHAP describe $\hat f$, no el mecanismo que produce los precios. Que la chimenea sume no quiere decir que **construir** una suba el precio: va junto con otras cosas que el modelo no ve. El asma no protege.

</div>
<div v-click>

### Muchos modelos, muchas explicaciones

Con el área del vendedor, el modelo es igual de bueno y el promedio de $\lvert\phi_j\rvert$ del área baja de 0.085 a 0.062; la gemela se lleva 0.022. Sumadas, 0.085. Breiman lo llamó el **efecto Rashomon**.

</div>
<div v-click>

### Se pueden manipular

Slack et al. (2020) construyeron clasificadores que discriminan por raza en los datos reales y se portan bien en los puntos sintéticos que usan LIME y SHAP: las explicaciones esconden la raza.

</div>
</div>

<div v-click class="nota">

Una explicación *post hoc* no es una auditoría, y no vuelve interpretable al modelo. Si lo que está en juego es alto, mejor un modelo que se pueda leer directamente.

</div>

<!--
El primer punto vale también para los modelos interpretables: los coeficientes de ridge tampoco son causales. Los otros dos son propios de la explicabilidad: un modelo que se lee no tiene "otra explicación" que la suya, y no se puede disfrazar ante quien lo lee. Para afirmaciones causales ("si agrego una chimenea, el precio sube tanto") se necesita un experimento o un modelo causal explícito. Slack, Hilgard, Jia, Singh y Lakkaraju, AIES 2020, "Fooling LIME and SHAP". La razón de fondo es la misma de las casas imposibles: los métodos evalúan el modelo fuera de los datos.
-->

---

# Para llevarse

<div class="cols cols-6-4" style="flex: 1">
<div style="font-size: 24px; line-height: 1.4">

1. Exacto no quiere decir seguro: hay que **mirar qué aprendió** el modelo.
2. **Interpretable:** el modelo mismo se lee (lineal disperso, árbol chico, puntaje, aditivo). Son pocos, y la lectura es exacta.
3. **Explicable:** de una caja negra se calcula después un **resumen**. Es una aproximación, no el modelo.
4. Primero, probar un modelo interpretable; si empata, usarlo.
5. Permutación: **qué** usa. PDP e ICE: **cómo**. SHAP: **por qué esta** predicción. Describen el modelo, no el mundo.

</div>
<div>

### Para practicar

<div class="pequeno">

**Libreta:** *Interpretar un modelo de precios de casas* (Unidad 5, ejemplo 4).

**Laboratorio 5:** árboles y *boosting* desde cero.

**Lectura:** C. Rudin, *Nature Machine Intelligence* 1 (2019); Z. C. Lipton, *Communications of the ACM* 61 (2018); C. Molnar, *Interpretable Machine Learning*, 2.ª ed. (2022), caps. 3 y 5 (modelos interpretables), 8.1, 8.5 y 9.5–9.6 (explicaciones).

</div>
</div>
</div>
