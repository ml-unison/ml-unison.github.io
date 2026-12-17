# Bitácora de trabajo con Claude Code

Registro cronológico de las sesiones: qué se hizo, qué se acordó y qué quedó pendiente. Complementa
a `.claude/NOTAS.md`, que es el **estado actual y los acuerdos vigentes** (si algo de aquí cambia un
acuerdo, se actualiza también allá). Repositorio público: aquí no van soluciones ni enunciados de
exámenes; de lo privado solo se anota *que* existe y dónde (`../soluciones`).

**Regla:** al final de cada sesión (o antes de cambiar de computadora) se agrega una entrada arriba de
las anteriores, con fecha, computadora, qué se hizo, acuerdos nuevos y pendientes, y se hace commit.

---

## 2026-12-17 · Mac Mini (M4, 16 GB, `~/Documents/Cursos/ML/`)

**Revisión de la Unidad 1 (presentaciones), a pedido del profesor.**
- **Fórmulas sin convertir:** u01-01 lámina 20 tenía `$…$` dentro de un `<p>` de HTML (Markdown no procesa lo que va
  dentro de un bloque HTML; `revisar_katex.mjs` solo lee la fuente y no lo ve). Se cambió por `<div>` con líneas en
  blanco. `revisar_desborde.py` ahora también busca TeX crudo en las láminas ya construidas.
- **u01-01:** la sección «Cómo no engañarnos» se simplificó, sin modelos que aún no se ven. Las barras del bote ya no
  nombran la regresión logística ni la validación cruzada. La lámina de código con `StandardScaler` y
  `LogisticRegression` se cambió por la idea de rellenar la edad del Titanic (263 de 1,309 sin edad) con un promedio
  calculado solo con el entrenamiento.
- **u01-02 (pandas):** `Series` = valores de un solo tipo + índice; `DataFrame` = conjunto de `Series` con un índice
  común (antes decía «conjunto de columnas»). Láminas nuevas sobre la alineación por etiquetas (NaN al asignar con
  otro índice) y `.loc` contra `.iloc`. Sección nueva **Fechas**: la fecha que era texto, `format` / `dayfirst`,
  `errors="coerce"`, fechas seriales de Excel, `.dt`, restas de fechas, `between`, `date_range`, `resample` y la zona
  horaria de Hermosillo. `pivot` y `melt` en una lámina cada uno, con `PivotMelt.vue` (colores por papel:
  identificador, nombres de columna, valores). Se borró `LargoAncho.vue`. Todo verificado con pandas 3.1.
- **u01-03:** se llama «Ingeniería de características y pipelines» (decisión del profesor: es el nombre usual en
  español; «atributos» se sigue usando para las columnas). También en u06-03 y en el sitio. La sección de pipelines
  pasó de una lámina de código a ocho: `Pipeline` paso a paso, con un modelo al final (tabla fit/predict),
  `Pipeline` o `make_pipeline` (nombres, `paso__parámetro`), `ColumnTransformer` (con salida real de Ames y
  `remainder="drop"`), ramas anidadas, el diagrama, «Todo junto, línea por línea» y equivalentes en tidymodels,
  Spark MLlib y Keras.
- Pendiente: revisión del profesor en la vista previa y merge a `main`.

## 2026-12-16 · Mac Mini (M4, 16 GB, `~/Documents/Cursos/ML/`)

**u05-04 rehecha: interpretabilidad contra explicabilidad.** El profesor señaló que la presentación confundía los dos
conceptos (casi todo era explicabilidad post hoc, presentada como «interpretabilidad»). Nueva estructura (28 láminas):
asma y para qué → «Dos palabras, dos cosas distintas» (interpretabilidad = propiedad del modelo, que se lee completo;
explicabilidad = resumen post hoc de una caja negra; aviso de que en la literatura se usan como sinónimos; se sigue a
Rudin 2019 y Lipton 2018) → **Sección 1, modelos interpretables**: criterios (simulable, descomponible; pocos términos,
atributos con significado, aditividad, monotonía), los pocos que lo son (lineales dispersos, árboles chicos y reglas,
puntajes como CHADS₂, GAM), el modelo ridge completo en una tabla de factores, y un árbol de profundidad 3 de Ames
(`ArbolAmes.vue`; RECM de prueba 0.248 / 0.230 / 0.204 con profundidad 2 / 3 / 4, contra 0.138 de ridge) → cita de
Rudin → **Sección 2, explicar una caja negra** («¿Qué es una explicación post hoc?», permutación, PDP/ICE) → **Sección 3,
explicar una predicción** (Shapley y SHAP, sin cambios de fondo) → límites y cierre.
- `u05_04.py` agrega `arbol_chico` y `barrio_lineal`; regenerado en la Mac Mini: lo demás quedó idéntico salvo el
  tiempo de la enumeración SHAP (2.9 s; lámina «unos 3 segundos»).
- Libreta e04: introducción con la distinción, ridge «es el modelo», y la sección de explicaciones reescrita. Quiz u05
  p17 (SHAP no vuelve interpretable a un bosque) y p18 (no toda regresión lineal es interpretable), también en la libreta.
- Sitio: título «Interpretabilidad y explicabilidad», descripción y objetivo nuevo de la U5.
- Verificado: desbordes, capturas, pytest (138), libreta completa con nbmake, exportación de quizzes y construcción.
- Vista previa publicada (`af8ade4`). Terminología: *sparse* se traduce **disperso** (decisión del profesor: es el
  término común en español); se cambiaron «esparso» (u05-04, quiz p17, sitio) y «ralo» (u05-03, libreta u04-e04).
- El profesor aprobó; merge a `main` (avance rápido, `ba046ad`) el 2026-12-17.

## 2026-11-25 · Mac Mini (M4, 16 GB, `~/Documents/Cursos/ML/`)

Primera sesión en la Mac Mini. Objetivo: rehacer en una sola máquina las cifras de la U6 (secuencias).

- Entorno: `rediseno-2027` al día (`59a2a56`), `../soluciones` al día (`10bab66`); `uv sync --group dev`,
  `npm install` (se descartó `engines` de `package-lock.json`); pytest 138 pasan, construcción sin errores.
- `u06_05` (1 min 42 s; en la Linux, 18 min) y `u06_06` (2 min; antes 13): **reproducibles**, dos corridas dan
  JSON idénticos. En `u06-05.json` todo coincidió con lo guardado salvo `lstm_dentro` (lo había hecho la Linux):
  cambian las unidades interpretables (ahora celda 122 línea, celda 30 palabra, olvido 32 inicio de palabra,
  celda 118 inciso) y 107 de 256 unidades con f̄ > 0.9 (antes 113).
- Traductor e08 con **4 épocas** (decisión del profesor; antes 2): BLEU 34.5 / 48.5 / 48.5 → 43.8 / 55.7 / 55.1;
  sin atención, por longitud, 60.5 → 21.6 (1–4 → 13–15 palabras). La libreta tarda ~4 min aquí.
- Libretas e07 y e08 ejecutadas completas y sus textos actualizados (alineaciones, paso de «white», haz,
  ejemplos). Se corrigieron cifras que ya estaban mal: gradiente de la RNN simple (6.7e-6 / 3.3e-11 / 3e-22,
  no 6.5e-6 / 2.9e-11 / 1.5e-22), LSTM sin entrenar (4e-7 y 3e-13, no 1e-6 y 1e-12), y un `\approx` roto
  (carácter BEL) en e08.
- Láminas: u06-05 (107 de 256, gradientes, r = 0.20), u06-06 (BLEU, tablas, notas), quiz p30.
  `LSTMUnidades.vue` ahora busca las unidades por propiedad; `BLEULongitud.vue` con eje hasta 70 y etiquetas
  que se separan solas. Tabla de cabezas, sorpresa por letra y transformer del Quijote: sin cambios.
- Verificado: KaTeX, desbordes (por presentación; en lote da falsos positivos en esta Mac), capturas de las
  láminas cambiadas, pytest, exportación de quizzes y construcción.
- Pendiente: revisión del profesor de u06-05/06/07, commit y push a la vista previa, merge a `main`; luego u06-04.

**2026-11-27 (continuación).** Commit `44c23ee` a `rediseno-2027`; vista previa y Verificar en verde (las libretas
corren completas en CI en 9 min). El profesor aprobó y se hizo merge a `main` (avance rápido, sin conflictos);
Publicar sitio y Verificar en verde. Siguiente: `u06-04`.

**u06-04 (misma sesión).** El profesor eligió un explorador por capa para la lámina 4 y pidió hacer todo y
revisar en la vista previa.
- `u06_04.py` agrega la clave `explorador` (16 canales por capa: los 4 de la libreta y 12 al azar con la
  semilla; recortes e imagen sintética en WebP; el JSON pasa de 0.75 a 2.3 MB). Regenerado completo en la
  Mac Mini: EuroSAT casi igual (ajuste fino 77.0 / 87.5 / 90.9, desde cero 55.0 / 61.8 / 66.4) y tiempos de
  detección mucho menores (YOLO26n 22 ms, Faster R-CNN ResNet-50 35 veces más). Textos de e04, e05 y láminas
  ajustados; e05 ya no da tiempos absolutos de «esta computadora».
- Láminas nuevas: explorador (`ExploradorCapas.vue`), «¿Qué es, exactamente, transferir?», R-CNN / Fast /
  Faster R-CNN con `DiagramaRCNN.vue` (redibujados de los artículos, sobre la foto de Matamoros) y
  «De YOLO a YOLO26» con `LineaYOLO.vue` (fechas verificadas; YOLO26 se lanzó el 14 de enero de 2026).
- `revisar_desborde.py`: servidor con hilos (era la causa de los falsos positivos en lote) y SVG anidados.
- Commit `04ae31a`; vista previa y Verificar en verde. El profesor aprobó y se hizo merge a `main`
  (avance rápido); Publicar sitio y Verificar en verde.
- Verificado: KaTeX, pytest, desbordes de toda la U6 en lote, capturas y clics del explorador.

**2026-11-28 · u06-07 rehecha.** El profesor pidió rediseñar por completo la presentación de LLM (la anterior
no tenía hilo conductor). Nueva estructura de 25 láminas con «la receta» en cuatro pasos y la pregunta del
«ferrocarril» como hilo; tokenizador BPE entrenado con el Quijote (con 5,000 uniones: ·fer|ro|car|ril; 21,733
palabras distintas, 4 % de palabras nuevas en validación). Quiz u06-p32 ahora es de BPE. Verificado: KaTeX,
pytest, desbordes y capturas. Commit `3b05ec1`; vista previa en verde, el profesor aprobó y se hizo merge a `main`
(avance rápido); Publicar sitio y Verificar en verde.

## 2026-11-19 · Linux (`~/Documentos/Cursos/RdP-LCC/`)

La sesión del 2026-11-09 anticipaba una computadora nueva, pero se siguió en esta Linux.

Pedido del profesor: rehacer U6 secuencias (RNN, BPTT y LSTM bien explicadas; seq2seq, atención y
*Attention is all you need*; una presentación nueva de LLM) y mejorar `u06-04` (activaciones interactivas,
definición de transferencia, diagramas de R-CNN y YOLO). Decisiones aprobadas: tres presentaciones,
traductor propio, diagramas redibujados en SVG con crédito, **secuencias primero**.

- `u06-05-recurrentes-lstm` (32 láminas; renombrada desde `u06-05-secuencias-atencion`: el enlace cambia).
  Diagramas nuevos: RNN plegada/desenrollada y BPTT animados, celda LSTM (adaptada de Olah) resaltada por
  partes; RNN diminuta «casa» con números y BPTT verificada con autograd; RNN simple entrenada (4.17 contra
  3.96 de la LSTM); histograma de la compuerta de olvido (113 de 256 unidades con f̄ > 0.9); unidades
  interpretables de la celda (posición en la línea y en la palabra; el diálogo no aparece en una sola).
- `u06-06-atencion-transformers` (39 láminas). Libreta nueva `u06-e08-traductor-atencion` (Tatoeba, CC BY;
  `datos/tatoeba_es_en.tsv.gz`; `rdp.datos` lee `.gz`) y módulo `u06_06.py`: BLEU 34.5 sin atención,
  48.7 aditiva, 48.5 producto punto; por longitud, sin atención 48.1 → 16.5 (1–4 → 13–15 palabras).
  La libreta tarda ~13 min en esta CPU (pedía ≤ 10). Atención estilo Luong (consulta con 𝐬ₜ).
- `u06-07-modelos-lenguaje-grandes` (31 láminas), con una ficha de datos verificada en fuentes primarias
  (no versionada). Lo de 2026 se presenta como «según los propios laboratorios».
- Libreta e07: RNN simple, BPTT a mano, «la LSTM por dentro». Quiz u06: p27–p34.
- **Ojo, reproducibilidad:** esta Linux no reproduce exactas las cifras de `u06-05.json` hechas en la Mac
  (transformer 3.88 contra 3.90, tabla de cabezas distinta). Se dejaron las claves viejas de la Mac y se
  agregaron las nuevas de la Linux. Regenerar todo en una sola máquina antes de publicar.
- Verificado: pytest (138), KaTeX, desbordes de u06-05/06/07, construcción y capturas.
- Pendiente: revisión del profesor; luego `u06-04`.
- **Cierre: la siguiente sesión será en la Mac Mini.** Esta Linux tiene 11 años y es muy lenta
  (la libreta e08 tardó 13 min; el módulo u06_05, 18 min). El profesor pidió **repetir todos los
  experimentos en la Mac Mini** para que todas las cifras salgan de una sola máquina. Instrucciones
  paso a paso en `NOTAS.md`, sección 3, punto 1. Se hizo commit y push de `rediseno-2027` (solo vista previa).
- Vista previa publicada (commit `76e37a3`): u06-05, u06-06 y u06-07 y la libreta e08 responden en
  https://ml-unison.github.io/preview/. El flujo «Verificar» pasó en GitHub (9m23s, todas las libretas
  en modo rápido, e08 incluida). Aviso inocuo: Node 20 obsoleto en las acciones de GitHub.
- Las cifras de la vista previa todavía mezclan Mac y Linux; **no pasar a `main`** hasta repetir los
  experimentos en la Mac Mini (NOTAS §3.1).

## 2026-11-09 · Linux (`~/Documentos/Cursos/RdP-LCC/`)

- Merge de `rediseno-2027` a `main` (avance directo, `4d94719`) a pedido del profesor: U6 temas 3 y 4
  (convolucionales; transferencia y detección con YOLO) y libretas e04–e07 publicadas. CI de la vista
  previa en verde antes del merge; «Publicar sitio» en `main` terminó con éxito.
- Pendiente: correr `u06-e06-yolo-trigo` en Colab con GPU para las cifras de la lámina del trigo.
- Fin de sesión: la siguiente será en una computadora nueva (ni la Mac ni esta Linux). Al llegar,
  seguir la sección 1 de `NOTAS.md` (clonar ambos repos lado a lado, `uv sync --group dev`,
  `npm install`, comprobación rápida) y anotar aquí la computadora y su ruta.

## 2026-11-06 · Linux (`~/Documentos/Cursos/RdP-LCC/`)

U6 tema 3 dividido en dos presentaciones, a pedido del profesor (plan aprobado). Todo en la rama
`rediseno-2027`, sin commit ni push todavía.

- **`u06-03-convolucionales`** (31 láminas): por qué importan las imágenes (2 billones de fotos al año,
  FDA, Sentinel-2, trigo), lo local importa también en audio, series y ADN; la red convolucional como
  preprocesamiento + clasificador (logística sobre atributos convolucionales congelados: 89.3 %, igual
  que la red completa; sobre pixeles, 83.6 %); VGG, ResNet (degradación, bloque, cuello de botella),
  Inception, Xception, EfficientNet y exactitud contra parámetros.
- **`u06-04-transferencia-deteccion`** (26 láminas, nueva): parches y máxima activación por capa de una
  VGG-16 (calculados por nosotros), dónde hay modelos preentrenados, tres formas de transferir con
  EuroSAT (k = 10/50/200: logística 77/86/89 %, última capa 78/87/89 %, ajuste fino 77/88/91 %, desde
  cero 55/63/66 %), Gender Shades, IoU, NMS, R-CNN → Faster R-CNN → YOLO, demo de YOLO26n con fotos CC
  de Hermosillo (Wikimedia Commons) y ajuste fino con Global Wheat.
- Secuencias renombrada a `u06-05` (libreta `u06-e07`). Libretas nuevas: e04 transferencia, e05
  detección, e06 ajuste fino de YOLO (Colab con GPU; en CI corre un modo rápido sintético).
- 16 componentes nuevos, 7 preguntas nuevas en el quiz u06 (p20–p26), `ultralytics` agregado al proyecto,
  `rdp.datos.archivo()` para archivos de `datos/` (fotos).
- Verificado: pytest, libretas de la U6 en modo CI, KaTeX, desbordes, construcción y capturas.
- Créditos de Colab: no hace falta comprarlos; la T4 gratuita alcanza para la libreta de YOLO (~1 h).
- Pendiente: revisión del profesor, commit, push a la vista previa y merge; correr e06 en Colab.

## 2026-11-05 · Linux (`~/Documentos/Cursos/RdP-LCC/`)

Primera sesión en esta computadora.

- Se leyeron `NOTAS.md` y `NOTACION.md` y se revisó todo el proyecto (sitio, 27 presentaciones,
  libretas, laboratorios, quizzes, herramientas, CI y el repo `soluciones`).
- Estado encontrado: `main` y `rediseno-2027` en el mismo commit (`9d10d70`); `soluciones` limpio
  (último commit `cc35b65`, Lab 6 con `torch.autograd`).
- Entorno de esta computadora: Node 26 (npm 11), `gh` autenticado y Chrome. Se instaló `uv` 0.13.7
  (instalador oficial, en `~/.local/bin`) y se corrieron `uv sync --group dev` y `npm install`:
  `uv run pytest -q` → 126 pasan, 8 omitidas; `node herramientas/construir.mjs` construye sin errores.
  `latexmk` instalado después por el profesor.
- Ojo: con npm 11, `npm install` agrega `engines` a `package-lock.json`. Es inocuo; se descarta con
  `git checkout package-lock.json` para no mezclarlo en los commits.
- Git no tenía identidad configurada; el profesor la configuró (`juliowaissman`,
  `julio.waissman@unison.mx`), igual que en sus commits anteriores.
- Limpieza de `soluciones` (aprobada): los auxiliares de LaTeX de `examen-A/B/C` estaban versionados;
  se agregaron los patrones de LaTeX al `.gitignore` y se sacaron del índice (siguen en disco).
  Commit `10bab66`, con push.
- Push de `main` con la bitácora (`ae10fca`); solo notas, no cambia nada para los alumnos.
- Acuerdo nuevo: llevar esta bitácora y actualizarla en cada sesión.

## Historia anterior (reconstruida de `git log` y de NOTAS)

- **2026-11-04** · U6 tema 1 rehecho: diferenciación automática y grafos de cómputo en lugar de
  retropropagación a mano; la red como ingeniería de atributos + GLM en la última capa; Xavier/He con
  números. Lab 6 Parte A con `torch.autograd`; tres preguntas nuevas en el quiz u06. Se escribieron
  las NOTAS para trabajar desde otra computadora. Intermedio 2026-2: exámenes A–D redactados (privado).
- **2026-10-29** · Sitio rediseñado publicado como oficial (merge a `main`). Notación común en todas las
  presentaciones (`NOTACION.md`); índice de capa `l` (ℓ solo para la pérdida). Boosting (U5 tema 3)
  revisado: pseudo-residuos paso a paso, bicicletas con RECM, XGBoost, LightGBM y CatBoost.
- **2026-10-27** · U2–U8 producidas, con sus datos. Evaluación 35/15/20/30 con DataCamp; proyecto en
  Kaggle (entrega 30/11/2026, defensa oral; M5 descartada). Se quitó la página de temario. Recursos en
  línea. CI con un hilo de OpenMP por libreta.
- **2026-10-26** · Rediseño: Quarto reemplazado por Astro + Slidev. U1 completa (presentación rehecha
  tras el rechazo de la primera versión), libretas con encabezado común, Lab 1 autocalificado. Presas
  desde el portal de datos abiertos de Sonora.
- **Antes de 2026-10** · Sitio Jekyll de semestres anteriores (etiqueta `legado-2026`).
