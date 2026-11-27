# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# <small>Reconocimiento de Patrones · Licenciatura en Ciencias de la Computación · Universidad de Sonora<br>
# Julio Waissman · <a href="https://ml-unison.github.io">ml-unison.github.io</a> · Licencia CC BY-SA 4.0</small>
#
# ---
#
# # Un traductor de español a inglés con atención
#
# **Unidad 6 · Ejemplo 8**
#
# Traducir «la casa roja» al inglés no es cambiar palabra por palabra: sale «the red house», con el adjetivo **antes** del sustantivo. «Tengo hambre» son dos palabras y «I am hungry» son tres. Una oración de diez palabras puede convertirse en una de ocho o de doce. Un traductor tiene que leer una **secuencia** de una longitud y escribir **otra secuencia** de otra longitud, con otro orden. En esta libreta vamos a:
#
# 1. preparar un corpus de pares español–inglés (Tatoeba) y partirlo **sin fuga** de información;
# 2. construir el modelo **codificador–decodificador** (*seq2seq*) clásico, que resume la oración de entrada en **un solo vector**, y ver que su calidad se cae con oraciones largas;
# 3. agregar **atención aditiva** (Bahdanau, Cho y Bengio, 2015): en cada paso, el decodificador decide a qué palabras de la entrada mirar;
# 4. cambiarla por la **atención de producto punto escalado** con consultas, claves y valores, la pieza con la que se construyen los *transformers*;
# 5. medir los tres modelos con **BLEU**, por longitud de la oración, y mirar las **matrices de alineación** que aprendió la atención.

# %% [markdown]
# ## 0. Preparación del entorno
#
# En Colab, la siguiente celda instala el paquete `rdp` del curso (estilo de gráficas, datos y cuestionarios). En tu máquina, si usas el entorno del repositorio, ya está instalado.

# %%
import os, sys

RAMA = "main"  # rama del repositorio del curso de la que se toman paquete y datos
os.environ["RDP_RAMA"] = RAMA
if "google.colab" in sys.modules:
    # %pip install -q "rdp @ git+https://github.com/ml-unison/ml-unison.github.io@{RAMA}#subdirectory=paquete"
    pass

# %%
import collections
import math
import re
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch, torch.nn as nn, torch.nn.functional as F

import rdp

rdp.estilo.usar()
SEMILLA = 2015
AZUL, ROJO, DORADO_OSC, GRIS = rdp.estilo.AZUL, rdp.estilo.ROJO, rdp.estilo.DORADO_OSC, rdp.estilo.GRIS
TINTA, TENUE = rdp.estilo.TINTA, rdp.estilo.TENUE

# La verificación automática del repositorio entrena con menos datos (RDP_RAPIDO=1);
# las cifras del texto son las de la ejecución normal (unos 4 minutos en una CPU reciente y más de 20 en una vieja; uno o dos con GPU).
RAPIDO = os.environ.get("RDP_RAPIDO") == "1"
dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(SEMILLA)
print("dispositivo:", dispositivo, "| modo rápido:", RAPIDO)

# %% [markdown]
# ## 1. Los datos: pares de oraciones de Tatoeba
#
# [Tatoeba](https://tatoeba.org) es un proyecto colaborativo de oraciones traducidas por voluntarios a cientos de idiomas (licencia CC BY 2.0 Francia). Usamos los pares español–inglés en la versión de [manythings.org/anki](https://www.manythings.org/anki/), que solo incluye oraciones de hablantes nativos o revisadas. El archivo del curso tiene dos columnas: `es` (la oración fuente) y `en` (su traducción).

# %%
pares = rdp.datos.cargar("tatoeba_es_en.tsv.gz")
print(f"{len(pares):,} pares; {pares['es'].nunique():,} oraciones en español distintas")
pares.sample(8, random_state=SEMILLA)

# %% [markdown]
# Hay menos oraciones en español distintas que pares: muchas tienen **varias traducciones** al inglés. Por ejemplo:

# %%
varias = pares.groupby("es")["en"].agg(list)
varias[varias.str.len() >= 4].head(3).to_dict()

# %% [markdown]
# Eso es una bendición y un peligro. Bendición, porque traducir no tiene una sola respuesta correcta y aquí tenemos varias **referencias**. Peligro, porque si partimos los **pares** al azar, la misma oración en español puede caer en entrenamiento con una traducción y en prueba con otra: el modelo la habría visto y la prueba mediría memoria. Por eso partimos por **oración en español**: cada oración fuente, con todas sus traducciones, va completa a un solo conjunto.
#
# ### Tokenización
#
# Las redes no leen texto, leen números. Primero partimos cada oración en ***tokens***: pasamos a minúsculas y separamos las palabras de los signos de puntuación (cada signo es un token); las contracciones del inglés, como «isn't» o «I'm», quedan como un solo token. Así, «¿Dónde está Tom?» queda como `¿ dónde está tom ?`. Es la tokenización más sencilla posible; los sistemas modernos parten en pedazos de palabra (*subword*), lo que permite manejar palabras que nunca se vieron.

# %%
def tokenizar(oracion):
    """Minúsculas; palabras (con sus contracciones, como «isn't») y signos de puntuación como tokens."""
    return re.findall(r"\w+(?:'\w+)*|[^\w\s]", oracion.lower().replace("\u200b", ""))


pares["fuente"] = pares["es"].map(tokenizar)
pares["destino"] = pares["en"].map(tokenizar)
print(tokenizar("¿Dónde está Tom?"), tokenizar("The red house isn't mine."))

# %% [markdown]
# ### Partición sin fuga
#
# Barajamos las oraciones en español **distintas** y mandamos el 10 % a prueba, el 5 % a validación y el resto a entrenamiento.

# %%
rng = np.random.default_rng(SEMILLA)
unicas = np.array(sorted(pares["es"].unique()))
rng.shuffle(unicas)
n_u = len(unicas)
conjunto = {s: "prueba" if i < 0.10 * n_u else "validación" if i < 0.15 * n_u else "entrenamiento"
            for i, s in enumerate(unicas)}
pares["conjunto"] = pares["es"].map(conjunto)
ent = pares[pares["conjunto"] == "entrenamiento"]
assert not set(ent["es"]) & set(pares.loc[pares["conjunto"] != "entrenamiento", "es"])   # ninguna fuente se repite
pares["conjunto"].value_counts()

# %% [markdown]
# ### Vocabularios
#
# Cada token se representa con un número: su índice en el **vocabulario**. Los vocabularios se construyen **solo con el entrenamiento** (otra forma de no espiar la prueba) y llevan cuatro tokens especiales:
#
# - `<pad>` (relleno): para juntar oraciones de distinta longitud en un mismo lote, las cortas se rellenan con este token, que el modelo aprende a ignorar;
# - `<desc>` (desconocido): cualquier palabra que no esté en el vocabulario;
# - `<ini>` (inicio): la primera «palabra anterior» que recibe el decodificador, cuando todavía no ha escrito nada;
# - `<fin>` (fin): el decodificador lo escribe para decir «ya terminé». Así es como el modelo **decide la longitud** de la traducción.
#
# Un vocabulario con todas las palabras haría la capa de salida enorme (una clase por palabra) y lenta en CPU. Nos quedamos con las 4,000 palabras más frecuentes del español y las 3,000 del inglés, y trabajamos con los pares cuyas palabras están **todas** en esos vocabularios (en los tres conjuntos, con el mismo criterio). Perdemos los pares con palabras raras, pero el modelo no tiene que adivinar nombres propios o términos técnicos que vio una o dos veces, y la comparación entre modelos, que es lo que nos interesa, no cambia.

# %%
K_ES, K_EN = 4000, 3000
PAD, DESC, INI, FIN = 0, 1, 2, 3
ESPECIALES = ["<pad>", "<desc>", "<ini>", "<fin>"]


def vocabulario(oraciones, k):
    cuentas = collections.Counter(w for t in oraciones for w in t)
    return ESPECIALES + sorted(cuentas, key=lambda w: (-cuentas[w], w))[:k]


voc_es, voc_en = vocabulario(ent["fuente"], K_ES), vocabulario(ent["destino"], K_EN)
indice_es = {w: i for i, w in enumerate(voc_es)}
indice_en = {w: i for i, w in enumerate(voc_en)}
conocidas_es, conocidas_en = set(voc_es[4:]), set(voc_en[4:])
cubierto = (pares["fuente"].map(lambda t: all(w in conocidas_es for w in t))
            & pares["destino"].map(lambda t: all(w in conocidas_en for w in t)))
print(f"pares con todas sus palabras en el vocabulario: {cubierto.sum():,} de {len(pares):,} ({cubierto.mean():.0%})")
datos = pares[cubierto]
datos.groupby("conjunto").agg(pares=("es", "size"), oraciones_es=("es", "nunique"))

# %% [markdown]
# Las oraciones de Tatoeba son cortas: la mitad tiene 7 tokens o menos (contando la puntuación). Pero hay de todo, y las largas son justamente las que nos van a interesar.

# %%
largo_es = datos["fuente"].str.len()
fig, ax = plt.subplots(figsize=(10, 3.6))
ax.hist(largo_es, bins=np.arange(0.5, largo_es.max() + 1.5), color=AZUL)
ax.set_yscale("log")
ax.set_xlabel("tokens de la oración en español")
ax.set_ylabel("pares (escala log)")
ax.set_title("Longitud de las oraciones fuente")
plt.show()
print(f"mediana {largo_es.median():.0f} tokens; {(largo_es > 12).sum():,} pares con más de 12; máximo {largo_es.max()}")

# %% [markdown]
# Para el entrenamiento convertimos cada oración en su lista de índices. A la traducción le agregamos `<ini>` al principio y `<fin>` al final. Los lotes se arman con oraciones de **longitud parecida** (ordenamos por longitud con un poco de ruido y barajamos los lotes), para no gastar cómputo en relleno.

# %%
def codificar(tokens, indice):
    return [indice.get(w, DESC) for w in tokens]


def tensores(df):
    X = [codificar(t, indice_es) for t in df["fuente"]]
    Y = [[INI] + codificar(t, indice_en) + [FIN] for t in df["destino"]]
    return X, Y


def rellenar(secuencias):
    """Lista de listas de índices → tensor (B, longitud máxima), rellenado con <pad>."""
    salida = torch.full((len(secuencias), max(map(len, secuencias))), PAD, dtype=torch.long)
    for i, s in enumerate(secuencias):
        salida[i, :len(s)] = torch.tensor(s)
    return salida


def lotes(X, Y, tam, semilla=None):
    """Lotes de oraciones de longitud parecida; con semilla, en orden aleatorio."""
    g = np.random.default_rng(semilla)
    largo = np.array([len(x) for x in X]) + (g.random(len(X)) if semilla is not None else 0)
    orden = np.argsort(largo, kind="stable")
    grupos = [orden[i:i + tam] for i in range(0, len(orden), tam)]
    if semilla is not None:
        g.shuffle(grupos)
    for grupo in grupos:
        yield rellenar([X[i] for i in grupo]).to(dispositivo), rellenar([Y[i] for i in grupo]).to(dispositivo)


X_ent, Y_ent = tensores(datos[datos["conjunto"] == "entrenamiento"])
X_val, Y_val = tensores(datos[datos["conjunto"] == "validación"])
if RAPIDO:                                  # en el modo rápido, una muestra pequeña
    X_ent, Y_ent, X_val, Y_val = X_ent[::20], Y_ent[::20], X_val[::4], Y_val[::4]
print(f"entrenamiento: {len(X_ent):,} pares   validación: {len(X_val):,} pares")
print("ejemplo:", X_ent[0], "→", Y_ent[0])
print("        ", [voc_es[i] for i in X_ent[0]], "→", [voc_en[i] for i in Y_ent[0]])

# %% [markdown]
# ## 2. El modelo codificador–decodificador
#
# Llamemos $x_1, \dots, x_S$ a los tokens de la oración en español ($S$ es su longitud) y $y_1, \dots, y_T$ a los de la traducción ($T$ es la suya, y no tiene por qué ser igual a $S$). Queremos un modelo de la probabilidad condicional de la traducción dada la fuente. Por la regla de la cadena,
#
# $$P(y_1, \dots, y_T \mid x_1, \dots, x_S) = \prod_{t=1}^{T} P(y_t \mid y_1, \dots, y_{t-1},\, x_1, \dots, x_S),$$
#
# es decir, un clasificador que, viendo **toda la oración fuente** y **lo que ya se tradujo**, da la probabilidad de cada palabra del vocabulario inglés como la siguiente. El modelo *seq2seq* (Cho et al., 2014; Sutskever, Vinyals y Le, 2014) lo construye con dos redes recurrentes:
#
# - El **codificador** lee la oración fuente y produce un estado $\mathbf{h}_s$ por cada posición $s = 1, \dots, S$: lo que la red «sabe» de la oración alrededor de la palabra $s$.
# - El **decodificador** escribe la traducción palabra por palabra. Su estado $\mathbf{s}_t$ resume lo que ya escribió, y en cada paso recibe la palabra anterior $y_{t-1}$ (al principio, `<ini>`) y un **vector de contexto** $\mathbf{c}$ con la información de la fuente.
#
# En el modelo original, $\mathbf{c}$ es **el último estado del codificador**: toda la oración, de 3 o de 30 palabras, comprimida en un solo vector de tamaño fijo. Esa es la idea que vamos a poner a prueba.
#
# ### Las piezas
#
# Usamos **GRU** (*gated recurrent unit*, del mismo artículo de Cho et al.), una recurrente con compuertas, más sencilla que la LSTM. En cada posición $t$ de la secuencia que lee, una compuerta de actualización $\mathbf{z}_t$ decide cuánto del estado anterior se conserva y cuánto se reemplaza por un candidato nuevo,
#
# $$\mathbf{h}_t = (1 - \mathbf{z}_t) \odot \mathbf{h}_{t-1} + \mathbf{z}_t \odot \tilde{\mathbf{h}}_t,$$
#
# con la misma «autopista» aditiva para el gradiente que tiene la LSTM ($\odot$ es el producto componente a componente; $\mathbf{z}_t$ y el candidato $\tilde{\mathbf{h}}_t$ se calculan con pesos a partir de $\mathbf{h}_{t-1}$ y la entrada). Las dimensiones:
#
# - **Encajes** (*embeddings*): cada palabra se convierte en un vector aprendido de 128 números, $\mathbf{e}_{x_s}$ para el español y $\mathbf{e}_{y_t}$ para el inglés.
# - **Codificador bidireccional**: una GRU lee la oración de izquierda a derecha y otra de derecha a izquierda, con estados de 128 cada una. Juntas dan $\mathbf{h}_s = [\overrightarrow{\mathbf{h}}_s; \overleftarrow{\mathbf{h}}_s] \in \mathbb{R}^{256}$, que describe la palabra $s$ con lo que tiene antes **y** después. El **resumen** de la oración es $\mathbf{c} = [\overrightarrow{\mathbf{h}}_S; \overleftarrow{\mathbf{h}}_1]$: lo último que leyó cada dirección.
# - **Decodificador**: una GRU con estado $\mathbf{s}_t \in \mathbb{R}^{256}$ que empieza en $\mathbf{s}_0 = \tanh(\mathbf{W}_0\mathbf{c} + \mathbf{b}_0)$ y en cada paso recibe $[\mathbf{e}_{y_{t-1}}; \mathbf{c}]$.
# - **Contexto del paso $t$**, $\mathbf{c}_t$: es lo **único** que cambia entre los tres modelos. Sin atención, $\mathbf{c}_t = \mathbf{c}$ en todos los pasos.
# - **Salida**: una capa oculta y un *softmax* sobre las 3,004 palabras del inglés,
#
# $$P(y_t \mid y_{<t}, \mathbf{x}) = \operatorname{softmax}\big(\mathbf{W}_o \tanh(\mathbf{W}_p[\mathbf{s}_t; \mathbf{c}_t] + \mathbf{b}_p) + \mathbf{b}_o\big).$$
#
# Con atención, el decodificador sigue recibiendo el resumen $\mathbf{c}$; la atención **agrega** el contexto $\mathbf{c}_t$, distinto en cada paso. Así, los modelos 2 y 3 son exactamente el modelo 1 más un mecanismo de atención, y la comparación es justa.

# %%
D_ENCAJE, M = 128, 256      # tamaño de los encajes y de los estados h_s y s_t


class Codificador(nn.Module):
    def __init__(self):
        super().__init__()
        self.encaje = nn.Embedding(len(voc_es), D_ENCAJE, padding_idx=PAD)
        self.gru = nn.GRU(D_ENCAJE, M // 2, batch_first=True, bidirectional=True)

    def forward(self, x):                        # x: (B, S) índices
        mascara = x != PAD                       # True en las palabras reales
        empacado = nn.utils.rnn.pack_padded_sequence(self.encaje(x), mascara.sum(1).cpu(),
                                                     batch_first=True, enforce_sorted=False)
        H, ultimo = self.gru(empacado)           # ultimo: (2, B, M/2), el último estado de cada dirección
        H, _ = nn.utils.rnn.pad_packed_sequence(H, batch_first=True, total_length=x.shape[1])
        c = torch.cat([ultimo[0], ultimo[1]], dim=-1)
        return H, c, mascara                     # H: (B, S, M) los h_s;  c: (B, M) el resumen


class SinAtencion(nn.Module):
    """Modelo 1: el contexto es el mismo resumen c en todos los pasos."""
    def forward(self, Sd, H, mascara, c):        # Sd: (B, T, M) los estados s_t del decodificador
        return c[:, None].expand(-1, Sd.shape[1], -1), None


class Traductor(nn.Module):
    def __init__(self, atencion):
        super().__init__()
        self.codificador = Codificador()
        self.atencion = atencion
        self.inicial = nn.Linear(M, M)                               # W_0, b_0
        self.encaje = nn.Embedding(len(voc_en), D_ENCAJE, padding_idx=PAD)
        self.gru = nn.GRU(D_ENCAJE + M, M, batch_first=True)
        self.oculta = nn.Linear(2 * M, M)                            # W_p, b_p
        self.salida = nn.Linear(M, len(voc_en))                      # W_o, b_o

    def decodificar(self, y_prev, H, mascara, c, s):
        """Varios pasos del decodificador a partir del estado s; devuelve logits, último estado y pesos α."""
        entrada = torch.cat([self.encaje(y_prev), c[:, None].expand(-1, y_prev.shape[1], -1)], dim=-1)
        Sd, s = self.gru(entrada, s[None])
        Ct, alfa = self.atencion(Sd, H, mascara, c)
        logits = self.salida(torch.tanh(self.oculta(torch.cat([Sd, Ct], dim=-1))))
        return logits, s[0], alfa

    def forward(self, x, y_prev):
        H, c, mascara = self.codificador(x)
        return self.decodificar(y_prev, H, mascara, c, torch.tanh(self.inicial(c)))[0]


n_param = lambda m: sum(p.numel() for p in m.parameters())
print(f"parámetros del modelo sin atención: {n_param(Traductor(SinAtencion())):,}")

# %% [markdown]
# Un detalle de eficiencia: en el decodificador, el estado $\mathbf{s}_t$ depende solo de las palabras anteriores y de $\mathbf{c}$, no del contexto $\mathbf{c}_t$. Por eso `nn.GRU` puede recorrer todos los pasos de una vez, y la atención se calcula después para todos los $t$ en paralelo. (En el artículo de Bahdanau et al., $\mathbf{c}_t$ también entra a la GRU; nosotros seguimos la variante de Luong, Pham y Manning, 2015, que es más rápida de entrenar y funciona igual de bien.)
#
# ### Entrenamiento: forzamiento del maestro
#
# Al entrenar, en el paso $t$ le damos al decodificador la palabra anterior **correcta** $y_{t-1}$ de la referencia, no la que él predijo. A esto se le llama **forzamiento del maestro** (*teacher forcing*): es como un profesor que, en cada palabra, corrige al alumno antes de que siga. Así, todos los pasos se entrenan a la vez y un error al principio no arruina el resto de la oración. La pérdida de un par es la entropía cruzada de cada palabra de la referencia (incluido el `<fin>`), y $L$ es su promedio sobre todas las palabras del lote:
#
# $$\ell = -\sum_{t=1}^{T+1} \ln P_\theta(y_t \mid y_{<t}, \mathbf{x}), \qquad y_{T+1} = \texttt{<fin>}.$$
#
# Los tres modelos se entrenan **igual**: cuatro épocas (cuatro pasadas por todos los pares de entrenamiento), el mismo orden de los lotes (64 pares cada uno), la misma semilla para los pesos iniciales, Adam con tasa $2\times10^{-3}$ que baja a cero con un calendario coseno, y recorte del gradiente a norma 1.

# %%
EPOCAS = 1 if RAPIDO else 4
TAM_LOTE = 64


def perdida(modelo, x, y):
    logits = modelo(x, y[:, :-1])                       # forzamiento del maestro: entra y_0..y_T, sale y_1..y_{T+1}
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y[:, 1:].reshape(-1), ignore_index=PAD)


@torch.no_grad()
def perdida_validacion(modelo):
    modelo.eval()
    total = palabras = 0
    for x, y in lotes(X_val, Y_val, 256):
        k = (y[:, 1:] != PAD).sum().item()
        total += perdida(modelo, x, y).item() * k
        palabras += k
    modelo.train()
    return total / palabras


def entrenar(modelo, epocas=EPOCAS, tasa=2e-3, evaluaciones_por_epoca=4):
    modelo.to(dispositivo)
    opt = torch.optim.Adam(modelo.parameters(), lr=tasa, fused=True)    # «fused»: la versión rápida de Adam
    por_epoca = math.ceil(len(X_ent) / TAM_LOTE)
    total = epocas * por_epoca
    calendario = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 0.5 * (1 + math.cos(math.pi * k / total)))
    historia, inicio, paso, acumulada = [], time.time(), 0, []
    marcas = {round(por_epoca * k / evaluaciones_por_epoca) for k in range(1, epocas * evaluaciones_por_epoca + 1)}
    for epoca in range(epocas):
        for x, y in lotes(X_ent, Y_ent, TAM_LOTE, semilla=SEMILLA + epoca):
            l = perdida(modelo, x, y)
            opt.zero_grad()
            l.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            opt.step()
            calendario.step()
            paso += 1
            acumulada.append(l.item())
            if paso in marcas:
                historia.append({"época": paso / por_epoca, "entrenamiento": np.mean(acumulada),
                                 "validación": perdida_validacion(modelo)})
                acumulada = []
    print(f"{total} pasos en {time.time() - inicio:.0f} s; pérdida de validación final {historia[-1]['validación']:.3f}")
    return pd.DataFrame(historia).set_index("época")

# %% [markdown]
# ## 3. Modelo 1: *seq2seq* sin atención

# %%
torch.manual_seed(SEMILLA)
sin_atencion = Traductor(SinAtencion())
historia_1 = entrenar(sin_atencion)

# %% [markdown]
# ### Traducir: decodificación voraz y búsqueda en haz
#
# Al traducir ya no hay referencia: el decodificador recibe la palabra que **él mismo** escribió en el paso anterior. La forma más sencilla es la **decodificación voraz**: en cada paso escribir la palabra más probable, hasta que salga `<fin>` (o hasta un límite de $2S + 5$ palabras). Lo hacemos en lotes, para traducir miles de oraciones a la vez.

# %%
@torch.no_grad()
def traducir_lote(modelo, x):
    """Decodificación voraz de un lote; devuelve índices (B, pasos) y pesos de atención (B, pasos, S)."""
    modelo.eval()
    H, c, mascara = modelo.codificador(x)
    s = torch.tanh(modelo.inicial(c))
    y = torch.full((x.shape[0], 1), INI, device=x.device)
    salidas, pesos = [], []
    terminada = torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)
    for _ in range(2 * x.shape[1] + 5):
        logits, s, alfa = modelo.decodificar(y, H, mascara, c, s)
        y = logits.argmax(-1)
        salidas.append(y)
        pesos.append(alfa if alfa is not None else torch.zeros(x.shape[0], 1, x.shape[1], device=x.device))
        terminada |= y[:, 0] == FIN
        if terminada.all():
            break
    modelo.train()
    return torch.cat(salidas, 1).cpu(), torch.cat(pesos, 1).cpu()


def a_palabras(indices):
    indices = list(indices)
    return [voc_en[i] for i in (indices[:indices.index(FIN)] if FIN in indices else indices)]


def traducir(modelo, oraciones_tokens, tam=256):
    """Traduce una lista de oraciones tokenizadas (en lotes de longitud parecida)."""
    X = [codificar(t, indice_es) for t in oraciones_tokens]
    orden = np.argsort([len(x) for x in X], kind="stable")
    salida = [None] * len(X)
    for i in range(0, len(X), tam):
        grupo = orden[i:i + tam]
        indices, _ = traducir_lote(modelo, rellenar([X[j] for j in grupo]).to(dispositivo))
        for j, fila in zip(grupo, indices.tolist()):
            salida[j] = a_palabras(fila)
    return salida


def traduce(modelo, oracion):
    return " ".join(traducir(modelo, [tokenizar(oracion)])[0])


for oracion in ["La casa roja es muy grande.", "Tengo hambre.", "¿Dónde está la estación de tren?",
                "Mi hermana menor quiere estudiar medicina en la universidad el próximo año."]:
    print(f"{oracion:75s} → {traduce(sin_atencion, oracion)}")

# %% [markdown]
# La decodificación voraz puede equivocarse por miopía: la palabra más probable **ahora** puede llevar a una traducción completa poco probable. La **búsqueda en haz** (*beam search*) guarda en cada paso las $k$ traducciones parciales más probables (el **ancho** del haz), extiende cada una con sus $k$ mejores palabras siguientes, y de esos $k^2$ candidatos se queda otra vez con los $k$ mejores, según la log-probabilidad acumulada $\sum_t \ln P(y_t \mid y_{<t}, \mathbf{x})$. Las que terminan en `<fin>` se apartan. Al final se elige la de mayor log-probabilidad **por palabra**: si no dividiéramos entre la longitud, ganarían siempre las traducciones cortas, porque cada palabra extra multiplica la probabilidad por un número menor que 1. Con $k = 1$ es la decodificación voraz.

# %%
@torch.no_grad()
def busqueda_en_haz(modelo, oracion, ancho=4):
    """Devuelve las mejores traducciones de una oración con su log-probabilidad por palabra."""
    modelo.eval()
    x = rellenar([codificar(tokenizar(oracion), indice_es)]).to(dispositivo)
    H, c, mascara = modelo.codificador(x)
    vivas = [([], 0.0, torch.tanh(modelo.inicial(c))[0])]       # (palabras, log-probabilidad, estado s)
    terminadas = []
    for _ in range(2 * x.shape[1] + 5):
        k = len(vivas)
        y = torch.tensor([[p[-1] if p else INI] for p, _, _ in vivas], device=dispositivo)
        logits, s, _ = modelo.decodificar(y, H.expand(k, -1, -1), mascara.expand(k, -1), c.expand(k, -1),
                                          torch.stack([e for _, _, e in vivas]))
        lp = logits[:, 0].log_softmax(-1)
        mejores = lp.topk(ancho)
        candidatos = [(p + [w], puntos + v, s[i])
                      for i, (p, puntos, _) in enumerate(vivas)
                      for v, w in zip(mejores.values[i].tolist(), mejores.indices[i].tolist())]
        candidatos.sort(key=lambda h: -h[1])
        vivas = []
        for h in candidatos[:ancho]:
            (terminadas if h[0][-1] == FIN else vivas).append(h)
        if not vivas or len(terminadas) >= ancho:
            break
    modelo.train()
    finales = sorted(terminadas or vivas, key=lambda h: -h[1] / len(h[0]))
    return [(" ".join(a_palabras(p)), puntos / len(p)) for p, puntos, _ in finales]


for oracion in ["Tengo hambre.", "Mi hermana menor quiere estudiar medicina en la universidad el próximo año."]:
    print(oracion)
    print(f"   voraz: {traduce(sin_atencion, oracion)}")
    for texto, lp in busqueda_en_haz(sin_atencion, oracion)[:3]:
        print(f"   haz:   {texto:60s} (log-prob. por palabra {lp:.2f})")

# %% [markdown]
# Con «Tengo hambre» las dos búsquedas coinciden en «i'm hungry», y el haz muestra las alternativas que el modelo consideró («i am hungry» es correcta pero menos probable para él). Con la oración larga, el haz encuentra traducciones que el modelo considera **más probables** por palabra que la voraz, pero no necesariamente mejores: la primera, «my sister is older than mary studying in the month», no tiene nada que ver con estudiar medicina; la segunda, casi igual de probable para el modelo, se acerca más («my sister wants to study japanese…»), pero el modelo no la prefiere. La búsqueda en haz solo encuentra mejor lo que el modelo cree; si el modelo está equivocado, no lo arregla. Y este modelo, como veremos, se equivoca mucho más en las oraciones largas. En el resto de la libreta usamos la decodificación voraz, que es más rápida.

# %% [markdown]
# ## 4. ¿Cómo medir una traducción? BLEU
#
# No hay una sola traducción correcta, así que no podemos medir exactitud palabra por palabra. **BLEU** (*bilingual evaluation understudy*; Papineni et al., 2002), la medida estándar durante dos décadas, compara la traducción candidata con una o varias **referencias humanas** contando $n$-gramas (secuencias de $n$ palabras seguidas) en común:
#
# - **Precisión modificada de $n$-gramas**, $p_n$: de los $n$-gramas de la candidata, qué fracción aparece en alguna referencia. Cada $n$-grama cuenta a lo más tantas veces como aparece en la referencia (si no, «the the the the» tendría precisión perfecta contra «the cat»). Se calcula para $n = 1, 2, 3, 4$: los unigramas miden si se eligieron las palabras correctas; los 4-gramas, si están en buen orden.
# - **Penalización por brevedad**, $\mathrm{BP}$: la precisión sola premiaría traducciones muy cortas («the») que no dicen casi nada. Si la candidata mide $c$ palabras y la referencia más parecida en longitud mide $r$, entonces $\mathrm{BP} = 1$ si $c > r$ y $\mathrm{BP} = e^{1 - r/c}$ si no.
#
# $$\mathrm{BLEU} = \mathrm{BP} \cdot \exp\Big(\frac{1}{4}\sum_{n=1}^{4} \ln p_n\Big) \times 100.$$
#
# Es la media **geométrica** de las cuatro precisiones: si alguna es cero, BLEU es cero. Por eso BLEU se calcula **sobre todo el corpus** (se suman los conteos de todas las oraciones antes de dividir) y no oración por oración, donde una frase corta sin ningún 4-grama correcto valdría cero aunque esté casi bien. Como referencia, en el artículo de la atención aditiva (Bahdanau et al., 2015), traduciendo noticias del inglés al francés, el modelo sin atención obtuvo 17.8 y el modelo con atención 26.8. BLEU tiene críticas serias (no entiende sinónimos ni paráfrasis), pero es simple, barato y sus cambios grandes sí reflejan cambios de calidad.
#
# Nuestras referencias son **todas** las traducciones de Tatoeba de cada oración de prueba, tokenizadas igual que el entrenamiento.

# %%
def ngramas(tokens, n):
    return collections.Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def bleu(candidatas, referencias, detalle=False):
    """BLEU de corpus (en %), con varias referencias por oración. Con detalle, también p_1..p_4 y BP."""
    aciertos, totales = np.zeros(4), np.zeros(4)
    c = r = 0
    for cand, refs in zip(candidatas, referencias):
        c += len(cand)
        r += min((abs(len(ref) - len(cand)), len(ref)) for ref in refs)[1]    # la referencia de longitud más cercana
        for n in range(1, 5):
            maximo = collections.Counter()
            for ref in refs:
                maximo |= ngramas(ref, n)                                       # conteo máximo en alguna referencia
            aciertos[n - 1] += sum(min(k, maximo[g]) for g, k in ngramas(cand, n).items())
            totales[n - 1] += max(len(cand) - n + 1, 0)
    bp = 1.0 if c > r else math.exp(1 - r / c)
    valor = 0.0 if aciertos.min() == 0 else 100 * bp * math.exp(np.mean(np.log(aciertos / totales)))
    return (valor, aciertos / totales, bp) if detalle else valor


referencia = tokenizar("The red house is very big.")
filas = {}
for candidata in ["The red house is very big.", "The house red is very big.", "The house is very big.", "The red house."]:
    valor, p, bp = bleu([tokenizar(candidata)], [[referencia]], detalle=True)
    filas[candidata] = {"p1": p[0], "p2": p[1], "p3": p[2], "p4": p[3], "BP": bp, "BLEU": valor}
pd.DataFrame(filas).T.round(3)

# %% [markdown]
# Contra la referencia «The red house is very big.»: la traducción idéntica vale 100. Con «house red» todas las palabras son correctas ($p_1 = 1$), pero se pierden la mitad de los bigramas y casi todos los 4-gramas, y BLEU baja a 47.3. Si se **omite** «red», todos los $n$-gramas que quedan son correctos y solo castiga la brevedad: 67.3, más que la versión con el orden equivocado aunque perdió información. Y «The red house.» es demasiado corta ($\mathrm{BP} = 0.47$) y además su único 4-grama, «the red house .», no está en la referencia: $p_4 = 0$ y BLEU vale 0, aunque las tres palabras son correctas. Por eso se calcula sobre todo el corpus. BLEU es una medida burda; sirve para comparar sistemas en miles de oraciones, no para juzgar una sola.
#
# ### El modelo 1 en el conjunto de prueba
#
# Traducimos todas las oraciones de prueba (cada oración en español una sola vez, con todas sus referencias) y calculamos BLEU global y **por longitud de la oración fuente**.

# %%
prueba = datos[datos["conjunto"] == "prueba"].groupby("es", sort=False)["destino"].agg(list)
if RAPIDO:
    prueba = prueba.iloc[::10]
fuentes_prueba = [tokenizar(s) for s in prueba.index]
referencias = list(prueba.values)
largo_prueba = np.array([len(t) for t in fuentes_prueba])
CORTES = [(1, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 15), (16, 40)]
grupos = [f"{a}–{b}" if b < 40 else f"{a} o más" for a, b in CORTES]
print(f"{len(fuentes_prueba):,} oraciones de prueba con {sum(map(len, referencias)):,} referencias")
print("oraciones por grupo de longitud:", dict(zip(grupos, [int(((largo_prueba >= a) & (largo_prueba <= b)).sum()) for a, b in CORTES])))


def bleu_por_longitud(candidatas):
    return [bleu([c for c, l in zip(candidatas, largo_prueba) if a <= l <= b],
                 [r for r, l in zip(referencias, largo_prueba) if a <= l <= b]) for a, b in CORTES]


inicio = time.time()
salidas = {"sin atención": traducir(sin_atencion, fuentes_prueba)}
print(f"traducción en {time.time() - inicio:.0f} s;  BLEU = {bleu(salidas['sin atención'], referencias):.1f}")
pd.Series(bleu_por_longitud(salidas["sin atención"]), index=grupos, name="BLEU sin atención").round(1).to_frame().T

# %% [markdown]
# El modelo 1 obtiene un BLEU de 43.8 en las 7,416 oraciones de prueba, pero el promedio esconde lo más interesante: en las oraciones de 1 a 4 tokens llega a 60.5, y de ahí baja sin parar hasta 13.3 en las de 16 o más. Ya lo habíamos visto en la primera prueba: «La casa roja es muy grande» salió «the house is very large» (se perdió el «roja») y la oración larga sobre la hermana que quiere estudiar medicina se volvió otra cosa. Parte de la caída es natural (una oración larga tiene más oportunidades de equivocarse), pero ¿cuánta? Para saberlo necesitamos un modelo que no tenga que comprimir la oración en un solo vector.
#
# ## 5. Modelo 2: atención aditiva (Bahdanau, Cho y Bengio, 2015)
#
# El problema del modelo 1 es de diseño, no de entrenamiento: el decodificador solo ve la oración fuente a través de **un vector de 256 números**, sea la oración de 3 palabras o de 25. Bahdanau, Cho y Bengio propusieron no comprimir: guardar **todos** los estados $\mathbf{h}_1, \dots, \mathbf{h}_S$ del codificador y, en cada paso $t$ del decodificador, armar un contexto propio $\mathbf{c}_t$ como un **promedio ponderado** de ellos, con pesos que dependen de qué se está escribiendo:
#
# $$\mathbf{c}_t = \sum_{s=1}^{S} \alpha_{ts}\,\mathbf{h}_s, \qquad \alpha_{ts} = \frac{\exp(e_{ts})}{\sum_{s'=1}^{S}\exp(e_{ts'})}, \qquad e_{ts} = \mathbf{v}\T\tanh(\mathbf{W}\mathbf{s}_t + \mathbf{U}\mathbf{h}_s + \mathbf{b}).$$
#
# - $e_{ts}$ es un **puntaje**: qué tan relevante es la palabra fuente $s$ para lo que el decodificador va a escribir en el paso $t$. Lo calcula una **red neuronal pequeña** de una capa oculta (por eso se llama atención *aditiva*: suma las dos proyecciones antes del $\tanh$). $\mathbf{W}$ y $\mathbf{U}$ son matrices de $256 \times 256$, $\mathbf{b}$ un sesgo y $\mathbf{v} \in \mathbb{R}^{256}$ un vector; todos se aprenden junto con el resto del traductor.
# - Los **pesos** $\alpha_{ts}$ son el *softmax* de los puntajes sobre las posiciones de la fuente: son positivos y suman 1 para cada $t$. Las posiciones de relleno reciben puntaje $-\infty$, es decir, peso cero.
# - El **contexto** $\mathbf{c}_t$ cambia en cada paso: si $\alpha_{ts}$ se concentra en una palabra, $\mathbf{c}_t$ es prácticamente su $\mathbf{h}_s$.
#
# Nadie le dice al modelo qué palabra corresponde a cuál: los pesos se aprenden solo porque ayudan a predecir la traducción, con el mismo descenso por gradiente de siempre (todo es derivable). El resultado es una **alineación suave** entre las dos oraciones, que podremos mirar.
#
# (En el artículo original, el puntaje usa el estado **anterior** $\mathbf{s}_{t-1}$, porque allí $\mathbf{c}_t$ entra a la GRU para calcular $\mathbf{s}_t$. Con nuestra variante el puntaje usa $\mathbf{s}_t$, que ya incluye la palabra anterior; la idea es la misma.)

# %%
class AtencionAditiva(nn.Module):
    """e_ts = v·tanh(W s_t + U h_s + b);  α = softmax_s(e);  c_t = Σ_s α_ts h_s."""
    def __init__(self, d_a=M):
        super().__init__()
        self.W = nn.Linear(M, d_a, bias=False)
        self.U = nn.Linear(M, d_a)                  # incluye el sesgo b
        self.v = nn.Linear(d_a, 1, bias=False)

    def puntajes(self, Sd, H, mascara):         # Sd: (B, T, M), H: (B, S, M) → e: (B, T, S)
        e = self.v(torch.tanh(self.W(Sd)[:, :, None, :] + self.U(H)[:, None, :, :])).squeeze(-1)
        return e.masked_fill(~mascara[:, None, :], float("-inf"))

    def forward(self, Sd, H, mascara, c):
        alfa = self.puntajes(Sd, H, mascara).softmax(dim=-1)
        return alfa @ H, alfa                   # (B, T, S) @ (B, S, M) → (B, T, M)


torch.manual_seed(SEMILLA)
aditiva = Traductor(AtencionAditiva())
historia_2 = entrenar(aditiva)
salidas["aditiva"] = traducir(aditiva, fuentes_prueba)
print(f"BLEU = {bleu(salidas['aditiva'], referencias):.1f}")

# %% [markdown]
# ## 6. Modelo 3: atención de producto punto escalado
#
# La red del puntaje aditivo se puede simplificar. Proyectamos el estado del decodificador a una **consulta** (*query*) y cada estado del codificador a una **clave** (*key*) y un **valor** (*value*):
#
# $$\mathbf{q}_t = \mathbf{W}_Q\mathbf{s}_t, \qquad \mathbf{k}_s = \mathbf{W}_K\mathbf{h}_s, \qquad \mathbf{v}_s = \mathbf{W}_V\mathbf{h}_s,$$
#
# y el puntaje es simplemente el producto punto entre consulta y clave, dividido entre $\sqrt{d_k}$:
#
# $$e_{ts} = \frac{\mathbf{q}_t\T\mathbf{k}_s}{\sqrt{d_k}}, \qquad \alpha_{ts} = \operatorname{softmax}_s(e_{ts}), \qquad \mathbf{c}_t = \sum_{s=1}^{S}\alpha_{ts}\,\mathbf{v}_s.$$
#
# Es una **búsqueda suave en un diccionario**: cada palabra fuente se anuncia con su clave $\mathbf{k}_s$ y ofrece su contenido $\mathbf{v}_s$; el decodificador pregunta con $\mathbf{q}_t$ y recibe una mezcla de los contenidos, pesada por qué tanto se parece cada clave a su pregunta. Las claves y los valores son proyecciones distintas porque «por qué me buscan» y «qué entrego» no tienen por qué ser lo mismo. Usamos $d_k = 128$ (consultas y claves) y valores de 256, para que $\mathbf{c}_t$ tenga el mismo tamaño que en los otros modelos.
#
# ¿Por qué $\sqrt{d_k}$? Si las componentes de $\mathbf{q}_t$ y $\mathbf{k}_s$ fueran independientes con media 0 y varianza 1, el producto punto, una suma de $d_k$ términos, tendría varianza $d_k$. Con $d_k = 128$, puntajes con desviación estándar de 11 saturarían el *softmax*: casi todo el peso en una sola posición y gradientes casi nulos para las demás. Dividir entre $\sqrt{d_k}$ regresa la varianza a 1.
#
# Con todas las consultas de una oración en las filas de $\mathbf{Q}$, y las claves y los valores en las de $\mathbf{K}$ y $\mathbf{V}$, todo el cálculo es una línea de álgebra lineal:
#
# $$\mathbf{C} = \operatorname{softmax}\!\Big(\frac{\mathbf{Q}\mathbf{K}\T}{\sqrt{d_k}}\Big)\mathbf{V}.$$
#
# Es **exactamente** la operación con la que se construyen los *transformers* (Vaswani et al., 2017). Ahí se usa de dos formas: la **atención cruzada**, como aquí (consultas del decodificador, claves y valores del codificador), y la **autoatención**, donde $\mathbf{Q}$, $\mathbf{K}$ y $\mathbf{V}$ salen de la misma oración. El paso que dieron los *transformers* fue quitar las recurrentes por completo y quedarse solo con atención.

# %%
class AtencionProducto(nn.Module):
    """q_t = W_Q s_t, k_s = W_K h_s, v_s = W_V h_s;  α = softmax_s(q·k/√d_k);  c_t = Σ_s α_ts v_s."""
    def __init__(self, d_k=128):
        super().__init__()
        self.W_Q = nn.Linear(M, d_k, bias=False)
        self.W_K = nn.Linear(M, d_k, bias=False)
        self.W_V = nn.Linear(M, M, bias=False)
        self.d_k = d_k

    def puntajes(self, Sd, H, mascara):
        Q, K = self.W_Q(Sd), self.W_K(H)                     # (B, T, d_k), (B, S, d_k)
        e = Q @ K.transpose(1, 2) / math.sqrt(self.d_k)     # (B, T, S)
        return e.masked_fill(~mascara[:, None, :], float("-inf"))

    def forward(self, Sd, H, mascara, c):
        alfa = self.puntajes(Sd, H, mascara).softmax(dim=-1)
        return alfa @ self.W_V(H), alfa


torch.manual_seed(SEMILLA)
producto = Traductor(AtencionProducto())
historia_3 = entrenar(producto)
salidas["producto punto"] = traducir(producto, fuentes_prueba)
print(f"BLEU = {bleu(salidas['producto punto'], referencias):.1f}")

# %% [markdown]
# ## 7. Comparación
#
# ### Parámetros y curvas de entrenamiento

# %%
modelos = {"sin atención": sin_atencion, "aditiva": aditiva, "producto punto": producto}
colores = {"sin atención": GRIS, "aditiva": AZUL, "producto punto": ROJO}
historias = {"sin atención": historia_1, "aditiva": historia_2, "producto punto": historia_3}
resumen = pd.DataFrame({
    "parámetros": {k: n_param(m) for k, m in modelos.items()},
    "parámetros de la atención": {k: n_param(m.atencion) for k, m in modelos.items()},
    "pérdida de validación": {k: h["validación"].iloc[-1] for k, h in historias.items()},
    "BLEU": {k: bleu(s, referencias) for k, s in salidas.items()},
})
resumen.style.format({"parámetros": "{:,}", "parámetros de la atención": "{:,}", "pérdida de validación": "{:.3f}", "BLEU": "{:.1f}"})

# %%
fig, ax = plt.subplots(figsize=(10, 4.6))
for nombre, h in historias.items():
    ax.plot(h.index, h["validación"], marker="o", ms=4, color=colores[nombre])
ax.set_xlim(0, EPOCAS * 1.25)
rdp.estilo.etiquetar(ax, EPOCAS * 1.03, {k: h["validación"].iloc[-1] for k, h in historias.items()})
ax.set_xlabel("época")
ax.set_ylabel("entropía cruzada por palabra (validación)")
ax.set_title("Curvas de validación de los tres traductores")
plt.show()

# %% [markdown]
# Los tres modelos tienen casi el mismo número de parámetros: la atención agrega unos 131 mil a los 2.56 millones del modelo base, un 5 %. Los dos con atención terminan con una pérdida de validación mucho menor (0.82 y 0.87 contra 1.09) y, en las curvas, se separan del modelo sin atención desde la primera media época. En BLEU, la diferencia es de unos 12 puntos: 55.7 la aditiva y 55.1 la de producto punto, contra 43.8 sin atención. Entre los dos tipos de atención no hay una diferencia que podamos distinguir del azar de una sola corrida; la de producto punto es más simple y más barata (no evalúa una red por cada par $(t, s)$, solo productos punto), y por eso es la que se quedó.
#
# ### La calidad según la longitud de la oración
#
# Esta es la gráfica central de la libreta: BLEU de cada modelo en las oraciones de prueba agrupadas por su número de tokens en español.

# %%
por_longitud = pd.DataFrame({k: bleu_por_longitud(s) for k, s in salidas.items()}, index=grupos)
por_longitud["oraciones"] = [int(((largo_prueba >= a) & (largo_prueba <= b)).sum()) for a, b in CORTES]
fig, ax = plt.subplots(figsize=(10, 4.8))
for nombre in salidas:
    ax.plot(range(len(grupos)), por_longitud[nombre], marker="o", color=colores[nombre])
ax.set_xticks(range(len(grupos)), [f"{g}\n({n:,})" for g, n in zip(grupos, por_longitud["oraciones"])])
ax.set_xlim(-0.3, len(grupos) + 0.6)
ax.set_ylim(0, None)
rdp.estilo.etiquetar(ax, len(grupos) - 0.85, {k: por_longitud[k].iloc[-1] for k in salidas})
ax.set_xlabel("tokens de la oración en español (oraciones de prueba en el grupo)")
ax.set_ylabel("BLEU")
ax.set_title("BLEU por longitud de la oración fuente")
plt.show()
por_longitud.round(1)

# %% [markdown]
# Las tres curvas bajan: las oraciones largas son más difíciles para cualquier traductor (y, además, hay muchas menos para entrenar). Pero bajan a ritmos muy distintos:
#
# - Sin atención, BLEU pasa de 60.5 en las oraciones de 1 a 4 tokens a 21.6 en las de 13 a 15: conserva poco más de la tercera parte. En las de 16 o más queda en 13.3.
# - Con atención aditiva pasa de 65.5 a 41.9 (conserva casi dos terceras partes), y en las de 16 o más, 31.4; con producto punto, de 66.0 a 39.8, y 33.6.
# - En las oraciones cortas la atención mejora unos 5 puntos (un 9 %); en las de 13 a 15 tokens, BLEU casi se **duplica** (de 21.6 a 40–42).
#
# Ese es el cuello de botella: un vector de 256 números alcanza para «Tengo hambre», pero no para una oración de quince palabras. Con atención el decodificador no tiene que recordar la oración: la vuelve a consultar en cada paso. (Los grupos largos tienen pocas oraciones, 156 y 49, así que sus cifras son ruidosas; por ejemplo, la diferencia entre 31.4 y 33.6 de los dos modelos con atención en el último grupo no es confiable. La tendencia sí lo es: se ve en todos los grupos.)

# %% [markdown]
# ## 8. ¿A dónde mira el traductor? Matrices de alineación
#
# Los pesos $\alpha_{ts}$ forman una matriz: una **fila** por cada palabra que escribió el traductor ($t$) y una **columna** por cada palabra de la fuente ($s$); cada fila suma 1. Si el modelo aprendió a traducir mirando la palabra correcta, la matriz debe parecerse a una diagonal, con desviaciones donde los idiomas cambian el orden. Escogimos cuatro oraciones de prueba (ninguna se vio en el entrenamiento): un adjetivo que cambia de lugar, una palabra que se traduce con varias, y dos oraciones largas.

# %%
@torch.no_grad()
def alineacion(modelo, oracion):
    tokens = tokenizar(oracion)
    indices, pesos = traducir_lote(modelo, rellenar([codificar(tokens, indice_es)]).to(dispositivo))
    indices = indices[0].tolist()
    n = indices.index(FIN) + 1 if FIN in indices else len(indices)          # incluye el <fin>
    return tokens, [voc_en[i] for i in indices[:n]], pesos[0, :n].numpy()


EJEMPLOS = ["Ella tiene un gato blanco.",                                          # adjetivo después del sustantivo
            "Te llamaré.",                                                         # una palabra → varias, y otro orden
            "Mañana llevaré a mi madre a dar una vuelta en mi auto nuevo.",        # larga, «mañana» se va al final
            "El hotel en el que nos quedamos el verano pasado está cerca del lago."]  # larga
assert set(EJEMPLOS) <= set(datos.loc[datos["conjunto"] == "prueba", "es"])        # todas son de prueba


def dibujar_alineacion(ax, fuente, destino, A, titulo):
    ax.imshow(A, cmap=rdp.estilo.SECUENCIAL, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(fuente)), fuente, rotation=60, ha="right", fontsize=10.5)
    ax.set_yticks(range(len(destino)), destino, fontsize=10.5)
    ax.tick_params(length=0)
    ax.grid(False)
    ax.set_title(titulo, fontsize=12)


for oracion in EJEMPLOS:
    fig, ejes = plt.subplots(1, 2, figsize=(12, 0.36 * len(tokenizar(oracion)) + 3.2))
    for ax, (nombre, modelo) in zip(ejes, [("aditiva", aditiva), ("producto punto", producto)]):
        fuente, destino, A = alineacion(modelo, oracion)
        dibujar_alineacion(ax, fuente, destino, A, f"Atención {nombre}")
    fig.suptitle(f"«{oracion}»  (filas: palabra escrita t; columnas: palabra fuente s)",
                 x=0.02, ha="left", color=rdp.estilo.MARINO, fontsize=12.5)
    plt.tight_layout()
    plt.show()
    print(f"referencia:    {' '.join(datos.loc[datos['es'] == oracion, 'destino'].iloc[0])}")
    print(f"sin atención:  {traduce(sin_atencion, oracion)}")

# %% [markdown]
# Lo que se ve en las matrices:
#
# - **«Ella tiene un gato blanco»** → «she has a white cat»: la diagonal se **cruza** justo donde el inglés invierte el orden. Al escribir «white», los dos modelos miran «blanco»; al escribir «cat», regresan a «gato». Nadie le enseñó al modelo que los adjetivos van antes en inglés ni qué palabra corresponde a cuál: lo aprendió porque así predice mejor. El modelo sin atención, en cambio, escribió «she has a cat»: se le perdió el adjetivo, igual que el «roja» de la primera prueba.
# - **«Te llamaré»** → «I'll call you»: en el modelo de producto punto, «I'll» y «call» salen las dos de «llamaré» (una palabra española que en inglés necesita sujeto, auxiliar y verbo), y «you» regresa a «te», que estaba **antes**. La aditiva usa «llamaré» para las tres palabras: también acierta la traducción, pero su alineación es menos limpia. Los pesos de atención no tienen por qué ser una alineación perfecta: son lo que le sirvió al modelo.
# - **Las dos oraciones largas** muestran los límites de modelos tan pequeños (sin atención, la del hotel se vuelve «the hotel hotel the lake is the lake in the lake…»). Hay tramos de diagonal limpia («mi madre» → «my mother», «mi auto nuevo» → «my new car», «el verano» → «the summer», «está cerca del lago» → «is near the lake») y errores reveladores: cuando el modelo repite palabras («my mother … my mother» en la aditiva, «the hotel … the hotel» en la de producto punto), es porque **vuelve a mirar** la misma palabra fuente. La atención, tal como la escribimos, no lleva la cuenta de qué partes de la fuente ya se tradujeron; los traductores neuronales posteriores agregaron esa «cobertura». Y «mañana», que aquí el español pone al principio, la aditiva la pierde; la de producto punto la escribe también al principio («tomorrow, i will…», correcto en inglés), mirando a la vez «mañana» y «llevaré».
#
# ### Un paso de la atención, número por número
#
# Para ver qué calcula la atención en un paso, tomemos la primera oración y el paso del decodificador en el que escribe «white». Con el estado $\mathbf{s}_t$ de ese paso, calculamos los puntajes $e_{ts}$ de cada palabra fuente y sus pesos $\alpha_{ts}$, en los dos modelos.

# %%
@torch.no_grad()
def un_paso(modelo, oracion, palabra):
    """Puntajes e_ts y pesos α_ts del paso en que el modelo escribe `palabra` (con forzamiento de su propia salida)."""
    tokens, destino, _ = alineacion(modelo, oracion)
    t = destino.index(palabra) if palabra in destino else 0
    x = rellenar([codificar(tokens, indice_es)]).to(dispositivo)
    y_prev = torch.tensor([[INI] + [indice_en[w] for w in destino[:t]]], device=dispositivo)
    H, c, mascara = modelo.codificador(x)
    Sd, _ = modelo.gru(torch.cat([modelo.encaje(y_prev), c[:, None].expand(-1, y_prev.shape[1], -1)], -1),
                       torch.tanh(modelo.inicial(c))[None])
    e = modelo.atencion.puntajes(Sd, H, mascara)[0, -1]
    return tokens, t + 1, e.numpy(), e.softmax(-1).numpy()


PALABRA_PASO = "white"
paso = {}
for nombre, modelo in [("aditiva", aditiva), ("producto punto", producto)]:
    tokens, t, e, a = un_paso(modelo, EJEMPLOS[0], PALABRA_PASO)
    paso[nombre] = pd.DataFrame({"e_ts": e, "α_ts": a}, index=tokens)
    print(f"{nombre}: paso t = {t}")
pd.concat(paso, axis=1).round(3)

# %% [markdown]
# En los dos modelos, el paso $t = 4$ (escribir «white», después de «she has a») pone casi todo el peso en «blanco»: 0.92 en la aditiva y 0.98 en la de producto punto. Lo poco que sobra va sobre todo a «gato» (0.05 y 0.02), lo cual tiene sentido: «white» y «cat» van juntos y el siguiente paso necesitará «gato». Fíjate en la escala de los puntajes: «blanco» tiene $e_{ts} = 5.44$ y «ella» $-4.85$ en la aditiva; una diferencia de 10 en los puntajes es un factor de $e^{10} \approx 22{,}000$ en los pesos. El *softmax* convierte diferencias moderadas de puntaje en decisiones casi duras, pero que siguen siendo derivables.

# %% [markdown]
# ## 9. Traducciones de ejemplo
#
# Veamos qué escriben los tres modelos en algunas oraciones de prueba de distintas longitudes (tomadas al azar dentro de cada grupo), junto con una de sus referencias.

# %%
g = np.random.default_rng(SEMILLA)
muestra = [int(g.choice(np.flatnonzero((largo_prueba >= a) & (largo_prueba <= b)))) for a, b in CORTES[::2]]
for i in muestra:
    print(f"[{largo_prueba[i]} tokens] {prueba.index[i]}")
    print(f"   referencia:      {' '.join(referencias[i][0])}")
    for nombre, s in salidas.items():
        print(f"   {nombre + ':':16s} {' '.join(s[i])}")
    print()

# %% [markdown]
# Las oraciones cortas salen bien o casi bien con los tres modelos; los errores están en las palabras menos comunes (en lugar de «stomachache», los tres escriben «pain») o en detalles como el pronombre («it's none of your business», en la aditiva). En las largas, el modelo sin atención produce texto fluido pero inventado: «when it was already left when i left home, the house had left» tiene la forma de una oración en inglés y casi nada del contenido. Con atención, la oración de 19 tokens sale casi bien: la aditiva conserva las dos citas con sus comillas, con errores («the party party», «i don't am sure»), y la de producto punto traduce la primera cita casi perfecta («are you going to tom's party yet?») pero se detiene antes de la segunda. Ninguno de los tres es un buen traductor: están entrenados con unos 70 mil pares y unos minutos de CPU; los sistemas comerciales usan cientos de millones de pares.

# %% [markdown]
# ## 10. Cierre: de la alineación a los *transformers*
#
# La historia de esta libreta es la historia de la traducción automática neuronal entre 2014 y 2017. El modelo codificador–decodificador mostró que una red podía aprender a traducir de punta a punta, sin reglas ni tablas de frases, pero el vector de contexto de tamaño fijo era un cuello de botella para las oraciones largas. La atención lo quitó: en lugar de recordar toda la oración en un vector, el decodificador **la vuelve a leer** en cada paso y elige qué mirar. De paso, la alineación entre palabras, que los sistemas estadísticos anteriores calculaban con modelos aparte, salió gratis.
#
# El último paso lo dieron Vaswani et al. (2017) con el título «*Attention is all you need*»: si la atención ya hace el trabajo de llevar información de una posición a otra, las recurrentes sobran. El *transformer* usa la atención de producto punto escalado del modelo 3, con varias cabezas en paralelo, también **dentro** de cada oración (autoatención), y como así se pierde el orden de las palabras, agrega encajes de posición. Sin recurrencia, todas las posiciones se calculan a la vez, lo que permitió entrenar con corpus y modelos muchísimo más grandes. Los grandes modelos de lenguaje actuales son decodificadores de ese *transformer*.
#
# Una advertencia final. Un traductor aprende de sus datos todo, incluidos sus sesgos: cuando el idioma fuente no dice algo que el destino exige (el género en «I am tired» → «estoy cansado/cansada», el sujeto omitido en «es médico» → «he/she is a doctor»), el modelo elige lo más frecuente en el corpus. Prates, Avelar y Lamb («Assessing gender bias in machine translation», *Neural Computing and Applications*, 2020) midieron con Google Translate que, al traducir del húngaro o el chino al inglés oraciones neutras sobre profesiones, el resultado se inclinaba a «he» muy por encima de la proporción real de hombres en esas profesiones. Desde 2018, Google Translate muestra las dos versiones, femenina y masculina, en algunas de esas frases.
#
# *Referencias:* K. Cho et al., «Learning phrase representations using RNN encoder–decoder for statistical machine translation», EMNLP 2014. I. Sutskever, O. Vinyals y Q. V. Le, «Sequence to sequence learning with neural networks», NeurIPS 2014. D. Bahdanau, K. Cho y Y. Bengio, «Neural machine translation by jointly learning to align and translate», ICLR 2015. M.-T. Luong, H. Pham y C. D. Manning, «Effective approaches to attention-based neural machine translation», EMNLP 2015. K. Papineni, S. Roukos, T. Ward y W.-J. Zhu, «BLEU: a method for automatic evaluation of machine translation», ACL 2002. A. Vaswani et al., «Attention is all you need», NeurIPS 2017. Datos: proyecto Tatoeba (tatoeba.org), CC BY 2.0 Francia, en la versión de manythings.org/anki.

# %% [markdown]
# ## 11. Autoevaluación

# %%
rdp.quiz.mostrar("u06", ids=["u06-p14", "u06-p16"])

# %% [markdown]
# ## 12. Ejercicios
#
# 1. **El cuello de botella, a propósito.** Entrena el modelo sin atención con estados más chicos ($M = 64$) y más grandes ($M = 512$), con el mismo número de épocas. ¿Cómo cambia la curva de BLEU por longitud? ¿El modelo con $M = 512$ alcanza al de atención con $M = 256$ en las oraciones largas? Compara también el número de parámetros.
# 2. **Atención sin puntaje.** Sustituye los pesos de atención por pesos **uniformes**, $\alpha_{ts} = 1/S$ (el contexto es el promedio de los $\mathbf{h}_s$). ¿Qué BLEU obtienes? ¿Es mejor o peor que el resumen $\mathbf{c}$ del modelo 1? ¿Qué te dice eso sobre de dónde viene la mejora de la atención?
# 3. **La escala.** Entrena el modelo 3 sin dividir entre $\sqrt{d_k}$, con $d_k = 128$. Mide la entropía promedio de las filas de $\alpha$, $-\sum_s \alpha_{ts}\ln\alpha_{ts}$, al inicio del entrenamiento con y sin escala, y compara las curvas de validación.
# 4. **Búsqueda en haz.** Traduce las 500 primeras oraciones de prueba con búsqueda en haz de ancho 1, 2, 4 y 8 con el modelo 2 y calcula BLEU. ¿Mejora siempre al aumentar el ancho? ¿Qué pasa si no divides la log-probabilidad entre la longitud (revisa la longitud promedio de las traducciones)?
# 5. **El orden de las palabras.** Demuestra que si se permutan las columnas de $\mathbf{K}\T$ y las filas de $\mathbf{V}$ con la misma permutación, el contexto $\mathbf{c}_t$ no cambia. ¿Entonces de dónde sabe el modelo 3 en qué orden estaban las palabras de la fuente? (Pista: ¿qué calcula el codificador?) ¿Qué tendrían que agregar los *transformers*, que no tienen recurrentes?
# 6. **Al revés.** Entrena los traductores de inglés a español. ¿Qué pasa con la alineación de los adjetivos? ¿Y con «I'm» → «soy» o «estoy»? Busca oraciones en las que el modelo tenga que inventar el género gramatical (por ejemplo «I am tired» → «estoy cansado» o «cansada») y discute de dónde sale su elección.
