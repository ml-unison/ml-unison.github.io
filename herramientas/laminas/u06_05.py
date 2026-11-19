"""Datos de las láminas u06-05 (secuencias, recurrentes y atención).

Reproduce, con el mismo código y las mismas semillas, los cálculos de la libreta
unidades/06-redes-neuronales/ejemplos/u06-e07-secuencias-atencion.py: n-gramas,
RNN simple, LSTM y transformer de caracteres sobre el Quijote; BPTT en una RNN diminuta y
las compuertas de la LSTM por dentro. Tarda unos 5 minutos en CPU.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from _comun import r  # noqa: E402

RAIZ = Path(__file__).resolve().parents[2]
SEMILLA = 2011
T = 128
CONTEXTO_MIN = 64
B = 32
CALENTAMIENTO = 50
RECORTE = 1.0
TASA_RNN = 0.01      # tasa de la RNN simple (0.002: 4.72; 0.005: 4.30; 0.01: 4.17; 0.02 peor que 0.01 en toda la curva)


def datos() -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    dispositivo = torch.device("cpu")
    torch.manual_seed(SEMILLA)

    texto = (RAIZ / "datos" / "quijote.txt").read_text(encoding="utf-8")
    vocabulario = sorted(set(texto))
    V = len(vocabulario)
    a_indice = {c: i for i, c in enumerate(vocabulario)}
    ids = np.array([a_indice[c] for c in texto], dtype=np.int64)
    corte = int(0.9 * len(ids))
    ids_tr, ids_va = ids[:corte], ids[corte:]
    inicios_va = np.arange(0, len(ids_va) - T, CONTEXTO_MIN)
    objetivos_va = (inicios_va[:, None] + np.arange(CONTEXTO_MIN + 1, T + 1)).ravel()
    out: dict = {"n_caracteres": len(texto), "V": V, "n_tr": len(ids_tr), "n_va": len(ids_va),
                 "n_calificadas": len(objetivos_va)}

    def perplejidad(lp):
        return float(np.exp(-np.mean(lp)))

    # ===== n-gramas (sección 3 de la libreta)
    def codigos(s, k):
        c = np.zeros(len(s) - k + 1, dtype=np.int64)
        for j in range(k):
            c = c * V + s[j:len(s) - k + 1 + j]
        return c

    class NGramas:
        def __init__(self, n, alfa=1.0):
            self.n, self.alfa = n, alfa
            self.gramas, self.n_gramas = np.unique(codigos(ids_tr, n), return_counts=True)
            if n > 1:
                self.contextos, self.n_contextos = np.unique(codigos(ids_tr[:-1], n - 1), return_counts=True)

        @staticmethod
        def _contar(tabla, cuentas, claves):
            i = np.minimum(np.searchsorted(tabla, claves), len(tabla) - 1)
            return np.where(tabla[i] == claves, cuentas[i], 0)

        def log_prob(self, s, posiciones):
            g = codigos(s, self.n)[posiciones - self.n + 1]
            ng = self._contar(self.gramas, self.n_gramas, g)
            nc = self._contar(self.contextos, self.n_contextos, g // V) if self.n > 1 else len(ids_tr)
            return np.log((ng + self.alfa) / (nc + self.alfa * V))

    p_uni = (np.bincount(ids_tr, minlength=V) + 1) / (len(ids_tr) + V)
    pos_tr = np.arange(6, len(ids_tr))
    bigrama = NGramas(2, 1.0)
    ng = {"n": list(range(1, 8))}
    for alfa, k in [(1.0, "a1"), (0.01, "a001")]:
        tr_, va_, nunca, distintos = [], [], [], []
        for n in range(1, 8):
            m = NGramas(n, alfa)
            tr_.append(perplejidad(m.log_prob(ids_tr, pos_tr)))
            va_.append(perplejidad(m.log_prob(ids_va, objetivos_va)))
            nunca.append(100 * float(np.mean(NGramas._contar(m.gramas, m.n_gramas, codigos(ids_va, n)[objetivos_va - n + 1]) == 0)))
            distintos.append(len(m.gramas))
        ng[k] = {"tr": r(tr_, 2), "va": r(va_, 2)}
        ng["nunca"], ng["distintos"] = r(nunca, 1), distintos
    out["ngramas"] = ng
    mejor = NGramas(5, 0.01)
    pp_uni = perplejidad(np.log(p_uni[ids_va[objetivos_va]]))
    pp_bigrama = perplejidad(bigrama.log_prob(ids_va, objetivos_va))
    pp_ngrama = perplejidad(mejor.log_prob(ids_va, objetivos_va))

    # distribución del bigrama tras «q» y tras el espacio
    def siguiente(letra):
        pares = np.column_stack([np.full(V, a_indice[letra]), np.arange(V)]).ravel()
        p = np.exp(bigrama.log_prob(pares, np.arange(1, 2 * V, 2)))
        orden = np.argsort(p)[::-1][:12]
        return {"letras": [vocabulario[i] for i in orden], "p": r(p[orden], 4),
                "ppl": round(float(np.exp(-np.sum(p * np.log(p)))), 2)}
    out["siguiente"] = {"q": siguiente("q"), "espacio": siguiente(" ")}

    # ===== RNN: producto de jacobianas (sección 4)
    def norma_jacobiana_rnn(rho, m=256, pasos=100, semilla=SEMILLA):
        g = torch.Generator().manual_seed(semilla)
        Q, _ = torch.linalg.qr(torch.randn(m, m, generator=g))
        W = rho * Q
        entradas = 0.5 * torch.randn(pasos, m, generator=g)
        h, D = torch.zeros(m), []
        for t in range(pasos):
            h = torch.tanh(W @ h + entradas[t])
            D.append(1 - h ** 2)
        J, normas = torch.eye(m), [1.0]
        for s in range(pasos - 1, 0, -1):
            J = J @ (D[s][:, None] * W)
            normas.append((J.norm() / math.sqrt(m)).item())
        return np.array(normas)
    out["rnn"] = {str(rho): r(np.log10(norma_jacobiana_rnn(rho)), 3) for rho in (0.8, 1.0, 1.5, 3.0)}

    # ===== entrenamiento común (sección 5)
    datos_va = torch.from_numpy(ids_va).to(dispositivo)

    def lote(generador):
        i = torch.randint(0, len(ids_tr) - T - 1, (B,), generator=generador)
        v = torch.stack([torch.from_numpy(ids_tr[j:j + T + 1]) for j in i.tolist()]).to(dispositivo)
        return v[:, :-1], v[:, 1:]

    @torch.no_grad()
    def evaluar(modelo, ventanas=None):
        modelo.eval()
        inicios = inicios_va if ventanas is None else inicios_va[ventanas]
        total = 0.0
        for k in range(0, len(inicios), 128):
            v = torch.stack([datos_va[j:j + T + 1] for j in inicios[k:k + 128]])
            logits = modelo(v[:, :-1])[:, -CONTEXTO_MIN:]
            total += F.cross_entropy(logits.reshape(-1, V), v[:, -CONTEXTO_MIN:].reshape(-1), reduction="sum").item()
        modelo.train()
        return math.exp(total / (len(inicios) * CONTEXTO_MIN))

    def entrenar(modelo, pasos, tasa, cada=100):
        opt = torch.optim.AdamW(modelo.parameters(), lr=tasa, weight_decay=0.01)
        calendario = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda t: min(1.0, (t + 1) / CALENTAMIENTO) * 0.5 * (1 + math.cos(math.pi * t / pasos)))
        generador = torch.Generator().manual_seed(SEMILLA)
        muestra_va = np.arange(0, len(inicios_va), 8)
        historia, normas = [], []
        for paso in range(1, pasos + 1):
            x, y = lote(generador)
            perdida = F.cross_entropy(modelo(x).reshape(-1, V), y.reshape(-1))
            opt.zero_grad()
            perdida.backward()
            normas.append(nn.utils.clip_grad_norm_(modelo.parameters(), RECORTE).item())
            opt.step()
            calendario.step()
            if paso % cada == 0 or paso == pasos:
                historia.append([paso, math.exp(perdida.item()), evaluar(modelo, muestra_va)])
        return np.array(historia), np.array(normas)

    class LSTMLenguaje(nn.Module):
        def __init__(self, V, d=64, m=256):
            super().__init__()
            self.encaje = nn.Embedding(V, d)
            self.lstm = nn.LSTM(d, m, batch_first=True)
            self.salida = nn.Linear(m, V)

        def forward(self, x):
            h, _ = self.lstm(self.encaje(x))
            return self.salida(h)

    torch.manual_seed(SEMILLA)
    lstm = LSTMLenguaje(V).to(dispositivo)
    lstm_inicial = LSTMLenguaje(V).to(dispositivo)
    lstm_inicial.load_state_dict(lstm.state_dict())
    historia_lstm, normas_lstm = entrenar(lstm, 1200, tasa=0.02)
    pp_lstm = evaluar(lstm)

    def gradiente_por_distancia(modelo, n_ventanas=64):
        modelo.eval()
        v = torch.stack([datos_va[j:j + T + 1] for j in inicios_va[:n_ventanas]])
        e = modelo.encaje(v[:, :-1]).detach().requires_grad_(True)
        if isinstance(modelo, LSTMLenguaje):
            logits = modelo.salida(modelo.lstm(e)[0])
        else:
            logits = modelo.desde_encajes(e)
        F.cross_entropy(logits[:, -1], v[:, -1], reduction="sum").backward()
        modelo.train()
        return e.grad.norm(dim=-1).mean(0).flip(0).cpu().numpy() / n_ventanas

    def log_relativa(g):
        rel = g / g[0]
        return [None if x <= 0 else round(float(np.log10(x)), 3) for x in rel]

    g_ini, g_ent = gradiente_por_distancia(lstm_inicial), gradiente_por_distancia(lstm)

    # ===== RNN simple entrenada (sección 4): mismo entrenamiento y pasos que la LSTM
    class RNNLenguaje(nn.Module):
        def __init__(self, V, d=64, m=256):
            super().__init__()
            self.encaje = nn.Embedding(V, d)
            self.rnn = nn.RNN(d, m, nonlinearity="tanh", batch_first=True)
            self.salida = nn.Linear(m, V)

        def desde_encajes(self, e):
            h, _ = self.rnn(e)
            return self.salida(h)

        def forward(self, x):
            return self.desde_encajes(self.encaje(x))

    torch.manual_seed(SEMILLA)
    rnn = RNNLenguaje(V).to(dispositivo)
    historia_rnn, _ = entrenar(rnn, 1200, tasa=TASA_RNN)
    pp_rnn = evaluar(rnn)
    g_rnn = gradiente_por_distancia(rnn)
    n_param = lambda m: sum(p.numel() for p in m.parameters())
    out["rnn_simple"] = {"param": n_param(rnn), "ppl": round(pp_rnn, 2), "tasa": TASA_RNN,
                         "curva": {"paso": historia_rnn[:, 0].astype(int).tolist(), "va": r(historia_rnn[:, 2], 3)},
                         "gradiente": log_relativa(g_rnn)}
    out["comparacion_rnn"] = [
        {"modelo": "uniforme", "param": 0, "ppl": float(V)},
        {"modelo": "unigrama", "param": V, "ppl": round(pp_uni, 2)},
        {"modelo": "bigrama (Laplace)", "param": V * V, "ppl": round(pp_bigrama, 2)},
        {"modelo": "5-grama (α = 0.01)", "param": len(mejor.gramas), "ppl": round(pp_ngrama, 2)},
        {"modelo": "RNN simple", "param": n_param(rnn), "ppl": round(pp_rnn, 2)},
        {"modelo": "LSTM", "param": n_param(lstm), "ppl": round(pp_lstm, 2)},
    ]

    # ===== BPTT a mano en una RNN diminuta (sección 4)
    out["rnn_juguete"] = rnn_juguete(torch, F)

    # ===== la LSTM por dentro (sección 5)
    out["lstm_dentro"] = lstm_dentro(torch, texto, corte, ids, ids_va, inicios_va, datos_va, lstm, lstm_inicial)

    # ===== escala √d_k (sección 6)
    gen = torch.Generator().manual_seed(SEMILLA)
    escala = {"dk": [4, 16, 64, 256, 1024], "max_sin": [], "max_con": [], "jac_sin": [], "jac_con": [], "de_sin": []}
    for dk in escala["dk"]:
        q = torch.randn(2000, 1, dk, generator=gen)
        k = torch.randn(2000, 64, dk, generator=gen)
        puntajes = (q * k).sum(-1)
        for esc, suf in [(1.0, "sin"), (math.sqrt(dk), "con")]:
            p = torch.softmax(puntajes / esc, -1)
            jac = torch.diag_embed(p) - p[:, :, None] * p[:, None, :]
            escala[f"max_{suf}"].append(round(p.max(-1).values.mean().item(), 3))
            escala[f"jac_{suf}"].append(round(jac.norm(dim=(1, 2)).mean().item(), 3))
            if suf == "sin":
                escala["de_sin"].append(round(puntajes.std().item(), 2))
    out["escala"] = escala

    # ===== transformer (sección 7)
    class AutoatencionCausal(nn.Module):
        def __init__(self, d, cabezas):
            super().__init__()
            self.cabezas, self.dk = cabezas, d // cabezas
            self.qkv = nn.Linear(d, 3 * d)
            self.proyeccion = nn.Linear(d, d)
            self.guardar_pesos, self.pesos = False, None

        def forward(self, x):
            B_, T_, d = x.shape
            q, k, v = self.qkv(x).split(d, dim=-1)
            q, k, v = (z.view(B_, T_, self.cabezas, self.dk).transpose(1, 2) for z in (q, k, v))
            puntajes = q @ k.transpose(-2, -1) / math.sqrt(self.dk)
            futuro = torch.triu(torch.ones(T_, T_, dtype=torch.bool, device=x.device), diagonal=1)
            alfa = puntajes.masked_fill(futuro, float("-inf")).softmax(dim=-1)
            if self.guardar_pesos:
                self.pesos = alfa.detach()
            y = (alfa @ v).transpose(1, 2).reshape(B_, T_, d)
            return self.proyeccion(y)

    class BloqueTransformer(nn.Module):
        def __init__(self, d, cabezas):
            super().__init__()
            self.norma1, self.norma2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.atencion = AutoatencionCausal(d, cabezas)
            self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

        def forward(self, x):
            x = x + self.atencion(self.norma1(x))
            return x + self.mlp(self.norma2(x))

    class TransformerLenguaje(nn.Module):
        def __init__(self, V, d=128, cabezas=4, bloques=2, contexto=T):
            super().__init__()
            self.encaje = nn.Embedding(V, d)
            self.posicion = nn.Embedding(contexto, d)
            self.bloques = nn.ModuleList([BloqueTransformer(d, cabezas) for _ in range(bloques)])
            self.norma = nn.LayerNorm(d)
            self.salida = nn.Linear(d, V)

        def desde_encajes(self, e):
            x = e + self.posicion(torch.arange(e.shape[1], device=e.device))
            for bloque in self.bloques:
                x = bloque(x)
            return self.salida(self.norma(x))

        def forward(self, x):
            return self.desde_encajes(self.encaje(x))

    torch.manual_seed(SEMILLA)
    transformer = TransformerLenguaje(V).to(dispositivo)
    historia_tf, _ = entrenar(transformer, 1500, tasa=0.008)
    pp_tf = evaluar(transformer)
    g_tf = gradiente_por_distancia(transformer)

    n_param = lambda m: sum(p.numel() for p in m.parameters())
    out["comparacion"] = [
        {"modelo": "uniforme", "param": 0, "ppl": float(V)},
        {"modelo": "unigrama", "param": V, "ppl": round(pp_uni, 2)},
        {"modelo": "bigrama (Laplace)", "param": V * V, "ppl": round(pp_bigrama, 2)},
        {"modelo": "5-grama (α = 0.01)", "param": len(mejor.gramas), "ppl": round(pp_ngrama, 2)},
        {"modelo": "LSTM", "param": n_param(lstm), "ppl": round(pp_lstm, 2)},
        {"modelo": "transformer", "param": n_param(transformer), "ppl": round(pp_tf, 2)},
    ]
    out["curvas"] = {"lstm": {"paso": historia_lstm[:, 0].astype(int).tolist(), "va": r(historia_lstm[:, 2], 3)},
                     "tf": {"paso": historia_tf[:, 0].astype(int).tolist(), "va": r(historia_tf[:, 2], 3)},
                     "bigrama": round(pp_bigrama, 2), "ngrama": round(pp_ngrama, 2)}
    out["recorte"] = {"normas": r(normas_lstm, 3), "recortados": int(np.sum(normas_lstm > RECORTE)),
                      "mediana": round(float(np.median(normas_lstm)), 2), "maxima": round(float(normas_lstm.max()), 2),
                      "paso_max": int(normas_lstm.argmax() + 1)}
    out["gradiente"] = {"lstm_ini": log_relativa(g_ini), "lstm": log_relativa(g_ent), "tf": log_relativa(g_tf)}

    # ===== generación con temperatura (sección 9)
    @torch.no_grad()
    def generar(modelo, inicio, n=300, temperatura=1.0, semilla=SEMILLA):
        modelo.eval()
        g = torch.Generator(device=dispositivo).manual_seed(semilla)
        x = torch.tensor([a_indice[c] for c in inicio], device=dispositivo)
        for _ in range(n):
            logits = modelo(x[-T:][None])[0, -1]
            p = torch.softmax(logits / temperatura, dim=-1)
            x = torch.cat([x, torch.multinomial(p, 1, generator=g)])
        modelo.train()
        return "".join(vocabulario[i] for i in x.tolist())

    INICIO = "—Sancho amigo —dijo don Quijote—,"
    out["generados"] = {"inicio": INICIO, "textos": {str(t): generar(transformer, INICIO, temperatura=t) for t in (0.5, 0.8, 1.2)}}

    # ===== sorpresa por letra (sección 9)
    FRASE = "Hay mucho que decir en eso —dijo Sancho—. Durmamos, por ahora, entrambos"
    i0 = texto.index(FRASE, corte)
    ventana = torch.from_numpy(ids[i0 + len(FRASE) - T - 1:i0 + len(FRASE)]).to(dispositivo)   # la frase son las últimas letras
    with torch.no_grad():
        transformer.eval()
        lp = torch.log_softmax(transformer(ventana[None, :-1])[0], -1)
        transformer.train()
    sorpresa = -(lp[torch.arange(T), ventana[1:]] / math.log(2)).cpu().numpy()[-len(FRASE):]
    out["sorpresa"] = {"frase": FRASE, "bits": r(sorpresa, 2)}

    # ===== pesos de atención (sección 10)
    @torch.no_grad()
    def pesos_atencion(modelo, x):
        for bloque in modelo.bloques:
            bloque.atencion.guardar_pesos = True
        modelo.eval()
        modelo(x)
        modelo.train()
        for bloque in modelo.bloques:
            bloque.atencion.guardar_pesos = False
        return torch.stack([b.atencion.pesos for b in modelo.bloques], dim=1).cpu().numpy()

    pesos = pesos_atencion(transformer, ventana[None, 1:])[0]
    L = 40
    ultimas = "".join(vocabulario[i] for i in ventana[1:].tolist()[-L:])
    out["atencion"] = {"letras": ultimas, "pesos": [[r(pesos[b, h, -L:, -L:], 3) for h in range(4)] for b in range(2)]}

    v = torch.stack([datos_va[j:j + T] for j in inicios_va[:64]])
    P = pesos_atencion(transformer, v)[..., -CONTEXTO_MIN:, :]
    filas_t = np.arange(T - CONTEXTO_MIN, T)
    distancia = np.clip(filas_t[:, None] - np.arange(T)[None, :], 0, None)
    x = v.cpu().numpy()
    separador = np.isin(x, [a_indice[" "], a_indice["\n"]])
    tras_separador = np.zeros_like(separador)
    tras_separador[:, 1:] = separador[:, :-1]
    inicio_palabra = np.maximum.accumulate(np.where(tras_separador, np.arange(T), 0), axis=1)[:, filas_t]
    es_salto = (x == a_indice["\n"])[:, None, :]
    perfil = []
    for b in range(2):
        for h in range(4):
            A = P[:, b, h]
            atras = lambda k: round(float(A[:, np.arange(CONTEXTO_MIN), filas_t - k].mean()), 2)
            perfil.append({"bloque": b + 1, "cabeza": h + 1, "t1": atras(1), "t2": atras(2), "t3": atras(3),
                           "inicio": round(float(np.take_along_axis(A, inicio_palabra[..., None], -1).mean()), 2),
                           "saltos": round(float((A * es_salto).sum(-1).mean()), 2),
                           "distancia": round(float((A * distancia).sum(-1).mean()), 1)})
    out["perfil"] = perfil
    out["frac_saltos"] = round(float(np.mean(ids_va == a_indice["\n"])), 3)
    return out


def rnn_juguete(torch, F) -> dict:
    """BPTT a mano en la RNN diminuta de la libreta (sección 4), verificada con autograd."""
    letras = ["a", "c", "s"]
    palabra = "casa"
    W = torch.tensor([[0.5, -1.0], [1.0, 0.5]])
    U = torch.tensor([[1.0, -1.0, 0.0], [0.0, 1.0, -1.0]])
    A = torch.tensor([[1.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    entradas = [letras.index(c) for c in palabra[:-1]]
    objetivos = [letras.index(c) for c in palabra[1:]]
    Tj = len(entradas)
    W_paso = [W.clone().requires_grad_(True) for _ in range(Tj)]
    U_paso = [U.clone().requires_grad_(True) for _ in range(Tj)]
    h, hs, ps, ls = torch.zeros(2), [], [], []
    for t in range(Tj):
        e = F.one_hot(torch.tensor(entradas[t]), 3).float()
        h = torch.tanh(W_paso[t] @ h + U_paso[t] @ e)
        h.retain_grad()
        p = torch.softmax(A @ h, dim=0)
        hs.append(h); ps.append(p); ls.append(-torch.log(p[objetivos[t]]))
    L = sum(ls) / Tj
    L.backward()
    with torch.no_grad():
        propia, sig, dh, delta = [None] * Tj, [None] * Tj, [None] * Tj, [None] * Tj
        for t in reversed(range(Tj)):
            y = F.one_hot(torch.tensor(objetivos[t]), 3).float()
            propia[t] = A.T @ (ps[t] - y) / Tj
            sig[t] = W.T @ delta[t + 1] if t + 1 < Tj else torch.zeros(2)
            dh[t] = propia[t] + sig[t]
            delta[t] = (1 - hs[t] ** 2) * dh[t]
        h_ant = [torch.zeros(2)] + [v.detach() for v in hs[:-1]]
        cW = [torch.outer(delta[t], h_ant[t]) for t in range(Tj)]
        cU = [torch.outer(delta[t], F.one_hot(torch.tensor(entradas[t]), 3).float()) for t in range(Tj)]
    dif = max([(dh[t] - hs[t].grad).abs().max().item() for t in range(Tj)]
              + [(cW[t] - W_paso[t].grad).abs().max().item() for t in range(Tj)]
              + [(cU[t] - U_paso[t].grad).abs().max().item() for t in range(Tj)])
    assert dif < 1e-6, dif

    def q(v, d=4):
        return (np.round(v.detach().double().numpy(), d) + 0.0).tolist()

    return {"letras": letras, "palabra": palabra, "W": q(W, 1), "U": q(U, 1), "A": q(A, 1),
            "b_h": [0.0, 0.0], "b_y": [0.0, 0.0, 0.0],
            "entradas": list(palabra[:-1]), "objetivos": list(palabra[1:]),
            "h": [q(v, 3) for v in hs], "p": [q(v, 3) for v in ps], "l": [round(v.item(), 3) for v in ls],
            "L": round(L.item(), 3),
            "dL_dh": {"propia": [q(v) for v in propia], "siguiente": [q(v) for v in sig], "total": [q(v) for v in dh]},
            "delta": [q(v) for v in delta],
            "contrib_W": [q(v) for v in cW], "dL_dW": q(sum(cW)),
            "contrib_U": [q(v) for v in cU], "dL_dU": q(sum(cU)),
            "dif_autograd": float(f"{dif:.1e}")}


FRASE_LSTM = ("negligencia.\n\n— Hay mucho que decir en eso —dijo Sancho—. Durmamos, por ahora, entrambos,\n"
              "y después, Dios dijo lo que será. Sepa vuestra merced que esto de azotarse")
N_VENTANAS_DENTRO = 400


def propiedades_texto(s: str) -> dict:
    """Propiedades de cada posición de la cadena s (calculadas mirando solo hacia atrás)."""
    n = len(s)
    prop = {k: np.zeros(n) for k in ["posición en la línea", "dentro de un inciso", "hablando",
                                     "dentro de una palabra", "inicio de palabra", "posición en la palabra"]}
    columna = rayas = en_palabra = 0
    for k, ch in enumerate(s):
        if ch == "\n" and k > 0 and s[k - 1] == "\n":
            rayas = 0
        columna = 0 if ch == "\n" else columna + 1
        rayas += ch == "—"
        en_palabra = en_palabra + 1 if ch.isalpha() else 0
        prop["posición en la línea"][k] = columna
        prop["dentro de un inciso"][k] = rayas >= 2 and rayas % 2 == 0
        prop["hablando"][k] = rayas % 2 == 1
        prop["dentro de una palabra"][k] = en_palabra > 0
        prop["inicio de palabra"][k] = en_palabra == 1
        prop["posición en la palabra"][k] = en_palabra
    return prop


def lstm_dentro(torch, texto, corte, ids, ids_va, inicios_va, datos_va, lstm, lstm_inicial) -> dict:
    """Compuertas de la LSTM recalculadas a mano: unidades interpretables y compuerta de olvido (sección 5)."""

    @torch.no_grad()
    def lstm_a_mano(modelo, x):
        capa = modelo.lstm
        m = capa.hidden_size
        U_todas, W_todas = capa.weight_ih_l0, capa.weight_hh_l0     # renglones: entrada, olvido, candidato, salida
        b_todas = capa.bias_ih_l0 + capa.bias_hh_l0
        e = modelo.encaje(x)
        h = torch.zeros(x.shape[0], m)
        c = torch.zeros(x.shape[0], m)
        pasos = {k: [] for k in ["f", "i", "o", "c̃", "c", "h"]}
        for t in range(x.shape[1]):
            z_i, z_f, z_c, z_o = (e[:, t] @ U_todas.T + h @ W_todas.T + b_todas).split(m, dim=-1)
            f, i, o, c_tilde = torch.sigmoid(z_f), torch.sigmoid(z_i), torch.sigmoid(z_o), torch.tanh(z_c)
            c = f * c + i * c_tilde
            h = o * torch.tanh(c)
            for k, valor in zip(pasos, (f, i, o, c_tilde, c, h)):
                pasos[k].append(valor)
        return {k: torch.stack(v, dim=1).cpu().numpy() for k, v in pasos.items()}

    # verificación contra nn.LSTM
    x = torch.stack([datos_va[j:j + T] for j in inicios_va[:8]])
    a_mano = lstm_a_mano(lstm, x)
    with torch.no_grad():
        h_pt, (_, c_pt) = lstm.lstm(lstm.encaje(x))
    dif = max(float(np.abs(a_mano["h"] - h_pt.numpy()).max()), float(np.abs(a_mano["c"][:, -1] - c_pt[0].numpy()).max()))
    assert dif < 1e-3, dif

    ventanas = inicios_va[:N_VENTANAS_DENTRO]
    G_ent = lstm_a_mano(lstm, torch.stack([datos_va[j:j + T] for j in ventanas]))
    G_ini = lstm_a_mano(lstm_inicial, torch.stack([datos_va[j:j + T] for j in ventanas]))
    posiciones = (ventanas[:, None] + np.arange(T - CONTEXTO_MIN, T)).ravel()

    def calificadas(G, k):
        return G[k][:, -CONTEXTO_MIN:].reshape(-1, G[k].shape[-1])

    def correlaciones(Z, a):
        Z, a = Z - Z.mean(0), a - a.mean()
        return (Z * a[:, None]).sum(0) / np.sqrt((Z ** 2).sum(0) * (a ** 2).sum())

    propiedades = propiedades_texto(texto[corte:])
    tabla = []
    mejor = {}
    for nombre, a in propiedades.items():
        for parte in ["c", "f"]:
            rr = correlaciones(calificadas(G_ent, parte), a[posiciones])
            j = int(np.nanargmax(np.abs(rr)))
            mejor[(nombre, parte)] = (j, float(rr[j]))
            tabla.append({"que": nombre, "parte": parte, "indice": j, "corr": round(float(rr[j]), 3),
                          "segunda": round(float(np.sort(np.abs(rr))[-2]), 3)})

    i0 = texto.index(FRASE_LSTM, corte)
    G_frase = lstm_a_mano(lstm, torch.from_numpy(ids[i0 - CONTEXTO_MIN:i0 + len(FRASE_LSTM)])[None])
    G_frase = {k: v[0, -len(FRASE_LSTM):] for k, v in G_frase.items()}
    unidades = []
    for nombre, parte in [("posición en la línea", "c"), ("dentro de un inciso", "c"), ("posición en la palabra", "c"),
                          ("inicio de palabra", "f")]:
        j, corr = mejor[(nombre, parte)]
        unidades.append({"indice": j, "que": nombre, "parte": parte, "corr": round(corr, 3),
                         "p2_p98": r(np.percentile(calificadas(G_ent, parte)[:, j], [2, 98]), 3),
                         **{k: r(G_frase[k][:, j], 3) for k in ["f", "i", "o", "c", "h"]}})

    f_ini = calificadas(G_ini, "f").mean(0)
    f_ent = calificadas(G_ent, "f").mean(0)
    bordes = np.linspace(0, 1, 21)
    return {"frase": FRASE_LSTM, "inicio_contexto": CONTEXTO_MIN, "n_posiciones": len(posiciones), "dif_nn_lstm": float(f"{dif:.1e}"),
            "unidades": unidades, "tabla": tabla,
            "hist_olvido": {"bordes": r(bordes, 2), "ini": np.histogram(f_ini, bordes)[0].tolist(),
                            "ent": np.histogram(f_ent, bordes)[0].tolist()},
            "n_f09": {"ini": int(np.sum(f_ini > 0.9)), "ent": int(np.sum(f_ent > 0.9))},
            "f_medio": {"ini": r(f_ini, 3), "ent": r(f_ent, 3)},
            "rango_ini": [round(float(f_ini.min()), 3), round(float(f_ini.max()), 3)],
            "mediana_ent": round(float(np.median(f_ent)), 3)}


if __name__ == "__main__":
    import json

    d = datos()
    print(json.dumps({k: d[k] for k in ("comparacion", "perfil", "recorte")}, ensure_ascii=False)[:3000])
