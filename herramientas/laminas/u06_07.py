"""Datos de las láminas u06-07 (modelos de lenguaje grandes).

Un tokenizador BPE (Sennrich et al., 2016) entrenado con el 90 % inicial del Quijote, el mismo corte que
usa la libreta u06-e07 para entrenar sus modelos. Como en GPT-2, el texto se parte primero en palabras
con el espacio de adelante pegado («␣lugar»), y BPE nunca junta símbolos de palabras distintas.
Se guardan las primeras uniones, cómo queda partida cada frase de ejemplo después de 0, 10, 100, 1,000
y 5,000 uniones, y cuántas letras cubre en promedio cada token en el 10 % final (validación).
Tarda unos segundos.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
UNIONES = 5000
ETAPAS = [0, 10, 100, 1000, 5000]
FRASES = [
    "En un lugar de la Mancha, de cuyo nombre no quiero acordarme",
    "Tomé el ferrocarril de Hermosillo a Nogales.",
]
PALABRA = re.compile(r" ?\w+| ?[^\w\s]+|\s+")


def _entrenar(palabras: Counter) -> list[tuple[str, str]]:
    formas = [list(p) for p in palabras]
    frec = list(palabras.values())
    pares: Counter = Counter()
    donde: dict = defaultdict(set)
    for i, f in enumerate(formas):
        for a, b in zip(f, f[1:]):
            pares[a, b] += frec[i]
            donde[a, b].add(i)
    uniones = []
    for _ in range(UNIONES):
        (a, b), n = max(pares.items(), key=lambda kv: (kv[1], kv[0]))
        if n < 2:
            break
        uniones.append((a, b))
        for i in list(donde[a, b]):
            f = formas[i]
            for x, y in zip(f, f[1:]):
                pares[x, y] -= frec[i]
                if pares[x, y] <= 0:
                    del pares[x, y]
            nueva, j = [], 0
            while j < len(f):
                if j + 1 < len(f) and f[j] == a and f[j + 1] == b:
                    nueva.append(a + b); j += 2
                else:
                    nueva.append(f[j]); j += 1
            formas[i] = nueva
            for x, y in zip(nueva, nueva[1:]):
                pares[x, y] += frec[i]
                donde[x, y].add(i)
        donde.pop((a, b), None)
    return uniones


def _partir(palabra: str, rango: dict) -> list[str]:
    f = list(palabra)
    while len(f) > 1:
        r, j = min((rango.get((x, y), 1 << 30), j) for j, (x, y) in enumerate(zip(f, f[1:])))
        if r == 1 << 30:
            break
        f[j:j + 2] = [f[j] + f[j + 1]]
    return f


def datos() -> dict:
    texto = (RAIZ / "datos" / "quijote.txt").read_text(encoding="utf-8")
    corte = int(0.9 * len(texto))
    tr, va = texto[:corte], texto[corte:]
    pal_tr = Counter(PALABRA.findall(tr))
    pal_va = Counter(PALABRA.findall(va))
    uniones = _entrenar(pal_tr)
    letras = sorted(set(tr))

    # palabras como vocabulario: cuántas distintas y cuántas de validación nunca se vieron
    w_tr = Counter(w.lower() for w in re.findall(r"\w+", tr))
    w_va = re.findall(r"\w+", va.lower())
    nuevas = sum(1 for w in w_va if w not in w_tr)

    etapas = []
    for k in ETAPAS:
        rango = {u: i for i, u in enumerate(uniones[:k])}
        cache: dict = {}
        tokens_va = 0
        for p, n in pal_va.items():
            tokens_va += n * len(cache.setdefault(p, _partir(p, rango)))
        frases = [[t for p in PALABRA.findall(s) for t in _partir(p, rango)] for s in FRASES]
        etapas.append({"uniones": k, "vocabulario": len(letras) + k,
                       "letras_por_token": round(len(va) / tokens_va, 2), "frases": frases})

    return {
        "n_letras": len(letras),
        "primeras": ["".join(u) for u in uniones[:24]],
        "pares": [list(u) for u in uniones[:24]],
        "etapas": etapas,
        "palabras": {"distintas": len(w_tr), "va": len(w_va), "nuevas": nuevas,
                     "frac_nuevas": round(nuevas / len(w_va), 4),
                     "una_vez": sum(1 for c in w_tr.values() if c == 1)},
    }


if __name__ == "__main__":
    import json
    print(json.dumps(datos(), ensure_ascii=False, indent=1)[:4000])
