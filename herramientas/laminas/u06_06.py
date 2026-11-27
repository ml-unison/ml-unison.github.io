"""Datos de las láminas u06-06 (seq2seq, atención y transformers).

Para que las cifras de las láminas sean exactamente las de la libreta, este módulo ejecuta el código de
unidades/06-redes-neuronales/ejemplos/u06-e08-traductor-atencion.py (sin gráficas ni cuestionario) y toma
los resultados de su espacio de nombres: tres traductores español → inglés entrenados con pares de
Tatoeba (sin atención, atención aditiva y atención de producto punto escalado). Tarda lo mismo que la
libreta (unos 4 minutos en una CPU reciente).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _comun import r  # noqa: E402

RAIZ = Path(__file__).resolve().parents[2]
LIBRETA = RAIZ / "unidades" / "06-redes-neuronales" / "ejemplos" / "u06-e08-traductor-atencion.py"
CLAVES = {"sin atención": "sin", "aditiva": "aditiva", "producto punto": "producto"}


def _ejecutar_libreta() -> dict:
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib.pyplot as plt

    fuente = LIBRETA.read_text(encoding="utf-8").replace("rdp.quiz.mostrar(", "(lambda *a, **k: None)(")
    ns: dict = {"__name__": "libreta"}
    mostrar = plt.show
    plt.show = lambda *a, **k: plt.close("all")
    cwd = os.getcwd()
    os.chdir(LIBRETA.parent)              # para que rdp.datos encuentre la copia local de datos/
    try:
        exec(compile(fuente, str(LIBRETA), "exec"), ns)
    finally:
        plt.show = mostrar
        os.chdir(cwd)
    return ns


def datos() -> dict:
    L = _ejecutar_libreta()
    datos_, salidas, referencias = L["datos"], L["salidas"], L["referencias"]
    resumen, por_longitud = L["resumen"], L["por_longitud"]
    out: dict = {}

    # ---------- tamaños
    conteo = datos_.groupby("conjunto").agg(pares=("es", "size"), oraciones=("es", "nunique"))
    out["datos"] = {
        "pares_total": int(len(L["pares"])), "oraciones_es_total": int(L["pares"]["es"].nunique()),
        "pares_cubiertos": int(len(datos_)),
        "conjuntos": {k: {"pares": int(v["pares"]), "oraciones": int(v["oraciones"])} for k, v in conteo.iterrows()},
        "V_es": len(L["voc_es"]), "V_en": len(L["voc_en"]),
        "prueba_oraciones": len(referencias), "prueba_referencias": int(sum(map(len, referencias))),
        "mediana_tokens_es": float(L["largo_es"].median()),
        "epocas": L["EPOCAS"], "lote": L["TAM_LOTE"], "d_encaje": L["D_ENCAJE"], "M": L["M"],
    }

    # ---------- modelos: parámetros, pérdida y BLEU
    out["modelos"] = [{"modelo": k, "clave": CLAVES[k], "param": int(f["parámetros"]),
                       "param_atencion": int(f["parámetros de la atención"]),
                       "perdida_val": round(float(f["pérdida de validación"]), 3), "bleu": round(float(f["BLEU"]), 1)}
                      for k, f in resumen.iterrows()]

    # ---------- BLEU por longitud de la fuente
    out["longitud"] = {"grupos": list(por_longitud.index), "cortes": [list(c) for c in L["CORTES"]],
                       "oraciones": [int(n) for n in por_longitud["oraciones"]],
                       **{CLAVES[k]: r(por_longitud[k], 1) for k in salidas}}

    # ---------- curvas de validación (entropía cruzada por palabra)
    out["curvas"] = {"epoca": r(L["historia_1"].index, 2),
                     **{CLAVES[k]: r(h["validación"], 3) for k, h in L["historias"].items()}}

    # ---------- traducciones de ejemplo
    prueba, largo = L["prueba"], L["largo_prueba"]
    out["ejemplos"] = [{"fuente": prueba.index[i], "tokens": int(largo[i]),
                        "referencia": " ".join(referencias[i][0]),
                        **{CLAVES[k]: " ".join(s[i]) for k, s in salidas.items()}} for i in L["muestra"]]

    # ---------- matrices de alineación
    alineaciones = []
    for oracion in L["EJEMPLOS"]:
        fila = {"oracion": oracion}
        for k, modelo in [("aditiva", L["aditiva"]), ("producto", L["producto"])]:
            fuente, destino, A = L["alineacion"](modelo, oracion)
            fila[k] = {"fuente": fuente, "destino": destino, "alfa": r(A, 3)}
        fila["sin"] = " ".join(L["traducir"](L["sin_atencion"], [L["tokenizar"](oracion)])[0])
        alineaciones.append(fila)
    out["alineacion"] = alineaciones

    # ---------- un paso de la atención (lámina paso a paso)
    paso = {"oracion": L["EJEMPLOS"][0], "palabra": L["PALABRA_PASO"]}
    for k, modelo in [("aditiva", L["aditiva"]), ("producto", L["producto"])]:
        tokens, t, e, a = L["un_paso"](modelo, L["EJEMPLOS"][0], L["PALABRA_PASO"])
        paso["fuente"] = tokens
        paso[k] = {"t": int(t), "e": r(e, 3), "alfa": r(a, 3)}
    paso["d_k"] = L["producto"].atencion.d_k
    out["paso"] = paso
    return out


if __name__ == "__main__":
    import json

    d = datos()
    print(json.dumps({k: d[k] for k in ("datos", "modelos", "longitud")}, ensure_ascii=False))
