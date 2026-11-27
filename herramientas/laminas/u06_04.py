"""Láminas de la Unidad 6, tema 4: transferencia y detección de objetos.

Para que las cifras de las láminas sean exactamente las de la libreta, este módulo
**ejecuta la libreta** `u06-e04-transferencia.py` (el mismo código, las mismas
semillas, sin el modo rápido) y toma de ella los resultados. Tarda lo mismo que la
libreta: de 10 a 20 minutos en CPU (más la parte de detección). Si cambias nombres de variables en la libreta,
actualiza este módulo.

La parte de detección de objetos la calcula `_u06_04_deteccion.py` (si existe) y se
guarda en la clave "deteccion".
"""

from __future__ import annotations

import base64
import io
import os
import runpy
from pathlib import Path

import numpy as np

from _comun import r

LIBRETA = Path(__file__).resolve().parents[2] / "unidades/06-redes-neuronales/ejemplos/u06-e04-transferencia.py"


def _png(t, colores: int | None = None) -> str:
    """Tensor (3, H, W) en [0, 1] → PNG en base64 (data URI). Con `colores`, PNG de paleta (más chico)."""
    from PIL import Image

    a = (np.clip(t.permute(1, 2, 0).numpy(), 0, 1) * 255).round().astype(np.uint8)
    im = Image.fromarray(a)
    if colores:
        im = im.quantize(colors=colores, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _webp(t, calidad: int = 82) -> str:
    """Tensor (3, H, W) en [0, 1] → WebP en base64 (data URI); para recortes de fotos, mucho más chico que PNG."""
    from PIL import Image

    a = (np.clip(t.permute(1, 2, 0).numpy(), 0, 1) * 255).round().astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="WEBP", quality=calidad, method=6)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode()


EXTRA_POR_CAPA = 12      # canales al azar que se agregan a los 4 elegidos a mano, para el explorador de la lámina
PIX_EXPLORADOR = 72      # pixeles de cada recorte en el mosaico grande del explorador


def _explorador(ns: dict) -> list:
    """Para el explorador de capas: 16 canales por capa (los 4 de la libreta y 12 al azar, fijos por la semilla),
    cada uno con sus 9 recortes que más lo activan y su imagen sintética (mismo procedimiento que la libreta)."""
    import torch
    import torch.nn.functional as F

    CAPAS, campo, vgg = ns["CAPAS"], ns["campo"], ns["vgg"]
    maximos, posiciones, fotos, parche = ns["maximos"], ns["posiciones"], ns["fotos"], ns["parche"]
    rng = np.random.default_rng(ns["SEMILLA"])
    capas = []
    for nombre, elegidos in ns["CANALES"].items():
        n_canales = vgg[CAPAS[nombre] - 1].out_channels
        resto = np.setdiff1d(np.arange(n_canales), elegidos)
        azar = sorted(int(c) for c in rng.choice(resto, EXTRA_POR_CAPA, replace=False))
        # imágenes sintéticas: las de los elegidos son las de la libreta; las de los nuevos, en una sola corrida
        maximas = list(ns["imagenes_max"][nombre]) + list(ns["imagen_maxima"](nombre, azar, ns["PASOS_MAX"], ns["TAM_MAX"]))
        canales = []
        for c, im in zip(list(elegidos) + azar, maximas):
            act = maximos[nombre][:, c]
            mejores = torch.argsort(act, descending=True)[:ns["TOP"]]
            ps = [parche(fotos[t], nombre, *posiciones[nombre][t, c].tolist()) for t in mejores]
            modo = "nearest" if ps[0].shape[1] < PIX_EXPLORADOR else "area"
            ps = [F.interpolate(p[None], size=PIX_EXPLORADOR, mode=modo)[0] for p in ps]
            canales.append({
                "canal": int(c), "elegido": c in elegidos,
                "parches": [_webp(p) for p in ps],
                "maxima": _webp(im),
                "act": round(float(act[mejores[0]]), 1),          # activación máxima en las fotos
                "apagado": bool(float(act.max()) <= 0),            # nunca se activa en las 400 fotos
            })
        capas.append({"nombre": nombre, "canales_total": n_canales, "campo": campo[CAPAS[nombre]],
                      "lado": min(campo[CAPAS[nombre]], ns["LADO_MAX"]), "canales": canales})
    return capas


def _ejecutar_libreta() -> dict:
    os.environ.pop("RDP_RAPIDO", None)
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mostrar = plt.show
    plt.show = lambda *a, **k: plt.close("all")
    try:
        return runpy.run_path(str(LIBRETA), run_name="__libreta__")
    finally:
        plt.show = mostrar


def datos() -> dict:
    ns = _ejecutar_libreta()
    out: dict = {}

    # --- qué aprende cada capa: parches que más activan y la imagen que maximiza cada canal
    capas, campo, CAPAS = [], ns["campo"], ns["CAPAS"]
    for nombre, canales in ns["CANALES"].items():
        rf = campo[CAPAS[nombre]]
        capas.append({
            "nombre": nombre,
            "campo": rf,                                  # campo receptivo teórico (pixeles)
            "lado": min(rf, ns["LADO_MAX"]),              # lado del parche recortado
            "canales": [{"canal": c, "parches": _png(m, 96), "maxima": _png(im, 96)}
                        for c, m, im in zip(canales, ns["mosaicos"][nombre], ns["imagenes_max"][nombre])],
        })
    out["capas"] = capas
    out["explorador"] = _explorador(ns)
    out["visualizacion"] = {
        "n_imagenes": ns["N_IMAGENES"], "lado_foto": ns["LADO"], "top": ns["TOP"],
        "pasos": ns["PASOS_MAX"], "tam": ns["TAM_MAX"], "clases": ns["CLASES_INET"],
    }

    # --- catálogo de modelos preentrenados de torchvision
    cat = ns["catalogo"].reset_index()
    out["catalogo"] = [{"modelo": f["modelo"], "pesos": f["pesos"], "params_M": f["parámetros (M)"],
                        "top1": f["exactitud top-1 en ImageNet (%)"], "gflops": f["GFLOPs por imagen"],
                        "mb": f["archivo (MB)"]} for f in cat.to_dict("records")]

    # --- EuroSAT: tres formas de transferir contra entrenar desde cero
    S_ent, ys_ent = ns["S_ent"], ns["ys_ent"]
    ks = list(ns["POR_CLASE"])
    serie = lambda d: [round(float(d[k]), 3) for k in ks]
    mc = ns["mc_sat"]
    out["eurosat"] = {
        "clases": ns["CLASES_SAT"],
        "imagenes": [[_png(S_ent[np.where(ys_ent == c)[0][f]]) for f in range(2)] for c in range(10)],
        "k": ks,
        "transfer": serie(ns["exact_transfer"]),     # (a) atributos congelados + logística
        "ultima": serie(ns["exact_ultima"]),         # (b) solo la última capa
        "fino": serie(ns["exact_fino"]),             # (c) ajuste fino
        "cero": serie(ns["exact_cero"]),             # (d) red pequeña desde cero
        "params_resnet": ns["contar"](ns["modelo"]) - (512 * 10 + 10) + (512 * 1000 + 1000),   # con su capa original
        "params_fc": 512 * 10 + 10,
        "params_cero": ns["contar"](ns["red_satelite"]()),
        "pasos": ns["PASOS"], "pasos_fc": ns["PASOS_FC"], "pasos_fino": ns["PASOS_FINO"],
        "segundos": {k: round(v) for k, v in ns["tiempos"].items()},
        "n_prueba": len(ns["ys_pru"]),
        "confusion": mc.astype(int).tolist(),        # ajuste fino con el mayor k
        "por_clase": r(mc.diagonal() / mc.sum(1), 3),
        "errores": [{"casos": int(f["casos"]), "verdadera": f["verdadera"], "predicha": f["predicha"]}
                    for f in ns["errores_comunes"].to_dict("records")],
    }

    # --- detección de objetos (otro módulo, si ya existe)
    try:
        from _u06_04_deteccion import datos as datos_deteccion
    except ImportError:
        pass
    else:
        out["deteccion"] = datos_deteccion()
    return out
