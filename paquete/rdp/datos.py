"""Acceso a los conjuntos de datos del curso (carpeta datos/ del repositorio)."""

from __future__ import annotations

import csv
import io
import os
import urllib.request
from pathlib import Path

import pandas as pd

REPO = "ml-unison/ml-unison.github.io"
#: Rama de la que se descargan los datos. Se puede cambiar con la variable RDP_RAMA.
RAMA = os.environ.get("RDP_RAMA", "main")

_LECTORES = {
    ".csv": pd.read_csv,
    # texto separado por tabuladores, sin comillas especiales (las comillas son parte del texto)
    ".tsv": lambda f, **kw: pd.read_csv(f, **({"sep": "\t", "quoting": csv.QUOTE_NONE, "keep_default_na": False} | kw)),
    ".txt": lambda f, **kw: pd.read_csv(f, **({"sep": ","} | kw)),
    ".xlsx": pd.read_excel,
    ".parquet": pd.read_parquet,
}


def url(archivo: str, rama: str | None = None) -> str:
    """URL 'raw' de un archivo de la carpeta datos/."""
    return f"https://raw.githubusercontent.com/{REPO}/{rama or RAMA}/datos/{archivo}"


def _local(archivo: str) -> Path | None:
    # RDP_DATOS permite indicar explícitamente una carpeta local de datos
    if os.environ.get("RDP_DATOS"):
        p = Path(os.environ["RDP_DATOS"]) / archivo
        if p.exists():
            return p
    for base in (Path.cwd(), *Path.cwd().parents):
        p = base / "datos" / archivo
        if p.exists():
            return p
    return None


def _lector(archivo: str):
    """Lector según la extensión; 'x.tsv.gz' se lee como 'x.tsv' comprimido con gzip."""
    sufijos = Path(archivo).suffixes
    if sufijos and sufijos[-1] == ".gz":
        lector = _LECTORES[sufijos[-2]]
        return lambda f, **kw: lector(f, **({"compression": "gzip"} | kw))
    return _LECTORES[sufijos[-1]]


def cargar(nombre: str, rama: str | None = None, **kwargs) -> pd.DataFrame:
    """Carga datos/<nombre> (con o sin extensión) como DataFrame.

    Si la libreta corre dentro de una copia del repositorio usa el archivo
    local; si no (Colab), lo descarga de GitHub. Acepta archivos comprimidos
    con gzip, como 'tatoeba_es_en.tsv.gz'.
    """
    candidatos = [nombre] if Path(nombre).suffix else [nombre + ext for ext in _LECTORES]
    for archivo in candidatos:
        lector = _lector(archivo)
        local = _local(archivo)
        if local is not None:
            return lector(local, **kwargs)
        try:
            with urllib.request.urlopen(url(archivo, rama), timeout=30) as r:
                return lector(io.BytesIO(r.read()), **kwargs)
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
    raise FileNotFoundError(f"No encuentro '{nombre}' en datos/ (rama {rama or RAMA}).")


def archivo(nombre: str, rama: str | None = None) -> Path:
    """Ruta local de datos/<nombre> (por ejemplo 'fotos/calle.jpg'), para archivos que no son tablas.

    Usa la copia del repositorio si existe; si no (Colab), la descarga una sola vez a
    ~/.cache/rdp-datos/<rama>/ y devuelve esa ruta.
    """
    local = _local(nombre)
    if local is not None:
        return local
    destino = Path.home() / ".cache" / "rdp-datos" / (rama or RAMA) / nombre
    if not destino.exists():
        destino.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url(nombre, rama), timeout=60) as r:
            destino.write_bytes(r.read())
    return destino


def texto(nombre: str, rama: str | None = None) -> str:
    """Lee datos/<nombre> (por ejemplo 'quijote.txt') como texto UTF-8."""
    archivo = nombre if Path(nombre).suffix else nombre + ".txt"
    local = _local(archivo)
    if local is not None:
        return local.read_text(encoding="utf-8")
    with urllib.request.urlopen(url(archivo, rama), timeout=60) as r:
        return r.read().decode("utf-8")
