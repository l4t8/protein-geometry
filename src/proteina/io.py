"""Lectura de estructuras PDB. Solo lectura: aquí no hay geometría.

Convenciones
------------
* Se usa solo el primer modelo del archivo (relevante en estructuras de RMN).
* Si no se indica cadena, se toma la primera cadena del primer modelo.
* Conformaciones alternativas (altloc): se usa la primera que aparece en el
  archivo, no la de mayor ocupación (que es lo que haría Biopython por defecto).
* Se descartan el agua y los heteroátomos (ligandos, iones, hemo...), salvo
  los residuos modificados que forman parte de la cadena polipeptídica y que
  el archivo declara en registros MODRES (p. ej. MSE, selenometionina, o el
  cromóforo CRO de la GFP). Quitarlos dejaría huecos falsos en la cadena.
* Un residuo modificado puede fundir varios residuos en uno. El cromóforo CRO
  de la GFP une Thr65–Tyr66–Gly67 y no tiene átomo CA, sino CA1, CA2 y CA3
  (los tres Cα originales). En ese caso cada CAk es un punto de la cadena, con
  el mismo número de residuo (66) y `atomo` = 'CA1', 'CA2', 'CA3'.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import NamedTuple

import numpy as np
from Bio.PDB import PDBParser
from Bio.PDB.PDBExceptions import PDBConstructionWarning


class Residuo(NamedTuple):
    numero: int
    nombre: str
    insercion: str = ""  # código de inserción del PDB ('' si no tiene)
    atomo: str = "CA"    # 'CA', o 'CA1', 'CA2'... en residuos fusionados


def _modres(ruta: Path) -> set[tuple[str, str, int, str]]:
    """Residuos modificados del polímero: {(cadena, nombre, número, inserción)}."""
    mod = set()
    with open(ruta) as f:
        for linea in f:
            if linea.startswith("MODRES"):
                nombre = linea[12:15].strip()
                cadena = linea[16]
                numero = int(linea[18:22])
                ins = linea[22].strip()
                mod.add((cadena, nombre, numero, ins))
    return mod


def _leer_estructura(ruta: Path):
    parser = PDBParser(QUIET=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PDBConstructionWarning)
        return parser.get_structure(ruta.stem, str(ruta))


def _elegir_cadena(modelo, cadena: str | None):
    if cadena is None:
        return next(iter(modelo))
    if cadena not in modelo:
        disponibles = [c.id for c in modelo]
        raise KeyError(f"La cadena {cadena!r} no está; hay {disponibles}")
    return modelo[cadena]


def _primera_conformacion(entidad):
    """Para un residuo o átomo desordenado, la primera alternativa del archivo."""
    if entidad.is_disordered() == 2:  # DisorderedResidue / DisorderedAtom
        return entidad.disordered_get_list()[0]
    return entidad


def cargar_ca(ruta, cadena: str | None = None) -> tuple[np.ndarray, list[Residuo]]:
    """Coordenadas de los Cα de una cadena.

    Devuelve
    --------
    P : np.ndarray de forma (n, 3), en Å, en el orden del archivo.
    residuos : lista de n `Residuo(numero, nombre, insercion)`.
    """
    ruta = Path(ruta)
    estructura = _leer_estructura(ruta)
    modelo = next(iter(estructura))
    ch = _elegir_cadena(modelo, cadena)
    modificados = _modres(ruta)

    coords, residuos = [], []
    for res in ch:
        res = _primera_conformacion(res)
        hetflag, numero, ins = res.id
        ins = ins.strip()
        if hetflag == "W":
            continue
        if hetflag.startswith("H_") and (ch.id, res.get_resname(), numero, ins) not in modificados:
            continue
        if "CA" in res:
            nombres_ca = ["CA"]
        elif hetflag.startswith("H_"):  # residuo modificado fusionado (CRO...)
            nombres_ca = sorted((a.get_id() for a in res
                                 if re.fullmatch(r"CA\d+", a.get_id())),
                                key=lambda s: int(s[2:]))
        else:
            nombres_ca = []
        for nombre_ca in nombres_ca:
            ca = _primera_conformacion(res[nombre_ca])
            coords.append(ca.get_coord())
            residuos.append(Residuo(numero, res.get_resname(), ins, nombre_ca))

    return np.asarray(coords, dtype=float).reshape(-1, 3), residuos


def _rangos_ss(ruta: Path, cadena: str):
    """Rangos ((num, ins), (num, ins), tipo) de los registros HELIX y SHEET."""
    rangos = []
    with open(ruta) as f:
        for l in f:
            if l.startswith("HELIX "):
                if l[19] == cadena:
                    rangos.append(((int(l[21:25]), l[25].strip()),
                                   (int(l[33:37]), l[37].strip()), "H"))
            elif l.startswith("SHEET "):
                if l[21] == cadena:
                    rangos.append(((int(l[22:26]), l[26].strip()),
                                   (int(l[33:37]), l[37].strip()), "E"))
    return rangos


def estructura_secundaria_oficial(ruta, cadena: str | None = None) -> list[str]:
    """Estructura secundaria según los registros HELIX/SHEET del propio PDB.

    Devuelve una lista de 'H', 'E' o '-' alineada con los residuos de
    `cargar_ca(ruta, cadena)`. Todas las clases de HELIX (α, 3₁₀, π...) se
    marcan como 'H'.
    """
    ruta = Path(ruta)
    _, residuos = cargar_ca(ruta, cadena)
    if cadena is None:
        cadena = next(iter(next(iter(_leer_estructura(ruta))))).id

    primera, ultima = {}, {}
    for i, r in enumerate(residuos):
        primera.setdefault((r.numero, r.insercion), i)
        ultima[(r.numero, r.insercion)] = i
    ss = ["-"] * len(residuos)
    for ini, fin, tipo in _rangos_ss(ruta, cadena):
        if ini in primera and fin in ultima:
            indices = range(primera[ini], ultima[fin] + 1)
        else:  # algún extremo no tiene Cα resuelto: se compara por número
            indices = [i for i, r in enumerate(residuos) if ini[0] <= r.numero <= fin[0]]
        for i in indices:
            ss[i] = tipo
    return ss
