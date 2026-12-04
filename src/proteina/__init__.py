"""Geometría de la cadena de Cα de proteínas."""

from .curva import CurvaSpline, interpolar_proteina, suavizar_proteina
from .io import Residuo, cargar_ca, estructura_secundaria_oficial

__all__ = [
    "CurvaSpline",
    "Residuo",
    "cargar_ca",
    "estructura_secundaria_oficial",
    "interpolar_proteina",
    "suavizar_proteina",
]
