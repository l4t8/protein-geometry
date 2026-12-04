from pathlib import Path

import numpy as np
import pytest

from proteina.io import cargar_ca, estructura_secundaria_oficial

PDB = Path(__file__).resolve().parents[1] / "data" / "pdb"
IDS = ["1MBN", "1UBQ", "1EMA"]


def residuos_de_la_cadena(ruta, cadena):
    """Cuenta independiente, leyendo el texto, en el primer modelo: residuos
    ATOM distintos con Cα, más los residuos modificados presentes, cada uno
    contado tantas veces como líneas MODRES tenga (el CRO de la GFP sustituye
    a 3 residuos y tiene 3 líneas MODRES)."""
    texto = ruta.read_text().splitlines()
    modres = [(l[16], l[12:15].strip(), l[18:23]) for l in texto if l.startswith("MODRES")]
    atom, het = set(), set()
    for l in texto:
        if l.startswith("ENDMDL"):
            break
        if l[21] != cadena:
            continue
        clave = l[22:27]  # número + código de inserción
        if l.startswith("ATOM") and l[12:16] == " CA ":
            atom.add(clave)
        elif l.startswith("HETATM"):
            het.add((cadena, l[17:20].strip(), clave))
    return len(atom) + sum(1 for m in modres if m in het)


@pytest.mark.parametrize("pdb_id", IDS)
def test_forma_y_numero_de_residuos(pdb_id):
    ruta = PDB / f"{pdb_id}.pdb"
    P, residuos = cargar_ca(ruta, "A")
    assert P.ndim == 2 and P.shape[1] == 3
    assert P.shape[0] == len(residuos) == residuos_de_la_cadena(ruta, "A")
    assert np.isfinite(P).all()


@pytest.mark.parametrize("pdb_id, n", [("1UBQ", 76), ("1MBN", 153)])
def test_valores_conocidos(pdb_id, n):
    P, _ = cargar_ca(PDB / f"{pdb_id}.pdb")
    assert P.shape == (n, 3)


def test_sin_agua_ni_ligandos():
    _, residuos = cargar_ca(PDB / "1MBN.pdb")
    nombres = {r.nombre for r in residuos}
    assert not nombres & {"HOH", "HEM", "OH"}


def test_residuos_modificados_se_conservan():
    _, residuos = cargar_ca(PDB / "1EMA.pdb")
    nombres = [r.nombre for r in residuos]
    assert nombres.count("MSE") == 4
    cro = [r.atomo for r in residuos if r.nombre == "CRO"]
    assert cro == ["CA1", "CA2", "CA3"]


def test_primera_conformacion_alternativa(tmp_path):
    # Cα con dos alternativas; la B tiene más ocupación pero debe ganar la A.
    pdb = (
        "ATOM      1  CA AGLY A   1       1.000   0.000   0.000  0.40 10.00           C\n"
        "ATOM      2  CA BGLY A   1       9.000   9.000   9.000  0.60 10.00           C\n"
        "ATOM      3  CA  ALA A   2       4.800   0.000   0.000  1.00 10.00           C\n"
        "HETATM    4  O   HOH A 101       0.000   5.000   0.000  1.00 10.00           O\n"
        "END\n"
    )
    ruta = tmp_path / "alt.pdb"
    ruta.write_text(pdb)
    P, residuos = cargar_ca(ruta)
    assert P.shape == (2, 3)
    np.testing.assert_allclose(P[0], [1.0, 0.0, 0.0])
    assert [r.numero for r in residuos] == [1, 2]


def test_estructura_secundaria_1ubq():
    ss = estructura_secundaria_oficial(PDB / "1UBQ.pdb")
    _, residuos = cargar_ca(PDB / "1UBQ.pdb")
    assert len(ss) == len(residuos)
    por_numero = dict(zip((r.numero for r in residuos), ss))
    assert all(por_numero[i] == "H" for i in range(23, 35))  # HELIX H1
    assert all(por_numero[i] == "E" for i in range(1, 8))    # SHEET 2
    assert por_numero[75] == "-"
    assert set(ss) <= {"H", "E", "-"}
