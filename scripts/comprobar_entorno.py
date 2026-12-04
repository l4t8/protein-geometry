"""Comprobación del entorno: número de Cα y distancias |P_{i+1} - P_i|.

Uso:  .venv/bin/python scripts/comprobar_entorno.py
"""

from pathlib import Path
import sys

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from proteina.io import cargar_ca  # noqa: E402

PROTEINAS = {"1MBN": "mioglobina", "1UBQ": "ubiquitina", "1EMA": "GFP"}
UMBRAL = 4.2  # Å; un enlace Cα–Cα trans mide ≈ 3,8 Å


def main():
    for pdb_id, nombre in PROTEINAS.items():
        P, residuos = cargar_ca(RAIZ / "data" / "pdb" / f"{pdb_id}.pdb")
        d = np.linalg.norm(np.diff(P, axis=0), axis=1)
        print(f"{pdb_id} ({nombre}): {len(P)} Cα  "
              f"(residuos {residuos[0].numero}–{residuos[-1].numero}), "
              f"|P_(i+1) − P_i| = {d.mean():.3f} ± {d.std(ddof=1):.3f} Å  "
              f"[mín {d.min():.2f}, máx {d.max():.2f}]")
        for i in np.flatnonzero(d > UMBRAL):
            a, b = residuos[i], residuos[i + 1]
            faltan = b.numero - a.numero - 1
            motivo = (f"faltan {faltan} residuo(s)" if faltan > 0
                      else "residuos consecutivos: revisar")
            print(f"   AVISO salto en i={i} → i+1={i + 1}: "
                  f"{a.nombre}{a.numero} → {b.nombre}{b.numero}, "
                  f"{d[i]:.2f} Å ({motivo})")


if __name__ == "__main__":
    main()
