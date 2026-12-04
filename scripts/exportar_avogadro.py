"""Escenas en SDF para ver en Avogadro qué hacen κ, τ y el vector de Darboux.

Uso:
    .venv/bin/python scripts/exportar_avogadro.py [carpeta_salida]

Por defecto escribe en data/processed/avogadro/. Cada «átomo» es un punto
geométrico y su elemento solo sirve de color (leyenda en LEEME.md, que se
escribe junto a los .sdf). Los enlaces son explícitos: Avogadro no adivina nada.

Es un script de visualización: calcula el triedro y ω solo para dibujarlos y
no forma parte del paquete `proteina`.
Convención de signo: b' = -τ n (hélice α ⇒ τ > 0).
"""

import sys
from pathlib import Path

import numpy as np

from proteina import cargar_ca, interpolar_proteina

RAIZ = Path(__file__).resolve().parent.parent
PDB = RAIZ / "data" / "pdb"
POR_ENLACE = 10      # puntos de la spline dibujados por enlace Cα–Cα
FINO = 400           # puntos por enlace para buscar el pico de τ
DIST_PAR = 5.6       # Å: distancia máxima entre Cα emparejados de dos hebras


# ---------------------------------------------------------------- escena SDF
class Escena:
    def __init__(self):
        self.elementos, self.puntos, self.enlaces = [], [], []

    def atomo(self, elemento, p):
        self.elementos.append(elemento)
        self.puntos.append(np.asarray(p, dtype=float))
        return len(self.elementos) - 1

    def enlace(self, i, j):
        self.enlaces.append((i, j))

    def cadena(self, elemento, puntos):
        idx = [self.atomo(elemento, p) for p in puntos]
        for a, b in zip(idx, idx[1:]):
            self.enlace(a, b)
        return idx

    def segmento(self, elemento, origen, i_origen, vector):
        self.enlace(i_origen, self.atomo(elemento, origen + vector))

    def girar(self, R, centro):
        self.puntos = [R @ (p - centro) for p in self.puntos]

    def guardar(self, ruta, titulo):
        n, m = len(self.elementos), len(self.enlaces)
        assert n < 1000 and m < 1000, "V2000 admite como mucho 999 átomos y enlaces"
        lineas = [titulo, "  proteina-geometria", "",
                  f"{n:3d}{m:3d}  0  0  0  0  0  0  0  0999 V2000"]
        for e, p in zip(self.elementos, self.puntos):
            lineas.append(f"{p[0]:10.4f}{p[1]:10.4f}{p[2]:10.4f} {e:<3} 0  0  0  0  0  0  0  0  0  0  0  0")
        for i, j in self.enlaces:
            lineas.append(f"{i + 1:3d}{j + 1:3d}  1  0  0  0  0")
        lineas += ["M  END", "$$$$"]
        ruta.write_text("\n".join(lineas) + "\n")
        print(f"  -> {ruta}  ({n} puntos, {m} enlaces)")


# ------------------------------------------------------------ ayudas de curva
def cargar(pdb_id):
    P, residuos = cargar_ca(PDB / f"{pdb_id}.pdb")
    indice = {r.numero: k for k, r in enumerate(residuos) if r.atomo == "CA"}
    return P, indice, interpolar_proteina(P)


def triedro(curva, t):
    """t, n, b, κ, τ y ω = τ t + κ b en los parámetros t."""
    d1, d2 = curva(t, 1), curva(t, 2)
    T = d1 / np.linalg.norm(d1, axis=-1, keepdims=True)
    c = np.cross(d1, d2)
    B = c / np.linalg.norm(c, axis=-1, keepdims=True)
    N = np.cross(B, T)
    k, tau = curva.curvatura(t), curva.torsion(t)
    return T, N, B, k, tau, tau[..., None] * T + k[..., None] * B


def tramo(curva, i, j, por_enlace=POR_ENLACE):
    """Parámetros de la spline entre los nodos i y j (i < j)."""
    t = curva.nodos
    s = np.linspace(0.0, 1.0, por_enlace, endpoint=False)
    return np.append((t[i:j, None] + s * np.diff(t[i:j + 1])[:, None]).ravel(), t[j])


def dibujar_tramo(escena, P, curva, i, j, el_ca="C"):
    idx_ca = escena.cadena(el_ca, P[i:j + 1])
    escena.cadena("H", curva(tramo(curva, i, j)))
    return idx_ca


def picos_de_torsion(escena, curva, indice, numeros):
    """Por cada enlace, el punto de |τ| máxima (azufre) y ∫|τ| ds en el enlace."""
    print("  enlace     posición del pico  κ en el pico   |τ| máx   ∫|τ| ds")
    for a, b in zip(numeros, numeros[1:]):
        i, j = indice[a], indice[b]
        t = np.linspace(curva.nodos[i], curva.nodos[j], FINO)
        tau, k = curva.torsion(t), curva.curvatura(t)
        ds = np.linalg.norm(curva(t, 1), axis=-1)
        m = np.argmax(np.abs(tau))
        u = (t[m] - t[0]) / (t[-1] - t[0])
        escena.atomo("S", curva(t[m]))
        print(f"  {a:3d}–{b:<3d}   {u:6.2f} del enlace   {k[m]:8.3f}   {abs(tau[m]):8.2f}"
              f"   {np.trapezoid(np.abs(tau) * ds, t):6.2f}")


def emparejar(P, indice, hebra, otra, paralela):
    """Pares (i, j) de Cα de dos hebras con un registro único (i+j o j−i constante)."""
    candidatos = []
    for a in hebra:
        d = {b: np.linalg.norm(P[indice[a]] - P[indice[b]]) for b in otra}
        b = min(d, key=d.get)
        if d[b] < DIST_PAR:
            candidatos.append(b - a if paralela else a + b)
    c = max(set(candidatos), key=candidatos.count)
    pares = [(a, c + a if paralela else c - a) for a in hebra]
    return [(a, b) for a, b in pares if b in otra]


# ------------------------------------------------------------------- escenas
def lamina_beta(salida):
    print("\n1UBQ: hebras β1 (1–7), β2 (10–17) y β5 (64–72)")
    P, indice, curva = cargar("1UBQ")
    e = Escena()
    atomo_de = {}                            # número de residuo → índice en la escena
    for a, b in [(1, 17), (64, 72)]:
        i, j = indice[a], indice[b]
        idx = dibujar_tramo(e, P, curva, i, j)
        atomo_de.update(zip(range(a, b + 1), idx))
        _, N, *_ = triedro(curva, curva.nodos[i:j + 1])
        for k, ica in enumerate(idx):        # normal en cada Cα (oxígeno, 1,5 Å)
            e.segmento("O", P[i + k], ica, 1.5 * N[k])
    print(" β1–giro–β2:")
    picos_de_torsion(e, curva, indice, list(range(1, 18)))
    print(" β5:")
    picos_de_torsion(e, curva, indice, list(range(64, 73)))
    for otra, paralela in [(range(10, 18), False), (range(64, 73), True)]:
        for a, b in emparejar(P, indice, range(1, 8), list(otra), paralela):
            e.enlace(atomo_de[a], atomo_de[b])
    e.guardar(salida / "1UBQ_lamina_beta.sdf", "1UBQ lamina beta: Ca, spline, normales, picos de tau")


def proyeccion(salida, nombre, hebra, otra, paralela):
    print(f"\n1UBQ: proyección del par {nombre} ({'paralelo' if paralela else 'antiparalelo'})")
    P, indice, curva = cargar("1UBQ")
    pares = emparejar(P, indice, hebra, list(otra), paralela)
    print("  pares de Cα:", ", ".join(f"{a}–{b}" for a, b in pares))
    a0, a1 = pares[0][0], pares[-1][0]
    b0, b1 = pares[0][1], pares[-1][1]
    i0, i1 = indice[a0], indice[a1]
    # Correspondencia σ: la fracción u del enlace i→i+1 va a la misma fracción
    # del enlace j→j±1 de la otra hebra.
    u = np.linspace(0.0, 1.0, POR_ENLACE, endpoint=False)
    nodos, paso = curva.nodos, 1 if paralela else -1
    t1, t2 = [], []
    for a, b in pares[:-1]:
        i, j = indice[a], indice[b]
        t1.append(nodos[i] + u * (nodos[i + 1] - nodos[i]))
        t2.append(nodos[j] + u * (nodos[j + paso] - nodos[j]))
    t1 = np.append(np.concatenate(t1), nodos[i1])
    t2 = np.append(np.concatenate(t2), nodos[indice[b1]])
    X1, X2 = curva(t1), curva(t2)
    D = X2 - X1
    ds = np.linalg.norm(curva(t1, 1), axis=-1)
    L = np.trapezoid(ds, t1)
    Dm = np.trapezoid(D * ds[:, None], t1, axis=0) / L
    ev = Dm / np.linalg.norm(Dm)
    R = D - Dm
    sin_proy = np.trapezoid(np.sum(R ** 2, axis=1) * ds, t1) / L
    RP = R - np.outer(R @ ev, ev)
    E = np.trapezoid(np.sum(RP ** 2, axis=1) * ds, t1) / L
    print(f"  hebra entera: |Δ̄| = {np.linalg.norm(Dm):.2f} Å   (1/L)∫|Δ−Δ̄|² ds = {sin_proy:.2f} Å²"
          f"   E = (1/L)∫|Π(Δ−Δ̄)|² ds = {E:.2f} Å²")
    # Ventanas de 3 Cα (2 enlaces): la lámina se tuerce y en ventanas largas
    # Δ gira; en ventanas cortas E es mucho menor.
    n = 2 * POR_ENLACE + 1
    for k in range(0, len(t1) - n + 1, POR_ENLACE):
        sl = slice(k, k + n)
        Lw = np.trapezoid(ds[sl], t1[sl])
        Dw = np.trapezoid(D[sl] * ds[sl, None], t1[sl], axis=0) / Lw
        ew = Dw / np.linalg.norm(Dw)
        Rw = D[sl] - Dw
        Rw -= np.outer(Rw @ ew, ew)
        Ew = np.trapezoid(np.sum(Rw ** 2, axis=1) * ds[sl], t1[sl]) / Lw
        a = pares[k // POR_ENLACE][0]
        print(f"    ventana {a}–{a + 2}: |Δ̄| = {np.linalg.norm(Dw):.2f} Å   E = {Ew:.2f} Å²")

    e = Escena()
    m = 0.5 * (X1.mean(axis=0) + X2.mean(axis=0))
    proy = lambda X: X - np.outer((X - m) @ ev, ev)
    lo, hi = sorted((indice[b0], indice[b1]))
    ca1 = dibujar_tramo(e, P, curva, i0, i1, "C")
    ca2 = dibujar_tramo(e, P, curva, lo, hi, "N")
    for a, b in pares:                                        # vectores Δ en los Cα
        e.enlace(ca1[indice[a] - i0], ca2[indice[b] - lo])
    e.cadena("P", proy(P[i0:i1 + 1]))                         # hebra 1 proyectada
    e.cadena("H", proy(X1))
    e.cadena("Cl", proy(P[lo:hi + 1]))                        # hebra 2 proyectada
    e.cadena("H", proy(curva(tramo(curva, lo, hi))))
    e.cadena("I", [m - 4 * ev, m + 4 * ev])                   # eje e = Δ̄/|Δ̄|
    # Girar para que e sea el eje z: mirando por z se ve la proyección de frente.
    z = ev
    x = np.cross([0.0, 0.0, 1.0] if abs(z[2]) < 0.9 else [1.0, 0.0, 0.0], z)
    x /= np.linalg.norm(x)
    e.girar(np.array([x, np.cross(z, x), z]), m)
    e.guardar(salida / f"1UBQ_proyeccion_{nombre}.sdf",
              f"1UBQ {nombre}: hebras, vectores Delta y proyeccion sobre el plano perpendicular a Delta medio")


def helice(salida):
    # Hélice H (125–148), la más larga y lejos de los extremos de la cadena:
    # la hélice A (3–18) empieza en el tercer Cα, dentro de la capa límite de
    # la spline interpolante, y allí κ y τ no son fiables.
    print("\n1MBN: hélice H (residuos 125–148)")
    P, indice, curva = cargar("1MBN")
    i, j = indice[125], indice[148]
    e = Escena()
    idx = dibujar_tramo(e, P, curva, i, j)
    _, N, _, k, tau, w = triedro(curva, curva.nodos[i:j + 1])
    wu = w / np.linalg.norm(w, axis=1, keepdims=True)
    eje = wu.mean(axis=0) / np.linalg.norm(wu.mean(axis=0))
    for n, ica in enumerate(idx):
        e.segmento("O", P[i + n], ica, 2.0 * wu[n])          # dirección de ω (Darboux)
        e.segmento("N", P[i + n], ica, 1.5 * N[n])           # normal: hacia el eje
    ang = np.degrees(np.arccos(np.clip(wu @ eje, -1, 1)))
    print(f"  τ/κ en los Cα: media {np.mean(tau / k):.3f}, desviación {np.std(tau / k):.3f}")
    print(f"  ángulo de ω con su dirección media: media {ang.mean():.1f}°, máx {ang.max():.1f}°")
    e.guardar(salida / "1MBN_helice_H.sdf", "1MBN helice H: Ca, spline, direccion de omega y normales")


LEEME = """\
# Escenas para Avogadro

Generadas con `scripts/exportar_avogadro.py`. Ábrelas con Avogadro
(Archivo ▸ Abrir) y usa la vista «Bolas y varillas». Cada átomo es un punto
geométrico; el elemento solo da el color. Convención: b' = −τ n.

| elemento (color)   | significado |
|--------------------|-------------|
| C (gris)           | Cα (en las proyecciones, Cα de la hebra 1) |
| N (azul)           | Cα de la hebra 2 (proyecciones) · normal n en un Cα (hélice) |
| H (blanco, cadena) | la spline interpolante, 10 puntos por enlace |
| O (rojo)           | lámina β: normal n en cada Cα (1,5 Å) · hélice: dirección de ω (2 Å) |
| S (amarillo)       | punto de cada enlace donde |τ| es máxima (pico de torsión) |
| P (naranja)        | hebra 1 proyectada |
| Cl (verde)         | hebra 2 proyectada |
| I (morado)         | eje e = Δ̄/|Δ̄| (dirección de proyección) |

Varillas largas entre Cα de hebras distintas: los vectores Δ de cada par.

## Qué mirar

* `1UBQ_lamina_beta.sdf`: los azufres (picos de τ) caen hacia la mitad de
  cada enlace de las hebras, no en los Cα. Las normales rojas apuntan
  alternativamente arriba y abajo de la lámina: el plegado es perpendicular
  a la lámina, y en Cα emparejados de hebras vecinas apuntan al mismo lado.
  El enlace 1–2 es el extremo de la cadena (capa límite de la spline): su
  pico de τ no significa nada.
* `1UBQ_proyeccion_*.sdf`: girado para que e = Δ̄/|Δ̄| sea el eje z. Mirando a
  lo largo de e (la varilla morada de punta), las dos hebras proyectadas
  (naranja y verde) tienen la misma forma de zigzag y casi coinciden en tramos
  de 3–4 residuos; a lo largo de toda la hebra se separan porque la lámina se
  tuerce (Δ gira), por eso el criterio se aplica en ventanas cortas. Las
  originales (gris y azul) están a unos 4,5–5,5 Å una de otra.
* `1MBN_helice_H.sdf`: todas las varillas rojas (ω) son casi paralelas, a lo
  largo del eje de la hélice; las azules (n) apuntan hacia el eje.
"""


def main():
    salida = Path(sys.argv[1]) if len(sys.argv) > 1 else RAIZ / "data" / "processed" / "avogadro"
    salida.mkdir(parents=True, exist_ok=True)
    lamina_beta(salida)
    proyeccion(salida, "b1_b2", range(2, 8), range(10, 18), paralela=False)
    proyeccion(salida, "b1_b5", range(2, 8), range(64, 73), paralela=True)
    helice(salida)
    (salida / "LEEME.md").write_text(LEEME)


if __name__ == "__main__":
    main()
