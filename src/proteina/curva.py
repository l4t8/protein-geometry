"""Curva suave que interpola la cadena de Cα: spline de interpolación en R³.

Elección del spline (no es única; estas son las decisiones tomadas)
------------------------------------------------------------------
* **Parámetro: longitud de cuerda acumulada.** t_0 = 0 y
  t_i = t_{i-1} + |P_i − P_{i-1}| (en Å). Así |γ'(t)| ≈ 1 y t es casi la
  longitud de arco; además respeta los enlaces más cortos (cis Met88–Pro89
  de 1EMA, ≈ 2,97 Å) sin deformar la curva, como haría el parámetro uniforme.
* **Grado 5 (quíntico), nodos en los Cα.** γ es de clase C⁴: γ''' es continua,
  luego κ y τ son continuas en toda la curva. Con un spline cúbico (grado 3)
  γ''' es constante a trozos y τ salta en cada Cα.
* **Condiciones en los extremos** (dos por extremo en grado 5):
    - tangente: γ'(t_0) = (P_1 − P_0)/|P_1 − P_0| y
      γ'(t_N) = (P_N − P_{N-1})/|P_N − P_{N-1}|, es decir, la curva sale y
      llega en la dirección del primer y del último enlace Cα–Cα;
    - vector curvatura: γ''(t_0) es la componente normal a esa tangente de la
      derivada segunda de la parábola que pasa por P_0, P_1, P_2,
      2(u_2 − u_1)/(h_1 + h_2) (u_k enlaces unitarios, h_k longitudes);
      análogo en el final con P_{N-2}, P_{N-1}, P_N. Así κ en los extremos
      es la curvatura discreta de los tres últimos Cα y no se fuerza κ = 0
      (como en el spline «natural»), lo que dejaría τ indefinida allí.
  Con grado 3 solo se impone la tangente (spline «sujeto»).

Fórmulas (válidas para cualquier parametrización regular)
---------------------------------------------------------
    κ = |γ' × γ''| / |γ'|³,      τ = det(γ', γ'', γ''') / |γ' × γ''|².

Convención de signo de la torsión: b' = −τ n (con t' = κ n), de modo que una
hélice dextrógira, como la hélice α, tiene τ > 0.

Las derivadas se calculan de forma exacta a partir de los coeficientes del
spline (derivando sus polinomios), no por diferencias finitas.

Quíntica suavizada (`suavizar_proteina`)
----------------------------------------
No interpola: γ minimiza

    Σ_i |γ(t_i) − P_i|²  +  λ ∫ |γ'''(t)|² dt

entre los splines quínticos con nodos en los t_i (los mismos de arriba). Es
el spline de suavizado clásico de grado 2·3 − 1 = 5. λ (en Å⁵) regula el
compromiso: λ → 0 tiende al spline interpolante natural; λ → ∞, a la
parábola de mínimos cuadrados (λ = 0 exacto no tiene solución única: hay
N + 5 coeficientes para N + 1 datos; para interpolar, `interpolar_proteina`). En los extremos no se impone nada: el mínimo cumple por sí solo
las condiciones «naturales» γ''' = γ'''' = 0. Con λ = 1 Å⁵ las Cα se mueven
≈ 0,15–0,25 Å en media cuadrática (del orden del error de coordenadas de una
estructura cristalográfica); con λ grande el radio de las hélices encoge (κ
y τ suben) y las hebras β se enderezan (κ baja).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BSpline, make_interp_spline


@dataclass(frozen=True)
class CurvaSpline:
    """Curva γ: [t_0, t_N] → R³ que pasa por los Cα: γ(t_i) = P_i."""

    nodos: np.ndarray  # t_i, parámetro de cada Cα (longitud de cuerda, Å)
    spline: BSpline    # spline vectorial de grado `grado`
    grado: int

    @property
    def intervalo(self) -> tuple[float, float]:
        return float(self.nodos[0]), float(self.nodos[-1])

    def __call__(self, t, nu: int = 0) -> np.ndarray:
        """γ(t) o, con nu = k, su derivada k-ésima. Forma (..., 3)."""
        return self.spline(np.asarray(t, dtype=float), nu=nu)

    def muestrear(self, por_enlace: int = 20) -> tuple[np.ndarray, np.ndarray]:
        """Puntos densos de la curva: `por_enlace` subintervalos entre Cα consecutivos."""
        t0, t1 = self.nodos[:-1], self.nodos[1:]
        s = np.linspace(0.0, 1.0, por_enlace, endpoint=False)
        t = np.append((t0[:, None] + s * (t1 - t0)[:, None]).ravel(), self.nodos[-1])
        return t, self(t)

    def curvatura(self, t) -> np.ndarray:
        """κ(t) = |γ' × γ''| / |γ'|³."""
        d1, d2 = self(t, 1), self(t, 2)
        return np.linalg.norm(np.cross(d1, d2), axis=-1) / np.linalg.norm(d1, axis=-1) ** 3

    def torsion(self, t) -> np.ndarray:
        """τ(t) = det(γ', γ'', γ''') / |γ' × γ''|²  (hélice α ⇒ τ > 0)."""
        d1, d2, d3 = self(t, 1), self(t, 2), self(t, 3)
        c = np.cross(d1, d2)
        return np.einsum("...i,...i", c, d3) / np.einsum("...i,...i", c, c)


def _extremo(P0, P1, P2):
    """Tangente unitaria y vector curvatura en P0 a partir de P0, P1, P2.

    Sirve para los dos extremos: para el final se pasa (P_N, P_{N-1}, P_{N-2})
    y se invierte el signo de la tangente fuera (el vector curvatura no cambia
    al recorrer la curva al revés).
    """
    e1, e2 = P1 - P0, P2 - P1
    h1, h2 = np.linalg.norm(e1), np.linalg.norm(e2)
    u1, u2 = e1 / h1, e2 / h2
    a = 2.0 * (u2 - u1) / (h1 + h2)      # derivada segunda de la parábola
    a_normal = a - np.dot(a, u1) * u1    # sin componente tangente
    return u1, a_normal


def interpolar_proteina(P: np.ndarray, grado: int = 5) -> CurvaSpline:
    """Spline de interpolación de la cadena de Cα `P` (forma (N+1, 3)).

    grado = 5 (por defecto): quíntico, tangente y vector curvatura impuestos
    en los extremos (ver el docstring del módulo).
    grado = 3: cúbico sujeto, solo la tangente en los extremos.
    """
    P = np.asarray(P, dtype=float)
    if P.ndim != 2 or P.shape[1] != 3:
        raise ValueError("P debe tener forma (n, 3)")
    if grado not in (3, 5):
        raise ValueError("grado debe ser 3 o 5")
    if len(P) < 3:
        raise ValueError("hacen falta al menos 3 Cα")

    h = np.linalg.norm(np.diff(P, axis=0), axis=1)
    if np.any(h == 0):
        raise ValueError("hay dos Cα consecutivos repetidos")
    t = np.concatenate([[0.0], np.cumsum(h)])

    T0, K0 = _extremo(P[0], P[1], P[2])
    T1, K1 = _extremo(P[-1], P[-2], P[-3])
    T1 = -T1  # la curva llega a P_N en la dirección P_N − P_{N-1}

    if grado == 3:
        bc = ([(1, T0)], [(1, T1)])
    else:
        bc = ([(1, T0), (2, K0)], [(1, T1), (2, K1)])

    spline = make_interp_spline(t, P, k=grado, bc_type=bc)
    return CurvaSpline(nodos=t, spline=spline, grado=grado)


def suavizar_proteina(P: np.ndarray, suavizado: float = 1.0) -> CurvaSpline:
    """Quíntica suavizada de la cadena de Cα `P` (forma (N+1, 3)).

    Minimiza Σ|γ(t_i) − P_i|² + λ ∫|γ'''|² dt con λ = `suavizado` (Å⁵),
    t_i la longitud de cuerda acumulada y nodos en los t_i (ver el docstring
    del módulo). γ(t_i) ya no es P_i: es la posición suavizada de la Cα i.
    """
    P = np.asarray(P, dtype=float)
    if P.ndim != 2 or P.shape[1] != 3:
        raise ValueError("P debe tener forma (n, 3)")
    if len(P) < 3:
        raise ValueError("hacen falta al menos 3 Cα")
    if suavizado <= 0:
        raise ValueError("suavizado debe ser > 0 (para interpolar: interpolar_proteina)")

    h = np.linalg.norm(np.diff(P, axis=0), axis=1)
    if np.any(h == 0):
        raise ValueError("hay dos Cα consecutivos repetidos")
    t = np.concatenate([[0.0], np.cumsum(h)])

    k = 5
    nodos_b = np.concatenate([np.full(k, t[0]), t, np.full(k, t[-1])])
    n = len(nodos_b) - k - 1  # número de coeficientes: N + 1 + 4

    # Término de datos: B[i, j] = B_j(t_i).
    B = BSpline.design_matrix(t, nodos_b, k).toarray()

    # Penalización R[j, l] = ∫ B_j''' B_l''' dt. En cada [t_i, t_{i+1}] el
    # integrando es un polinomio de grado 4: Gauss–Legendre con 3 puntos es exacto.
    xg, wg = np.polynomial.legendre.leggauss(3)
    a, b = t[:-1, None], t[1:, None]
    x = ((a + b) / 2 + (b - a) / 2 * xg).ravel()
    w = ((b - a) / 2 * wg).ravel()
    D3 = BSpline(nodos_b, np.eye(n), k)(x, nu=3)  # D3[q, j] = B_j'''(x_q)
    R = D3.T @ (w[:, None] * D3)

    # Ecuaciones normales. Con λ > 0, BᵀB + λR es definida positiva: si
    # Bc = 0 y Rc = 0, γ es una cuadrática que se anula en ≥ 3 nodos, luego γ = 0.
    coef = np.linalg.solve(B.T @ B + suavizado * R, B.T @ P)
    return CurvaSpline(nodos=t, spline=BSpline(nodos_b, coef, k), grado=k)
