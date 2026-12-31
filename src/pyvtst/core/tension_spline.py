"""Interpolatory spline under tension with automatic tension factors.

On the interval [x1, x2] of width h, with t = (x - x1)/h and a tension
factor sigma ≥ 0, the curve solves H'''' - (sigma/h)² H'' = 0:

    H = (1 - t) y1 + t y2 + m1 phi(1 - t) + m2 phi(t),
    phi(t) = sinh(sigmat)/sinh(sigma) - t.

For sigma = 0, phi(t) = t³ - t: the curve is the cubic Hermite polynomial. For a
large sigma it approaches the straight line through the two nodes. The node
slopes d1 and d2 give m1 and m2. With p = -phi'(0), q = phi'(1) and Δ = y2 - y1:

    g1 = h d1 - Δ,  g2 = h d2 - Δ,  D = q² - p²,
    m1 = -(q g1 + p g2)/D,  m2 = (p g1 + q g2)/D.

**Node slopes.** H'' is continuous at each interior node. With A = k h/D,
where k = H''(x2)/m2 = (sigma/h)² (6/h² for sigma = 0), and the secant slope s, each
interior node gives one row of a tridiagonal system:

    A⁻p⁻ d⁻ + (A⁻q⁻ + A⁺q⁺) d + A⁺p⁺ d⁺ = A⁻(p⁻ + q⁻) s⁻ + A⁺(p⁺ + q⁺) s⁺.

**End slopes.** c0 + c1 u + c2 (cosh(sigmau/h) - 1), with u the distance from the
end node, goes through the three nodes nearest to that end. It has a third
derivative of zero at the end node, and c1 is the end slope (a parabola for
sigma = 0). It is limited to the sign of the first secant slope and to 3 times
its magnitude.

**Tension factors.** Each one is the smallest that keeps the shape of the
data on its interval, and at most 985, a limit large enough that the iteration
of slopes and factors converges:

- convex or concave data (s between d1 and d2): m1 and m2 have the same sign,
  that is q/p ≥ max(abs(g1), abs(g2))/min(abs(g1), abs(g2));
- monotonic data (s, d1, d2 of one sign): H' does not change its sign. Its
  extremum inside the interval is at H'' = 0.

The slopes depend on the tension factors and the reverse. Both are calculated
in turn, and a factor never decreases. The iteration stops when no factor
increases, or when no slope at an interior node changes by more than 1 %. The
shape is then kept to within that step.

For large factors the hyperbolic functions are written with exp(-sigma), so
that no term overflows.

R. J. Renka, SIAM J. Sci. Stat. Comput. 8, 393 (1987), and ACM Trans. Math.
Softw. 19, 81 (1993).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import scipy.linalg
import scipy.optimize

FloatArray = npt.NDArray[np.float64]

MAX_TENSION = 985.0
"""Upper limit of a tension factor; sinh of it is not a finite double."""

_CUBIC = 1e-6  # below this sigma the cubic is equal to the tension form
_SERIES = 0.5  # below this argument, series prevent a loss of digits
_LARGE = 30.0  # above this sigma, sinh and cosh are written with exp(-sigma)
_SLOPE_CHANGE = 0.01  # stop rule of the iteration (Renka)
_MAX_ITERATIONS = 99


def _sinh_minus_x(x: npt.ArrayLike) -> FloatArray:
    """sinh(x) - x."""
    x = np.asarray(x, dtype=np.float64)
    x2 = x * x
    series = x * x2 / 6 * (1 + x2 / 20 * (1 + x2 / 42 * (1 + x2 / 72 * (1 + x2 / 110))))
    return np.asarray(np.where(np.abs(x) < _SERIES, series, np.sinh(x) - x))


def _pq(sigma: float) -> tuple[float, float]:
    """p = -phi'(0) and q = phi'(1)."""
    if sigma < _CUBIC:
        return 1.0, 2.0
    if sigma > _LARGE:
        rest = float(-np.expm1(-2 * sigma))  # 2 exp(-sigma) sinh(sigma)
        p = 1.0 - 2 * sigma * float(np.exp(-sigma)) / rest
        return p, sigma * (2.0 - rest) / rest - 1.0
    sinh = float(np.sinh(sigma))
    p = float(_sinh_minus_x(sigma)) / sinh
    if sigma < _SERIES:
        s2 = sigma * sigma
        # sigma cosh(sigma) - sinh(sigma)
        top = sigma * s2 / 3 * (1 + s2 / 10 * (1 + s2 / 28 * (1 + s2 / 54)))
    else:
        top = sigma * float(np.cosh(sigma)) - sinh
    return p, top / sinh


def _k(sigma: float, h: float) -> float:
    """H''(x2)/m2."""
    return (6.0 if sigma < _CUBIC else sigma * sigma) / h**2


def _phi(t: FloatArray, sigma: float, order: int) -> FloatArray:
    """phi(t) or its derivative of the given order."""
    if sigma < _CUBIC:
        return np.asarray([t**3 - t, 3 * t**2 - 1, 6 * t][order])
    if sigma > _LARGE:
        scale = np.exp(-sigma * (1 - t)) / -np.expm1(-2 * sigma)
        if order == 1:  # sigma cosh(sigma t)/sinh(sigma) - 1
            return np.asarray(sigma * scale * (1 + np.exp(-2 * sigma * t)) - 1)
        ratio = scale * -np.expm1(-2 * sigma * t)  # sinh(sigma t)/sinh(sigma)
        return np.asarray(ratio - t if order == 0 else sigma**2 * ratio)
    sinh = np.sinh(sigma)
    if order == 0:
        return np.asarray((_sinh_minus_x(sigma * t) - t * _sinh_minus_x(sigma)) / sinh)
    if order == 1:
        coshm = 2 * np.sinh(0.5 * sigma * t) ** 2
        return np.asarray((sigma * coshm - _sinh_minus_x(sigma)) / sinh)
    return np.asarray(sigma**2 * np.sinh(sigma * t) / sinh)


def _coefficients(
    h: float, delta: float, d1: float, d2: float, sigma: float
) -> tuple[float, float]:
    p, q = _pq(sigma)
    g1, g2 = h * d1 - delta, h * d2 - delta
    det = (q - p) * (q + p)
    return -(q * g1 + p * g2) / det, (p * g1 + q * g2) / det


def _end_slope(
    u2: float, u3: float, delta2: float, delta3: float, sigma: float
) -> float:
    """Slope at the end node from the next two nodes, at distances u2 < u3."""
    if sigma < _CUBIC:
        ratio = (u2 / u3) ** 2
    else:
        kappa = sigma / u2
        # (cosh(κu2) - 1)/(cosh(κu3) - 1) without overflow
        ratio = float(
            np.exp(kappa * (u2 - u3))
            * (np.expm1(-kappa * u2) / np.expm1(-kappa * u3)) ** 2
        )
    slope = (delta2 - delta3 * ratio) / (u2 - u3 * ratio)
    limit = 3.0 * delta2 / u2
    return float(np.clip(slope, min(limit, 0.0), max(limit, 0.0)))


def _first_root(f: Callable[[float], float]) -> float:
    """The smallest sigma with f(sigma) ≥ 0, for an f that increases with sigma."""
    if f(0.0) >= 0.0:
        return 0.0
    if f(MAX_TENSION) < 0.0:
        return MAX_TENSION
    return float(scipy.optimize.brentq(f, 0.0, MAX_TENSION, xtol=1e-12))


def _convex_tension(g1: float, g2: float) -> float:
    small, large = sorted((abs(g1), abs(g2)))
    if large == 0.0:
        return 0.0
    if small == 0.0:
        return MAX_TENSION
    ratio = large / small

    def excess(sigma: float) -> float:
        p, q = _pq(sigma)
        return q / p - ratio

    return _first_root(excess)


def _monotonic_tension(h: float, delta: float, d1: float, d2: float) -> float:
    if delta == 0.0:
        return 0.0 if d1 == d2 == 0.0 else MAX_TENSION
    sign = np.sign(delta)

    def lowest(sigma: float) -> float:
        m1, m2 = _coefficients(h, delta, d1, d2, sigma)
        value = min(sign * h * d1, sign * h * d2)
        if not sign * m1 < 0.0 < sign * m2:
            return float(value)
        if sigma < _CUBIC:
            t = m1 / (m1 - m2)
        else:
            # ln[(1 + r exp(sigma))/(1 + r exp(-sigma))]/(2 sigma), r = -m1/m2
            ln_r = np.log(-m1 / m2)
            t = np.logaddexp(0, ln_r + sigma) - np.logaddexp(0, ln_r - sigma)
            t /= 2 * sigma
        at = np.array(t)
        inner = delta - m1 * _phi(1 - at, sigma, 1) + m2 * _phi(at, sigma, 1)  # h H'(t)
        return float(min(value, sign * inner))

    return _first_root(lowest)


class TensionSpline:
    """The spline under tension through (x, y).

    Attributes:
        x: Node positions, strictly increasing, three or more.
        slopes: dH/dx at the nodes.
        tensions: The tension factor of each interval.

    ``tension`` sets one factor for all intervals; without it the factors are
    automatic. Call the spline with x values, and ``order`` 1 or 2 for a
    derivative.
    """

    def __init__(
        self,
        x: npt.ArrayLike,
        y: npt.ArrayLike,
        *,
        tension: float | None = None,
    ) -> None:
        self.x = np.array(x, dtype=np.float64)
        self._y = np.array(y, dtype=np.float64)
        if self.x.ndim != 1 or self.x.shape != self._y.shape or self.x.size < 3:
            raise ValueError("x and y: expected 3 or more values each, equal in number")
        h = np.diff(self.x)
        if np.any(h <= 0):
            raise ValueError("x: expected strictly increasing values")
        self.tensions = np.full(h.size, 0.0 if tension is None else float(tension))
        self.slopes = self._solve()
        if tension is not None:
            return
        for _ in range(_MAX_ITERATIONS):
            new = np.maximum(self.tensions, self._required())
            if np.array_equal(new, self.tensions):
                return
            self.tensions = new
            old, self.slopes = self.slopes, self._solve()
            change = np.abs(self.slopes - old)[1:-1]
            scale = np.abs(old[1:-1])
            change = np.divide(change, scale, out=change.copy(), where=scale > 0)
            if change.max() <= _SLOPE_CHANGE:
                return

    def _solve(self) -> FloatArray:
        """The node slopes for the present tension factors."""
        x, y, sigma = self.x, self._y, self.tensions
        h = np.diff(x)
        secant = np.diff(y) / h
        diag, off = np.empty_like(h), np.empty_like(h)
        for i, (width, s) in enumerate(zip(h, sigma, strict=True)):
            p, q = _pq(s)
            a = _k(s, width) * width / ((q - p) * (q + p))
            diag[i], off[i] = a * q, a * p
        n = x.size
        band = np.zeros((3, n))
        rhs = np.zeros(n)
        band[1, 0] = band[1, -1] = 1.0
        rhs[0] = _end_slope(h[0], x[2] - x[0], y[1] - y[0], y[2] - y[0], sigma[0])
        # The far end is the mirror image of the near end.
        rhs[-1] = -_end_slope(
            h[-1], x[-1] - x[-3], y[-2] - y[-1], y[-3] - y[-1], sigma[-1]
        )
        band[1, 1:-1] = diag[:-1] + diag[1:]
        band[0, 2:] = off[1:]
        band[2, :-2] = off[:-1]
        rhs[1:-1] = (diag + off)[:-1] * secant[:-1] + (diag + off)[1:] * secant[1:]
        return np.asarray(scipy.linalg.solve_banded((1, 1), band, rhs))

    def _required(self) -> FloatArray:
        """The smallest tension factors that keep the shape, for these slopes."""
        h = np.diff(self.x)
        delta = np.diff(self._y)
        noise = 1e-12 * np.ptp(self._y)
        required = np.zeros_like(h)
        for i, (width, rise) in enumerate(zip(h, delta, strict=True)):
            d1, d2 = self.slopes[i], self.slopes[i + 1]
            g1, g2 = (
                0.0 if abs(g) <= noise else g
                for g in (width * d1 - rise, width * d2 - rise)
            )
            if g1 * g2 <= 0.0:
                required[i] = _convex_tension(g1, g2)
            flat = 0.0 if abs(rise) <= noise else rise
            values = (flat, d1, d2)
            if min(values) >= 0.0 or max(values) <= 0.0:
                required[i] = max(required[i], _monotonic_tension(width, flat, d1, d2))
        return required

    def __call__(self, x: npt.ArrayLike, order: int = 0) -> FloatArray:
        at = np.asarray(x, dtype=np.float64)
        flat = at.reshape(-1)
        h = np.diff(self.x)
        index = np.clip(np.searchsorted(self.x, flat, side="right") - 1, 0, h.size - 1)
        out = np.empty_like(flat)
        for i in np.unique(index):
            here = index == i
            width, sigma = h[i], self.tensions[i]
            y1, y2 = self._y[i], self._y[i + 1]
            m1, m2 = _coefficients(
                width, y2 - y1, self.slopes[i], self.slopes[i + 1], sigma
            )
            t = (flat[here] - self.x[i]) / width
            sign = -1.0 if order == 1 else 1.0
            curve = sign * m1 * _phi(1 - t, sigma, order) + m2 * _phi(t, sigma, order)
            if order == 0:
                curve += (1 - t) * y1 + t * y2
            elif order == 1:
                curve += y2 - y1
            out[here] = curve / width**order
        return out.reshape(at.shape)
