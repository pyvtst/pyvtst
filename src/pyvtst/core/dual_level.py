"""Dual-level corrections by interpolated single-point energies (ISPE).

The low level (LL) gives the geometries, the path, the gradients and the
Hessians. The high level (HL) gives only electronic energies: at the
stationary points and at a few path points. The difference ΔV = E_HL - E_LL
goes on the mapped coordinate

    z(s) = (2/π) arctan((s - s0)/L),

with the reactants at z = -1 and the products at z = +1, and a spline under
tension in z interpolates it (:mod:`pyvtst.core.tension_spline`). The corrected
path energy is E_LL(s) + ΔV(z(s)).

Method: Y.-Y. Chuang, J. C. Corchado and D. G. Truhlar, J. Phys. Chem. A 103,
1140 (1999).
"""

from __future__ import annotations

import copy
import math
import numbers
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt
import scipy.interpolate
import scipy.optimize

from pyvtst.core.mep import ReactionPath
from pyvtst.core.rates import path_end_name, widen_hint
from pyvtst.core.stationary import StationaryPoint
from pyvtst.core.tension_spline import TensionSpline
from pyvtst.core.units import AMU_TO_ME, CM1_TO_HARTREE

FloatArray = npt.NDArray[np.float64]

DEFAULT_POINTS = 3
"""HL path points on each side of the transition state when none are given."""

HighLevelPoints = int | Sequence[float]


def _frozen(values: npt.ArrayLike) -> FloatArray:
    array = np.array(values, dtype=np.float64)
    array.flags.writeable = False
    return array


def check_points(points: object) -> HighLevelPoints:
    """Return ``points`` checked as a count n ≥ 0 or a list of s values.

    The s values must be finite and non-zero; their range against a path is
    checked by :func:`select_points`.

    Raises:
        TypeError: ``points`` is a bool, or neither an int nor a sequence of
            numbers.
        ValueError: A negative count, an empty list, or an s value that is not
            finite or is zero.
    """
    if isinstance(points, bool):
        raise TypeError(
            f"high_level_points: expected an int or a sequence of s values, got "
            f"{points!r}"
        )
    if isinstance(points, numbers.Integral):
        n = int(points)
        if n < 0:
            raise ValueError(f"high_level_points: must be >= 0, got {n}")
        return n
    if isinstance(points, str | bytes) or not isinstance(points, Sequence | np.ndarray):
        raise TypeError(
            "high_level_points: expected an int or a sequence of s values, got "
            f"{type(points).__name__}"
        )
    values: list[float] = []
    for value in points:
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise TypeError(
                f"high_level_points: s values must be numbers, got {value!r}"
            )
        s = float(value)
        if not math.isfinite(s) or s == 0.0:
            raise ValueError(
                f"high_level_points: s values must be finite and non-zero, got {s}"
            )
        values.append(s)
    if not values:
        raise ValueError("high_level_points: expected at least one s value")
    return tuple(values)


def check_range(value: object) -> float:
    """Return a user-given ISPE range L in bohr; raise unless finite and > 0."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"ispe_range: expected a number > 0, got {value!r}")
    length = float(value)
    if not (math.isfinite(length) and length > 0):
        raise ValueError(f"ispe_range: must be finite and > 0, got {length}")
    return length


def select_points(path: ReactionPath, points: object) -> tuple[int, ...]:
    """Indices of the HL path points, in ascending s, never the TS.

    ``points`` is a count n (n targets on each side, at s_end·k/n for
    k = 1..n, where s_end is the last s on that side) or a sequence of s
    values in bohr. Each target snaps to the nearest path point other than
    the transition state, the one with the smaller ``abs(s)`` on a tie; targets
    that snap to the same point give one index.

    Raises:
        TypeError, ValueError: see :func:`check_points`; also an s value
            outside the path's s range.
    """
    checked = check_points(points)
    s = np.asarray(path.s)
    ts = path.ts_index
    s_ts = float(s[ts])
    if isinstance(checked, int):
        targets: list[float] = []
        # A path is in ascending s, so each side's end is its farthest point.
        for side, end_of in ((s[:ts], np.min), (s[ts + 1 :], np.max)):
            if side.size and checked:
                end = float(end_of(side))
                targets += [
                    s_ts + (end - s_ts) * k / checked for k in range(1, checked + 1)
                ]
    else:
        lo, hi = float(np.min(s)), float(np.max(s))
        for value in checked:
            if not lo <= value <= hi:
                raise ValueError(
                    f"high_level_points: s = {value} is outside the path, which "
                    f"spans {lo} to {hi} bohr"
                )
        targets = list(checked)
    candidates = np.array([i for i in range(s.size) if i != ts], dtype=int)
    if not candidates.size:
        return ()
    chosen: set[int] = set()
    for target in targets:
        distance = np.abs(s[candidates] - target)
        # Nearest first, then the smaller |s| on a tie.
        order = np.lexsort((np.abs(s[candidates]), distance))
        chosen.add(int(candidates[order[0]]))
    return tuple(sorted(chosen, key=lambda i: float(s[i])))


def ispe_range(
    v_reactants: float,
    v_ts: float,
    v_products: float,
    imaginary_frequency: float,
    length: float | None = None,
) -> tuple[float, float]:
    """Return ``(s0, L)`` of the mapped coordinate, in bohr.

    From the LL electronic energies (hartree) of the reactants (summed), the
    transition state and the products (summed), and the magnitude of the LL
    imaginary frequency in cm⁻¹ before any scale factor, with μ = 1 amu:

        s_A0 = -√((V_TS - V_R)/(μω²)),  s_B0 = +√((V_TS - V_P)/(μω²))
        s_A = -min(abs(s_A0), 2 s_B0),     s_B = min(2 abs(s_A0), s_B0)
        s0 = (s_A + s_B)/2,               L = (abs(s_A) + s_B)/2

    ``length``, when given, replaces L; s0 still comes from the rule.

    Raises:
        ValueError: V_TS is not above both V_R and V_P, the frequency is not
            finite and > 0, or ``length`` is not finite and > 0.
    """
    if length is not None:
        length = check_range(length)
    nu = float(imaginary_frequency)
    if not (math.isfinite(nu) and nu > 0):
        raise ValueError(f"imaginary_frequency: must be finite and > 0 cm^-1, got {nu}")
    if not (v_ts > v_reactants and v_ts > v_products):
        raise ValueError(
            "ISPE needs an LL barrier above both the reactants and the products: "
            f"V_TS - V_R = {v_ts - v_reactants:.6g} and V_TS - V_P = "
            f"{v_ts - v_products:.6g} hartree"
        )
    # ħ = 1 in atomic units, so the angular frequency equals ħω in hartree.
    omega = nu * CM1_TO_HARTREE
    curvature = AMU_TO_ME * omega**2  # μω², hartree/bohr²
    s_a0 = -math.sqrt((v_ts - v_reactants) / curvature)
    s_b0 = math.sqrt((v_ts - v_products) / curvature)
    s_a = -min(abs(s_a0), 2.0 * s_b0)
    s_b = min(2.0 * abs(s_a0), s_b0)
    s0 = 0.5 * (s_a + s_b)
    rule_length = 0.5 * (abs(s_a) + s_b)
    return s0, rule_length if length is None else length


def unscaled_imaginary_frequency(ts: StationaryPoint) -> float:
    """Magnitude in cm⁻¹ of the transition state's imaginary frequency, with
    its frequency scale factor taken out, so s0 and L follow the surface only.

    Raises:
        ValueError: ``ts`` is not a first-order saddle point.
    """
    nu = ts.imaginary_frequency
    if nu is None:
        raise ValueError("ts: ISPE needs a first-order saddle point")
    return nu / ts.freq_scale


def mapped_coordinate(s: npt.ArrayLike, s0: float, length: float) -> FloatArray:
    """z(s) = (2/π) arctan((s - s0)/L); ±1 exactly for s = ±∞."""
    s_arr = np.asarray(s, dtype=np.float64)
    z = 2.0 / np.pi * np.arctan((s_arr - s0) / length)
    z = np.where(np.isposinf(s_arr), 1.0, np.where(np.isneginf(s_arr), -1.0, z))
    return np.asarray(z, dtype=np.float64)


@dataclass(frozen=True, eq=False)
class ISPECorrection:
    """The interpolated correction ΔV(s) = E_HL - E_LL along a path.

    Attributes:
        s0: Centre of the mapped coordinate, bohr.
        length: Range L of the mapped coordinate, bohr.
        nodes_s: s of each node, ascending; -∞ for the reactants and +∞ for
            the products.
        nodes_z: z of each node, from -1 to +1.
        nodes_dv: ΔV at each node, hartree.

    Call it with s values to get ΔV in hartree.
    """

    s0: float
    length: float
    nodes_s: FloatArray
    nodes_z: FloatArray
    nodes_dv: FloatArray

    def __post_init__(self) -> None:
        z = _frozen(self.nodes_z)
        dv = _frozen(self.nodes_dv)
        object.__setattr__(self, "nodes_s", _frozen(self.nodes_s))
        object.__setattr__(self, "nodes_z", z)
        object.__setattr__(self, "nodes_dv", dv)
        object.__setattr__(self, "_spline", TensionSpline(z, dv))

    def z(self, s: npt.ArrayLike) -> FloatArray:
        """The mapped coordinate of ``s``."""
        return mapped_coordinate(s, self.s0, self.length)

    def __call__(self, s: npt.ArrayLike) -> FloatArray:
        spline: TensionSpline = self._spline  # type: ignore[attr-defined]
        return spline(self.z(s))


def ispe_correction(
    s0: float,
    length: float,
    dv_reactants: float,
    dv_products: float,
    path_s: npt.ArrayLike,
    path_dv: npt.ArrayLike,
) -> ISPECorrection:
    """Build the correction from the reactant and product ΔV (the sums over
    the species) and the ΔV at path points ``path_s`` (the TS among them).

    Raises:
        ValueError: ``path_s`` and ``path_dv`` differ in length, or two path
            points have the same s.
    """
    s = np.asarray(path_s, dtype=np.float64).reshape(-1)
    dv = np.asarray(path_dv, dtype=np.float64).reshape(-1)
    if s.size != dv.size:
        raise ValueError(f"path_dv: expected {s.size} values, got {dv.size}")
    order = np.argsort(s, kind="stable")
    s, dv = s[order], dv[order]
    if np.any(np.diff(s) <= 0):
        raise ValueError("path_s: every node needs its own s value")
    nodes_s = np.concatenate(([-np.inf], s, [np.inf]))
    nodes_dv = np.concatenate(([dv_reactants], dv, [dv_products]))
    nodes_z = mapped_coordinate(nodes_s, s0, length)
    return ISPECorrection(s0, length, nodes_s, nodes_z, nodes_dv)


def dual_level_point(point: StationaryPoint, hl_energy: float) -> StationaryPoint:
    """``point`` with its electronic energy replaced by the HL energy.

    Raises:
        ValueError: ``hl_energy`` is not finite.
    """
    energy = float(hl_energy)
    if not math.isfinite(energy):
        raise ValueError(f"hl_energy: must be finite, got {energy}")
    # A copy, not dataclasses.replace: construction would repeat the point's
    # warnings about small imaginary frequencies.
    new = copy.copy(point)
    object.__setattr__(new, "energy", energy)
    return new


def dual_level_path(
    path: ReactionPath, correction: ISPECorrection, hl_reference_energy: float
) -> ReactionPath:
    """The LL path with energies E_LL(s) + ΔV(z(s)).

    ``hl_reference_energy`` is the sum of the reactants' HL energies. It
    replaces the reference energy; the reference ZPE energy becomes it plus
    the reactants' LL zero-point energies. Everything else is the LL path's.
    """
    reactant_zpe = path.reference_zpe_energy - path.reference_energy
    return replace(
        path,
        energies=np.asarray(path.energies) + correction(path.s),
        reference_energy=float(hl_reference_energy),
        reference_zpe_energy=float(hl_reference_energy) + reactant_zpe,
    )


def corrected_maximum(path: ReactionPath) -> tuple[float, float]:
    """``(s_max, V_MEP(s_max))`` of a dual-level path, in bohr and hartree.

    s_max is exactly 0 when the highest path point is the transition state.
    Otherwise it is the maximum of a cubic spline of V_MEP between the two
    neighbours of the highest point. A highest point at either end of the path
    is returned as it is, with a warning.
    """
    s = np.asarray(path.s)
    v = np.asarray(path.v_mep)
    ts = path.ts_index
    i = int(np.argmax(v))
    if v[ts] >= v[i]:
        return 0.0, float(v[ts])
    if i in (0, s.size - 1):
        first = i == 0
        warnings.warn(
            "dual level: the maximum of the corrected energy is not inside the "
            f"path; it is at the {'first' if first else 'last'} path point, on the "
            f"{path_end_name(path, first)} (s = {s[i]:+.4f} bohr); "
            f"{widen_hint(path, first)}",
            stacklevel=3,
        )
        return float(s[i]), float(v[i])
    spline = scipy.interpolate.CubicSpline(s, v)
    found = scipy.optimize.minimize_scalar(
        lambda x: -float(spline(x)),
        bounds=(s[i - 1], s[i + 1]),
        method="bounded",
        options={"xatol": 1e-6},
    )
    if not -found.fun > v[i]:
        return float(s[i]), float(v[i])
    return float(found.x), float(-found.fun)


@dataclass(frozen=True, eq=False)
class DualLevelResult:
    """What a dual-level rate calculation used.

    Attributes:
        ll_level: Key of the low level of theory.
        hl_level: Key of the high level of theory.
        ll_reactants: LL electronic energy of each reactant, hartree.
        hl_reactants: HL electronic energy of each reactant, hartree.
        ll_ts: LL electronic energy of the transition state, hartree.
        hl_ts: HL electronic energy of the transition state, hartree.
        ll_products: LL energy of each product, or ``None`` without products.
        hl_products: HL energy of each product, or ``None`` without products.
        barrier_ll_kcal: LL ZPE-corrected barrier ΔE₀‡, kcal/mol.
        barrier_hl_kcal: HL ZPE-corrected barrier ΔE₀‡ (HL energies, LL
            ZPEs), kcal/mol.
        correction: The ISPE correction, or ``None`` for a calculation without
            a path.
        s_tst: s of the dividing surface of the conventional TST rate constant,
            bohr: the maximum of the corrected V_MEP on the path, and 0 for a
            calculation without a path.
        v_max_kcal: The corrected V_MEP at its maximum, relative to the
            reactants, kcal/mol; ``None`` for a calculation without a path.
    """

    ll_level: str
    hl_level: str
    ll_reactants: tuple[float, ...]
    hl_reactants: tuple[float, ...]
    ll_ts: float
    hl_ts: float
    ll_products: tuple[float, ...] | None
    hl_products: tuple[float, ...] | None
    barrier_ll_kcal: float
    barrier_hl_kcal: float
    correction: ISPECorrection | None = None
    s_tst: float = 0.0
    v_max_kcal: float | None = None

    @property
    def nodes_s(self) -> FloatArray | None:
        """s of each ISPE node (±∞ for the reactants and products), or None."""
        return None if self.correction is None else self.correction.nodes_s

    @property
    def nodes_z(self) -> FloatArray | None:
        """z of each ISPE node, from -1 to +1, or None."""
        return None if self.correction is None else self.correction.nodes_z

    @property
    def nodes_dv(self) -> FloatArray | None:
        """ΔV = E_HL - E_LL at each ISPE node in hartree, or None."""
        return None if self.correction is None else self.correction.nodes_dv

    @property
    def s0(self) -> float | None:
        """Centre s0 of the mapped coordinate in bohr, or None."""
        return None if self.correction is None else self.correction.s0

    @property
    def L(self) -> float | None:
        """Range L of the mapped coordinate in bohr, or None."""
        return None if self.correction is None else self.correction.length
