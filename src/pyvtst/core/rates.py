"""Conventional and canonical variational transition state theory rate constants.

Canonical variational TST (CVT) places the dividing surface, at each
temperature, where the generalized TST rate along the minimum-energy path is
lowest: B. C. Garrett and D. G. Truhlar, J. Phys. Chem. 83, 1052 (1979);
D. G. Truhlar and B. C. Garrett, Acc. Chem. Res. 13, 440 (1980).
Improved canonical and microcanonical variational TST, which leave out the
states below the adiabatic threshold, are in :mod:`pyvtst.core.variational`.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
import numpy.typing as npt
import scipy.interpolate
from scipy import constants as sc

from pyvtst.core.mep import ReactionPath
from pyvtst.core.molecule import Molecule
from pyvtst.core.partition import (
    STANDARD_PRESSURE,
    ln_q_elec,
    ln_q_rot,
    ln_q_total,
    ln_q_trans_per_volume,
    ln_q_vib,
    temperatures,
)
from pyvtst.core.stationary import (
    DEFAULT_IMAG_THRESHOLD,
    StationaryPoint,
    check_character,
    species_label,
)
from pyvtst.core.units import BOLTZMANN_AU, CM1_TO_HARTREE, HARTREE_TO_KCAL_PER_MOL

FloatArray = npt.NDArray[np.float64]

ImaginaryModes = Literal["zero", "exclude"]

IMAGINARY_MODES: tuple[ImaginaryModes, ...] = ("zero", "exclude")
"""The rules of ZCT and SCT for a mode with an imaginary frequency beyond the
threshold; see :func:`tunneling_points`."""

UNIMOLECULAR_UNITS = "s^-1"
BIMOLECULAR_UNITS = "cm^3 molecule^-1 s^-1"

_LN_M3_TO_CM3 = float(np.log(1e6))


@dataclass(frozen=True, eq=False)
class TSTResult:
    """Conventional TST rate constants.

    Attributes:
        T: Temperatures in kelvin.
        k: Rate constants in ``units`` (tunneling included if ``kappa`` was
            given).
        ln_k: Natural log of ``k`` in ``units``.
        units: ``"s^-1"`` or ``"cm^3 molecule^-1 s^-1"``.
        barrier_zpe: ZPE-corrected barrier ΔE₀‡ in hartree.
    """

    T: FloatArray
    k: FloatArray
    ln_k: FloatArray
    units: str
    barrier_zpe: float


@dataclass(frozen=True, eq=False)
class CVTResult:
    """Canonical variational TST rate constants.

    Attributes:
        T: Temperatures in kelvin.
        k: CVT rate constants in ``units``, without tunneling.
        ln_k: Natural log of ``k`` in ``units``.
        units: ``"s^-1"`` or ``"cm^3 molecule^-1 s^-1"``.
        s_star: Location s*(T) of the variational transition state, bohr.
        s: s values of the path points used, ascending, bohr.
        ln_k_gt: ln of the generalized TST rate constants k^GT(T, s) in
            ``units``, shape (len(T), len(s)).
        delta_g: Standard-state generalized free energy of activation
            ΔG^GT,°(T, s) relative to the reactants at p° = 1 bar, hartree,
            shape (len(T), len(s)).
        delta_g_star: ΔG^GT,° at s*(T), hartree.

    All arrays are read-only.
    """

    T: FloatArray
    k: FloatArray
    ln_k: FloatArray
    units: str
    s_star: FloatArray
    s: FloatArray
    ln_k_gt: FloatArray
    delta_g: FloatArray
    delta_g_star: FloatArray

    @property
    def k_gt(self) -> FloatArray:
        """Generalized TST rate constants k^GT(T, s) in ``units``."""
        k = np.exp(self.ln_k_gt)
        k.flags.writeable = False
        return k


def zpe_energy(sp: StationaryPoint) -> float:
    """Electronic energy, zero-point energy and lowest electronic level, hartree."""
    return sp.energy + sp.zpe + sp.molecule.ground_level


def point_energy(path: ReactionPath, i: int) -> float:
    """:func:`zpe_energy` of the usable path point ``i``, in hartree."""
    zpe = point_zpe(cast(FloatArray, path.frequencies[i]))
    return float(path.energies[i]) + zpe + path.molecules[i].ground_level


def optical_factor(reactants: Sequence[StationaryPoint], ts: StationaryPoint) -> float:
    """The factor m‡ / Πm_R of the optical isomers of a reaction.

    A symmetry number counts rotations only, so the mirror image of a chiral
    species is counted here. With the symmetry numbers, the reaction-path
    degeneracy is L = (prod(sigma_R) m‡) / (sigma‡ prod(m_R)).
    """
    factor = float(ts.molecule.optical_isomers)
    for sp in reactants:
        factor /= sp.molecule.optical_isomers
    return factor


def path_degeneracy(reactants: Sequence[Molecule], ts: Molecule) -> float:
    """The reaction-path degeneracy L = (prod(sigma_R) m‡) / (sigma‡ prod(m_R)).

    From the symmetry numbers and optical isomers of the molecules.
    """
    degeneracy = ts.optical_isomers / ts.symmetry_number
    for mol in reactants:
        degeneracy *= mol.symmetry_number / mol.optical_isomers
    return degeneracy


def tst_rate(
    reactants: Sequence[StationaryPoint],
    ts: StationaryPoint,
    T: npt.ArrayLike,
    kappa: npt.ArrayLike | None = None,
    optical_factor: float = 1.0,
) -> TSTResult:
    """Conventional TST rate constant k(T) = κ (k_B T/h) Q‡/ΠQ_R exp(-ΔE₀‡/k_B T).

    Partition functions are per unit volume, each referenced to its own
    zero-point level, with the transition state's imaginary mode excluded.
    Reaction-path degeneracy enters through the symmetry numbers and
    ``optical_factor``.

    Args:
        reactants: One or two reactant minima.
        ts: The transition state, a first-order saddle point.
        T: Temperatures in kelvin.
        kappa: Tunneling transmission coefficients, one per temperature
            (default 1).
        optical_factor: Factor m‡ / Πm_R of the optical isomers (see
            :func:`optical_factor`), finite and > 0; it multiplies k.

    Returns:
        Rate constants in s⁻¹ for one reactant and cm³ molecule⁻¹ s⁻¹ for two.

    Raises:
        ValueError: Not one or two reactants, invalid temperatures or kappa.
        StationaryPointError: A reactant is not a minimum or the transition
            state is not a first-order saddle point.

    A warning is emitted when ΔE₀‡ ≤ 0; the rate constant is still returned.
    """
    reactants = tuple(reactants)
    if not 1 <= len(reactants) <= 2:
        raise ValueError(
            "conventional TST needs one or two reactants; at most two reactants "
            f"are supported, got {len(reactants)}"
        )
    t = temperatures(T)
    for i, sp in enumerate(reactants, start=1):
        check_character(sp, "minimum", species_label(sp.molecule, f"reactant {i}"))
    check_character(ts, "saddle", species_label(ts.molecule, "transition state"))

    ln_kappa = np.zeros_like(t)
    if kappa is not None:
        kap = np.array(kappa, dtype=np.float64, ndmin=1)
        if kap.shape != t.shape or not np.all(np.isfinite(kap) & (kap > 0)):
            raise ValueError(
                f"kappa: expected {t.size} finite positive values, got {kappa!r}"
            )
        ln_kappa = np.log(kap)
    ln_optical = _ln_optical(optical_factor)

    barrier = zpe_energy(ts) - sum(zpe_energy(sp) for sp in reactants)
    if barrier <= 0:
        warnings.warn(
            f"the ZPE-corrected barrier is {barrier * HARTREE_TO_KCAL_PER_MOL:.2f} "
            "kcal/mol (<= 0); conventional TST is unreliable for this reaction",
            stacklevel=2,
        )

    ln_k = ln_kappa + ln_optical + _ln_rate_si(ln_q_total(ts, t), barrier, reactants, t)
    ln_k, units = _to_reported_units(ln_k, len(reactants))
    k = np.exp(ln_k)
    for a in (t, k, ln_k):
        a.flags.writeable = False
    return TSTResult(T=t, k=k, ln_k=ln_k, units=units, barrier_zpe=float(barrier))


def cvt_rate(
    reactants: Sequence[StationaryPoint],
    path: ReactionPath,
    T: npt.ArrayLike,
    imag_threshold: float = DEFAULT_IMAG_THRESHOLD,
    optical_factor: float = 1.0,
) -> CVTResult:
    """Canonical variational TST rate constant k^CVT(T) = min_s k^GT(T, s).

    k^GT(T, s) = (k_B T/h) Q^GT(T, s)/ΠQ_R exp(-V_a^G(s)/k_B T), with Q^GT the
    partition function per unit volume of the geometry at s over its
    generalized frequencies, referenced to its zero-point level, and V_a^G
    measured from the zero-point level of ``reactants`` (not the path's own
    reference), so the same path serves the forward and reverse reaction.
    The symmetry number is the transition state's at every s.

    A point is usable when it has generalized frequencies and none is below
    ``-imag_threshold`` cm⁻¹; smaller imaginary values count with their
    magnitude. Points with larger imaginary values are left out, with a
    warning.

    The minimum is taken over the usable points. When it lies at a point
    with a usable neighbour on each side, it is refined by the parabola in s through
    ln k^GT at those three points, if that parabola has its minimum between
    the neighbours. A minimum at the first or last usable point gives a
    warning: the variational transition state may lie beyond the path.

    Args:
        reactants: One or two reactant minima.
        path: The minimum-energy path.
        T: Temperatures in kelvin.
        imag_threshold: Imaginary-frequency threshold in cm⁻¹, normally the
            transition state's.
        optical_factor: Factor m‡ / Πm_R of the optical isomers; it multiplies
            k^GT at every s and so does not move s*.

    Raises:
        ValueError: Not one or two reactants, invalid temperatures, a factor
            that is not finite and > 0, or no usable path point.
        StationaryPointError: A reactant is not a minimum.
    """
    reactants, t = _check_reactants(reactants, T)
    n = len(reactants)
    s, ln_si, _ = _generalized_si(
        reactants, path, t, imag_threshold, "CVT", _ln_optical(optical_factor)
    )
    s_star, ln_star = _variational_minimum(s, ln_si, t, path, "CVT")

    delta_g = _delta_g(ln_si, t[:, None], n)
    delta_g_star = _delta_g(ln_star, t, n)
    ln_gt, units = _to_reported_units(ln_si, n)
    ln_k, _ = _to_reported_units(ln_star, n)
    k = np.exp(ln_k)
    for a in (t, k, ln_k, s_star, s, ln_gt, delta_g, delta_g_star):
        a.flags.writeable = False
    return CVTResult(
        T=t,
        k=k,
        ln_k=ln_k,
        units=units,
        s_star=s_star,
        s=s,
        ln_k_gt=ln_gt,
        delta_g=delta_g,
        delta_g_star=delta_g_star,
    )


def generalized_rate_at(
    reactants: Sequence[StationaryPoint],
    path: ReactionPath,
    T: npt.ArrayLike,
    s: float,
    imag_threshold: float = DEFAULT_IMAG_THRESHOLD,
    optical_factor: float = 1.0,
) -> FloatArray | None:
    """k^GT(T, s) at any s of the path, as for :func:`cvt_rate`.

    ln k^GT is interpolated by a cubic spline through the usable points; a
    point left out gives no warning. Returns ``None`` when ``s`` is not at or
    between usable points.
    """
    reactants, t = _check_reactants(reactants, T)
    points, ln_si, _ = _generalized_si(
        reactants,
        path,
        t,
        imag_threshold,
        "generalized TST",
        _ln_optical(optical_factor),
        warn=False,
    )
    if points.size < 2 or not points[0] <= s <= points[-1]:
        return None
    ln_k = scipy.interpolate.CubicSpline(points, ln_si, axis=1)(s)
    return np.asarray(np.exp(_to_reported_units(ln_k, len(reactants))[0]))


def _check_reactants(
    reactants: Sequence[StationaryPoint], T: npt.ArrayLike
) -> tuple[tuple[StationaryPoint, ...], FloatArray]:
    reactants = tuple(reactants)
    if not 1 <= len(reactants) <= 2:
        raise ValueError(
            "variational TST needs one or two reactants; at most two reactants "
            f"are supported, got {len(reactants)}"
        )
    t = temperatures(T)
    for i, sp in enumerate(reactants, start=1):
        check_character(sp, "minimum", species_label(sp.molecule, f"reactant {i}"))
    return reactants, t


def usable_points(
    path: ReactionPath,
    imag_threshold: float = DEFAULT_IMAG_THRESHOLD,
    *,
    warn: tuple[str, str] | None = None,
    stacklevel: int = 2,
) -> list[int]:
    """Indices of the path points that variational TST and tunneling can use.

    A point is usable when it has generalized frequencies and none is below
    ``-imag_threshold`` cm⁻¹.

    Args:
        path: The minimum-energy path.
        imag_threshold: Imaginary-frequency threshold in cm⁻¹.
        warn: ``(prefix, what)``: when given and points are left out, one
            warning ``"<prefix>: path points ... are left out of <what>: ..."``
            lists each one's s and imaginary frequencies.
        stacklevel: Passed to :func:`warnings.warn`, counted from the caller.
    """
    usable: list[int] = []
    excluded: list[str] = []
    for i, freqs in enumerate(path.frequencies):
        if freqs is None:
            continue
        large = freqs[freqs < -imag_threshold]
        if large.size:
            listed = ", ".join(f"{f:.1f}" for f in large)
            excluded.append(f"s = {path.s[i]:+.4f} ([{listed}] cm^-1)")
            continue
        usable.append(i)
    if excluded and warn is not None:
        prefix, what = warn
        warnings.warn(
            f"{prefix}: path points with imaginary generalized frequencies above "
            f"the {imag_threshold:g} cm^-1 threshold are left out of {what}: "
            f"{'; '.join(excluded)}",
            stacklevel=stacklevel + 1,
        )
    return usable


def check_imaginary_modes(rule: str) -> None:
    """Raise ``ValueError`` unless ``rule`` is one of :data:`IMAGINARY_MODES`."""
    if rule not in IMAGINARY_MODES:
        raise ValueError(f"imaginary_modes: expected 'zero' or 'exclude', got {rule!r}")


def tunneling_points(
    path: ReactionPath,
    imag_threshold: float = DEFAULT_IMAG_THRESHOLD,
    rule: ImaginaryModes | str = "zero",
    *,
    warn: tuple[str, str] | None = None,
    stacklevel: int = 2,
) -> tuple[list[int], list[float]]:
    """The path points that ZCT and SCT use, and the zero-point energy of each.

    The rule decides what happens at a point with a generalized frequency
    below ``-imag_threshold`` cm⁻¹:

    - ``"zero"``: the point stays, and each such mode has a zero-point energy
      of zero. The points are all those with generalized frequencies.
    - ``"exclude"``: the point is left out. The points are those of
      :func:`usable_points`.

    All other modes count with the magnitude of their frequency, as in
    :func:`point_zpe`.

    Args:
        path: The minimum-energy path.
        imag_threshold: Imaginary-frequency threshold in cm⁻¹.
        rule: ``"zero"`` or ``"exclude"``.
        warn: As in :func:`usable_points`; used only by ``"exclude"``.
        stacklevel: Passed to :func:`warnings.warn`, counted from the caller.

    Returns:
        The indices of the points and their zero-point energies in hartree.

    Raises:
        ValueError: Unknown ``rule``.
    """
    check_imaginary_modes(rule)
    if rule == "exclude":
        points = usable_points(
            path, imag_threshold, warn=warn, stacklevel=stacklevel + 1
        )
    else:
        points = [i for i, f in enumerate(path.frequencies) if f is not None]
    zpe = []
    for i in points:
        freqs = cast(FloatArray, path.frequencies[i])
        zpe.append(point_zpe(freqs[freqs >= -imag_threshold]))
    return points, zpe


def point_zpe(frequencies: FloatArray) -> float:
    """Generalized ZPE of a usable point in hartree, from the frequency magnitudes.

    Summed as in ``StationaryPoint.zpe`` and ``ln_q_total``, so the transition
    state gives exactly the conventional TST barrier and rate.
    """
    return float(0.5 * np.sum(np.sort(np.abs(frequencies))) * CM1_TO_HARTREE)


def _variational_minimum(
    s: FloatArray,
    ln_rows: FloatArray,
    t: FloatArray,
    path: ReactionPath,
    label: str,
) -> tuple[FloatArray, FloatArray]:
    """s* and the minimum of each row of ln k over s, refined by a parabola.

    A minimum at a point with a neighbour on each side is refined by the
    parabola through the three points when it has a minimum between them. A
    minimum at the first or last point gives one warning per end, starting
    with ``label``.
    """
    s_star = np.empty_like(t)
    ln_star = np.empty_like(t)
    at_end: dict[int, list[float]] = {0: [], s.size - 1: []}
    for j, row in enumerate(ln_rows):
        i = int(np.argmin(row))
        s_star[j], ln_star[j] = s[i], row[i]
        if 0 < i < s.size - 1:
            vertex = _parabola_minimum(s[i - 1 : i + 2], row[i - 1 : i + 2])
            if vertex is not None:
                s_star[j], ln_star[j] = vertex
        for end, temps in at_end.items():
            if i == end:
                temps.append(float(t[j]))
    for end, temps in at_end.items():
        if temps:
            _warn_at_end(path, s, end, temps, label)
    return s_star, ln_star


def _generalized_si(
    reactants: tuple[StationaryPoint, ...],
    path: ReactionPath,
    t: FloatArray,
    imag_threshold: float,
    label: str,
    ln_optical: float = 0.0,
    *,
    warn: bool = True,
) -> tuple[FloatArray, FloatArray, list[int]]:
    """s, ln k^GT in molecule-based SI units, and indices of the usable points.

    ``ln_optical`` is the ln of the optical-isomer factor, added to every ln k^GT.
    """
    reference = sum(zpe_energy(sp) for sp in reactants)
    usable = usable_points(
        path,
        imag_threshold,
        warn=(label, "the variational search") if warn else None,
        stacklevel=3,
    )
    if not usable:
        raise ValueError(
            "path: no point has usable generalized frequencies; "
            f"{label} needs at least one"
        )
    columns: list[FloatArray] = []
    for i in usable:
        freqs = cast(FloatArray, path.frequencies[i])
        mol = path.molecules[i]
        nu = np.sort(np.abs(freqs))
        ln_q = (
            ln_q_trans_per_volume(mol, t)
            + ln_q_rot(mol, t)
            + ln_q_vib(nu, t)
            + ln_q_elec(mol, t)
        )
        barrier = point_energy(path, i) - reference
        columns.append(ln_optical + _ln_rate_si(ln_q, barrier, reactants, t))
    return np.array(path.s[usable]), np.stack(columns, axis=1), usable


def _parabola_minimum(x: FloatArray, y: FloatArray) -> tuple[float, float] | None:
    """Vertex of the parabola through three points, if it is a minimum in [x0, x2]."""
    f01 = (y[1] - y[0]) / (x[1] - x[0])
    f12 = (y[2] - y[1]) / (x[2] - x[1])
    a = (f12 - f01) / (x[2] - x[0])
    if not a > 0:
        return None
    xv = 0.5 * (x[0] + x[1]) - f01 / (2.0 * a)
    if not x[0] <= xv <= x[2]:
        return None
    yv = y[0] + f01 * (xv - x[0]) + a * (xv - x[0]) * (xv - x[1])
    return float(xv), float(yv)


def path_end_name(path: ReactionPath, first: bool) -> str:
    """Name of a path end: the reactant or product side, or its sign of s."""
    if path.oriented:
        return "reactant side" if first else "product side"
    return "s < 0 end" if first else "s > 0 end"


def widen_hint(path: ReactionPath, first: bool) -> str:
    """Advice for a result limited by one end of the path.

    Names the option that sets that end (``s_min`` for the s < 0 end, ``s_max``
    for the s > 0 end) rather than the syntax of any one interface. When the
    path stopped at a minimum on that side, a wider range cannot extend it,
    and the advice says so.
    """
    limit = "s_min" if first else "s_max"
    stop = path.stop_reactant if first else path.stop_product
    if stop == "minimum":
        return (
            "the path stopped at a minimum on that side, so a wider s range "
            f"({limit}) cannot extend it"
        )
    return f"widen the path's s range ({limit})"


def _warn_at_end(
    path: ReactionPath, s: FloatArray, end: int, temps: list[float], label: str
) -> None:
    first = end == 0
    side = path_end_name(path, first)
    listed = ", ".join(f"{v:g}" for v in temps)
    warnings.warn(
        f"{label}: at T = {listed} K the generalized rate is lowest at the "
        f"{'first' if first else 'last'} usable path point, on the {side} "
        f"(s = {s[end]:+.4f} bohr); the variational transition state may lie "
        f"beyond the path; {widen_hint(path, first)}",
        stacklevel=4,
    )


def _ln_optical(factor: float) -> float:
    """ln of an optical-isomer factor, which must be finite and > 0."""
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError(f"optical_factor: expected a finite value > 0, got {factor!r}")
    return float(np.log(factor))


def _delta_g(ln_k_si: FloatArray, t: FloatArray, n_reactants: int) -> FloatArray:
    """ΔG^GT,° in hartree from ln k^GT in molecule-based SI units, p° = 1 bar."""
    ln_standard = (n_reactants - 1) * np.log(sc.k * t / STANDARD_PRESSURE)
    return np.asarray(
        -BOLTZMANN_AU * t * (ln_k_si - np.log(sc.k * t / sc.h) - ln_standard)
    )


def _ln_rate_si(
    ln_q: FloatArray,
    barrier: float,
    reactants: Sequence[StationaryPoint],
    t: FloatArray,
) -> FloatArray:
    """ln[(k_B T/h) Q/ΠQ_R exp(-barrier/k_B T)] in molecule-based SI units.

    ``ln_q`` is the dividing surface's total partition function per unit
    volume, referenced to its zero-point level, and ``barrier`` its
    ZPE-corrected energy above the reactants' zero-point level, hartree.
    """
    return np.asarray(
        np.log(sc.k * t / sc.h)
        + ln_q
        - sum(ln_q_total(sp, t) for sp in reactants)
        - barrier / (BOLTZMANN_AU * t)
    )


def _to_reported_units(ln_k_si: FloatArray, n_reactants: int) -> tuple[FloatArray, str]:
    """Convert ln k from SI to s⁻¹ or cm³ molecule⁻¹ s⁻¹; return it and the unit."""
    if n_reactants == 2:
        return ln_k_si + _LN_M3_TO_CM3, BIMOLECULAR_UNITS
    return ln_k_si, UNIMOLECULAR_UNITS
