"""The Reaction facade: from geometry guesses to rate constants."""

from __future__ import annotations

import contextlib
import math
import numbers
import os
import threading
import warnings
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Literal, TypeVar, cast

import numpy as np
import numpy.typing as npt

from pyvtst.core.arrhenius import ArrheniusFit, _fit
from pyvtst.core.dual_level import (
    DEFAULT_POINTS,
    DualLevelResult,
    ISPECorrection,
    check_points,
    check_range,
    corrected_maximum,
    dual_level_path,
    dual_level_point,
    ispe_correction,
    select_points,
    unscaled_imaginary_frequency,
)
from pyvtst.core.dual_level import ispe_range as mapped_range
from pyvtst.core.elements import formula
from pyvtst.core.internals import (
    Internal,
    auto_internals,
    check_span,
    validate_internals,
)
from pyvtst.core.keys import cache_key
from pyvtst.core.level import LevelOfTheory
from pyvtst.core.mep import (
    COORDINATES,
    HESSIAN_STEP,
    METHODS,
    Coordinates,
    MEPPoint,
    Method,
    ReactionPath,
    StopReason,
    first_points,
    from_mass_scaled,
    generalized_zpe,
    mass_scale,
    orient,
    to_mass_scaled,
    trace_branch,
    transition_vector,
)
from pyvtst.core.molecule import Molecule
from pyvtst.core.partition import temperatures
from pyvtst.core.path_tunneling import PathTunnelingResult, path_tunneling
from pyvtst.core.rates import (
    CVTResult,
    check_imaginary_modes,
    cvt_rate,
    generalized_rate_at,
    optical_factor,
    path_degeneracy,
    tst_rate,
    zpe_energy,
)
from pyvtst.core.stationary import (
    StationaryPoint,
    check_character,
    check_freq_scale,
    species_label,
)
from pyvtst.core.tunneling import eckart, wigner
from pyvtst.core.units import HARTREE_TO_KCAL_PER_MOL
from pyvtst.core.variational import ICVTResult, MuVTResult, icvt_rate, muvt_rate
from pyvtst.core.vib import (
    curvilinear_generalized_modes,
    generalized_normal_modes,
    internal_basis,
    path_curvature,
)
from pyvtst.engines.cached import CachedEngine
from pyvtst.optimizers import GeometricOptimizer
from pyvtst.parallel import Limiter, SingleFlight, run_group
from pyvtst.ports.engine import Derivatives, Engine, EngineResult, check_derivatives
from pyvtst.ports.errors import ConvergenceError
from pyvtst.ports.optimizer import Optimizer
from pyvtst.ports.store import Store
from pyvtst.stores import open_store

FloatArray = npt.NDArray[np.float64]
T = TypeVar("T")

THEORIES = ("tst", "cvt", "icvt", "muvt")
VARIATIONAL = ("cvt", "icvt", "muvt")
TUNNELING = (None, "wigner", "eckart", "zct", "sct")
PATH_TUNNELING = ("zct", "sct")

DEFAULT_DS: dict[Method, float] = {"lqa": 0.01, "euler": 0.001}  # bohr
DEFAULT_HESSIAN_EVERY = 10
MAX_DS = 0.1  # bohr
_STOP_MEANING = {
    "minimum": "the gradient vanished (a minimum was reached)",
    "energy_rise": "the next step would raise the energy; try a smaller ds",
}


@dataclass(frozen=True)
class StationaryPoints:
    """The characterized stationary points of a reaction.

    Attributes:
        reactants: One or two reactant minima.
        ts: The transition state, a first-order saddle point.
        products: Product minima, or ``None`` when no products were given.
    """

    reactants: tuple[StationaryPoint, ...]
    ts: StationaryPoint
    products: tuple[StationaryPoint, ...] | None


@dataclass(frozen=True, eq=False)
class RateResult:
    """Rate constants of a reaction over a set of temperatures.

    Attributes:
        T: Temperatures in kelvin.
        k: Rate constants of ``theory`` including tunneling: ``k_tst * kappa``
            for ``"tst"``, and the variational rate constants (``cvt.k``,
            ``icvt.k`` or ``muvt.k``) times ``kappa`` otherwise.
        k_tst: Conventional TST rate constants without tunneling, for any
            theory, so ``cvt.k / k_tst`` is the variational effect. For a
            dual-level calculation with a path, the dividing surface is at the
            maximum of the corrected V_MEP, ``dual_level.s_tst``.
        kappa: Tunneling transmission coefficients (all 1 without tunneling).
            For ``"zct"`` and ``"sct"``, ``path_tunneling.kappa``.
        theory: The rate theory, ``"tst"``, ``"cvt"``, ``"icvt"`` or
            ``"muvt"``.
        tunneling: The tunneling correction, or ``None``.
        units: Unit of ``k`` and ``k_tst``: ``"s^-1"`` or
            ``"cm^3 molecule^-1 s^-1"``.
        barrier_kcal: The ZPE-corrected barrier ΔE₀‡ in kcal/mol.
        cvt: For ``"cvt"``, the variational details: rate constants without
            tunneling, s*(T), the path points used, k^GT(T, s) and
            ΔG^GT,°(T, s). ``None`` for the other theories.
        icvt: For ``"icvt"``, the ICVT details: rate constants without
            tunneling, s*(T), the path points used, k^IGT(T, s), the fraction
            F(T, s), E_th, V^AG and its s. ``None`` for the other theories.
        muvt: For ``"muvt"``, the µVT details: rate constants without
            tunneling, the energy grid, s*(E), the minimum sum of states,
            E_th, V^AG and its s. ``None`` for the other theories.
        path_tunneling: For ``"zct"`` and ``"sct"``, the tunneling details:
            E₀, V^AG and its s, the CAG factor, V_a^G and μ_eff/μ along the
            path, and P(E). ``None`` for the other tunneling corrections.
        dual_level: With a high-level engine, the LL and HL levels, the LL
            and HL energies of every species, both barriers and, for a
            calculation that uses a path, the ISPE nodes, s0, L, s_tst and the
            maximum of the corrected V_MEP. ``None``
            without a high level. ``barrier_kcal`` is then the HL barrier.

    All arrays have one value per temperature and are read-only.
    """

    T: FloatArray
    k: FloatArray
    k_tst: FloatArray
    kappa: FloatArray
    theory: str
    tunneling: str | None
    units: str
    barrier_kcal: float
    cvt: CVTResult | None = None
    path_tunneling: PathTunnelingResult | None = None
    icvt: ICVTResult | None = None
    muvt: MuVTResult | None = None
    dual_level: DualLevelResult | None = None

    def table(self) -> str:
        """Return a plain-text table, one row per T.

        Columns T, k_TST, kappa and k; for CVT and ICVT, T, s*, k_TST, k_CVT
        or k_ICVT, kappa and k; for µVT, T, k_TST, k_muVT, kappa and k.
        """
        k_tst = f"k_TST ({self.units})"
        k = f"k ({self.units})"
        s_star: FloatArray | None = None
        k_var: FloatArray | None = None
        name = ""
        if self.cvt is not None:
            s_star, k_var, name = self.cvt.s_star, self.cvt.k, "k_CVT"
        elif self.icvt is not None:
            s_star, k_var, name = self.icvt.s_star, self.icvt.k, "k_ICVT"
        elif self.muvt is not None:
            k_var, name = self.muvt.k, "k_muVT"
        k_var_head = f"{name} ({self.units})"
        width = max(len(k_tst), len(k_var_head) if k_var is not None else 0, 12)
        header = f"{'T (K)':>9}  "
        if s_star is not None:
            header += f"{'s* (bohr)':>9}  "
        header += f"{k_tst:>{width}}  "
        if k_var is not None:
            header += f"{k_var_head:>{width}}  "
        lines = [header + f"{'kappa':>10}  {k:>{width}}"]
        for i, t in enumerate(self.T):
            line = f"{float(t):>9.2f}  "
            if s_star is not None:
                line += f"{float(s_star[i]):>9.4f}  "
            line += f"{float(self.k_tst[i]):>{width}.4e}  "
            if k_var is not None:
                line += f"{float(k_var[i]):>{width}.4e}  "
            line += f"{float(self.kappa[i]):>10.4f}  {float(self.k[i]):>{width}.4e}"
            lines.append(line)
        return "\n".join(lines)

    def fit_arrhenius(self, model: str = "modified") -> ArrheniusFit:
        """Fit ``k`` over ``T`` to an Arrhenius form.

        Same as :func:`pyvtst.fit_arrhenius` on ``T`` and ``k``, with the fit's
        ``units`` set to this result's ``units``.

        Args:
            model: ``"arrhenius"`` or ``"modified"`` (default).

        Raises:
            ValueError: Unknown model, or fewer distinct temperatures than the
                model has parameters.
        """
        return _fit(self.T, self.k, model, self.units, stacklevel=3)


@dataclass
class _Shared:
    """Results that threads of one run share: single flights and species."""

    flights: SingleFlight = field(default_factory=SingleFlight)
    species: dict[str, StationaryPoint] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)


class _Limited(Engine):
    """A cached engine whose calls hold a slot of a limiter.

    A request that the cache answers takes no slot.
    """

    def __init__(self, engine: CachedEngine, limiter: Limiter) -> None:
        self._engine = engine
        self._limiter = limiter

    @property
    def level(self) -> LevelOfTheory:
        return self._engine.level

    def compute(self, mol: Molecule, *, derivatives: Derivatives) -> EngineResult:
        derivatives = check_derivatives(derivatives)
        stored = self._engine.lookup(mol, derivatives)
        if stored is not None:
            return stored
        with self._limiter.slot():
            return self._engine.compute(mol, derivatives=derivatives)


def check_jobs(jobs: object) -> int:
    """Return ``jobs`` if it is an integer of at least 1."""
    if isinstance(jobs, bool) or not isinstance(jobs, numbers.Integral) or jobs < 1:
        raise ValueError(f"jobs: must be an integer of at least 1, got {jobs!r}")
    return int(jobs)


def _warn_shifted_maximum(s_max: float, above_ts: float, *, usable: bool) -> None:
    """Say where the corrected maximum is, and where ``k_tst`` is evaluated."""
    then = (
        "conventional TST (k_tst) is evaluated there"
        if usable
        else "no usable path points surround it, so conventional TST (k_tst) "
        "stays at the transition state"
    )
    warnings.warn(
        f"dual level: the maximum of the corrected V_MEP is at s = {s_max:+.4f} "
        f"bohr, {above_ts:.2f} kcal/mol above its value at the transition state; "
        f"{then}; a variational theory (cvt, icvt or muvt) is recommended",
        stacklevel=3,
    )


class Reaction:
    """A gas-phase reaction: optimizes stationary points and computes rates.

    Args:
        reactants: One or two reactant molecules (a single molecule is
            accepted too).
        ts: A guess for the transition state.
        engine: Computes energies, gradients and Hessians.
        products: Product molecules, optional. With products, Eckart
            tunneling uses an asymmetric barrier; without, a symmetric one.
        optimizer: Locates minima and saddle points. Defaults to
            :class:`~pyvtst.optimizers.GeometricOptimizer`, built on first use.
        store: Where results are cached. ``None`` keeps them in memory for the
            life of this object; a path keeps them in an HDF5 file (created if
            missing, needs h5py), so later sessions reuse them; a store object
            is used as given. The engine is wrapped in
            :class:`~pyvtst.engines.CachedEngine` over this store, unless it
            already is a ``CachedEngine``, which then keeps its own store.
        high_level: A high-level engine for dual-level calculations, or
            ``None``. It is asked only for energies, at the optimized
            stationary points and at a few path points, and the low-level
            energies are corrected by interpolated single-point energies
            (ISPE); see :meth:`rates`. It is wrapped in a ``CachedEngine``
            over ``store`` like ``engine``.
        freq_scale: Frequency scale factor, finite and > 0. Every harmonic
            frequency of every species and every generalized frequency along
            the path, imaginary ones included, is multiplied by it, so ZPEs,
            partition functions, rate constants and tunneling all use scaled
            frequencies. It is not part of any cache key: a reaction with
            another factor on the same store reuses every engine result.
        jobs: The largest number of engine and optimizer calls of this
            reaction that run at the same time, an integer of at least 1. With
            more than 1, independent work runs in threads: the optimization
            and the Hessian of each species, the two branches of the path, the
            Hessians along the path and the high-level energies. The engines
            and optimizers must then be safe to call from several threads.
            Results do not depend on ``jobs``, and it is not part of any cache
            key. With ``"euler"`` paths and ``jobs`` above 1, the walk asks
            only for gradients and the Hessians come after it, which costs one
            more run for each Hessian point.

    Construction checks that reactants, transition state and products have
    the same elements and total charge, and makes no engine calls. A total
    spin that cannot be conserved gives a warning.

    Reaction-path degeneracy enters through the molecules' ``symmetry_number``
    and ``optical_isomers``: every rate constant gets the factor m‡ / Πm_R of
    the transition state over the reactants, so
    L = (prod sigma_R m‡) / (sigma‡ prod m_R); see :attr:`path_degeneracy`.
    Give a chiral transition state ``optical_isomers=2``, because its mirror
    image is a second path.

    Example::

        rxn = Reaction([h2, h], h3_guess, engine, store="h3.h5")
        result = rxn.rates([300, 500, 1000], tunneling="eckart")
        print(result.table())
    """

    def __init__(
        self,
        reactants: Molecule | Sequence[Molecule],
        ts: Molecule,
        engine: Engine,
        products: Sequence[Molecule] | None = None,
        optimizer: Optimizer | None = None,
        store: Store | str | os.PathLike[str] | None = None,
        freq_scale: float = 1.0,
        high_level: Engine | None = None,
        jobs: int = 1,
    ) -> None:
        scale = check_freq_scale(freq_scale)
        njobs = check_jobs(jobs)
        if high_level is not None and not isinstance(high_level, Engine):
            raise TypeError(
                "high_level: expected an Engine or None, got "
                f"{type(high_level).__name__}"
            )
        reacts = (reactants,) if isinstance(reactants, Molecule) else tuple(reactants)
        if not 1 <= len(reacts) <= 2:
            raise ValueError(
                f"reactants: expected one or two molecules, got {len(reacts)}"
            )
        prods = None if products is None else tuple(products)
        if prods is not None and not prods:
            raise ValueError("products: expected at least one molecule, or None")
        _check_balance(reacts, ts, "transition state")
        if prods is not None:
            _check_balance(reacts, prods, "products")
        _check_spin(reacts, ts, prods)

        self.reactants = reacts
        self.ts = ts
        self.products = prods
        self.store = open_store(store)
        cached = (
            engine
            if isinstance(engine, CachedEngine)
            else CachedEngine(engine, self.store)
        )
        self.engine: Engine = cached
        # Optimizations and path points hold engine results, so like the
        # engine's own records they are keyed by its identity.
        self._engine_id = cached.engine_id
        self._optimizer = optimizer
        self._freq_scale = scale
        self._points: StationaryPoints | None = None
        self.high_level: Engine | None = None
        if high_level is not None:
            self.high_level = (
                high_level
                if isinstance(high_level, CachedEngine)
                else CachedEngine(high_level, self.store)
            )
        self._hl_points: StationaryPoints | None = None
        self._optimize_lock = threading.RLock()
        self._hl_lock = threading.RLock()
        self._jobs = njobs
        self._limiter: Limiter | None = Limiter(njobs) if njobs > 1 else None
        self._shared = _Shared()
        self._set_engines()

    def _set_engines(self) -> None:
        """Build the engines that this reaction calls, with the limiter."""
        self._run_engine: Engine = self._limited(self.engine)
        self._run_high: Engine | None = (
            None if self.high_level is None else self._limited(self.high_level)
        )

    def _limited(self, engine: Engine) -> Engine:
        if self._limiter is None or not isinstance(engine, CachedEngine):
            return engine
        return _Limited(engine, self._limiter)

    def _slot(self) -> contextlib.AbstractContextManager[None]:
        """A slot of the limiter for one engine or optimizer call."""
        return (
            contextlib.nullcontext() if self._limiter is None else self._limiter.slot()
        )

    def _group(self, tasks: Sequence[Callable[[], T]]) -> list[T]:
        """Run independent tasks; see :func:`pyvtst.parallel.run_group`."""
        return run_group(tasks, jobs=self._jobs, limiter=self._limiter)

    def _share(self, jobs: int, limiter: Limiter | None, shared: _Shared) -> None:
        """Use another limit and shared results for the time of one run."""
        self._saved = (self._jobs, self._limiter, self._shared)
        self._jobs, self._limiter, self._shared = jobs, limiter, shared
        self._set_engines()

    def _unshare(self) -> None:
        self._jobs, self._limiter, self._shared = self._saved
        self._set_engines()

    @property
    def path_degeneracy(self) -> float:
        """The reaction-path degeneracy L = (prod sigma_R m‡) / (sigma‡ prod m_R).

        It comes from the symmetry numbers and optical isomers of the given
        molecules and makes no engine call. Rate constants contain it through
        the symmetry numbers in the partition functions and the factor
        m‡ / Πm_R.
        """
        return path_degeneracy(self.reactants, self.ts)

    @property
    def freq_scale(self) -> float:
        """The frequency scale factor, fixed at construction."""
        return self._freq_scale

    @property
    def optimizer(self) -> Optimizer:
        """The optimizer; the default one is built on first access."""
        if self._optimizer is None:
            self._optimizer = GeometricOptimizer()
        return self._optimizer

    def optimize(self) -> StationaryPoints:
        """Optimize and characterize every species; cached after the first call.

        Multi-atom reactants and products are optimized to minima and the
        transition-state guess to a first-order saddle point, then Hessians
        are computed at the optimized geometries. Single atoms get only an
        energy. Optimized geometries are kept in the store under a key of the
        input geometry, the level of theory, the engine and the optimizer
        settings.

        Raises:
            StationaryPointError: A reactant or product has an imaginary
                frequency, or the transition state has not exactly one.
            ConvergenceError: An optimization did not converge; the message
                starts with the species.
        """
        with self._optimize_lock:
            if self._points is None:
                self._points = self._optimized_species()
            return self._points

    def _optimized_species(self) -> StationaryPoints:
        """Characterize every species, as one group of independent tasks."""
        roles: list[tuple[Molecule, Literal["minimum", "saddle"], str]] = [
            (mol, "minimum", f"reactant {i}")
            for i, mol in enumerate(self.reactants, start=1)
        ]
        roles.append((self.ts, "saddle", "transition state"))
        if self.products is not None:
            roles.extend(
                (mol, "minimum", f"product {i}")
                for i, mol in enumerate(self.products, start=1)
            )
        found = self._group([partial(self._characterize, *role) for role in roles])
        n = len(self.reactants)
        products = None if self.products is None else tuple(found[n + 1 :])
        return StationaryPoints(tuple(found[:n]), found[n], products)

    def rates(
        self,
        T: npt.ArrayLike,
        theory: Literal["tst", "cvt", "icvt", "muvt"] | str = "tst",
        tunneling: Literal["wigner", "eckart", "zct", "sct"] | str | None = None,
        path: ReactionPath | None = None,
        high_level_points: int | Sequence[float] | None = None,
        ispe_range: float | None = None,
        imaginary_modes: Literal["zero", "exclude"] | str = "zero",
    ) -> RateResult:
        """Return rate constants at temperatures ``T`` (K), optimizing first.

        Args:
            T: A temperature or array of temperatures in kelvin, all > 0.
            theory: ``"tst"`` (conventional transition state theory),
                ``"cvt"`` (canonical variational TST along the minimum-energy
                path), ``"icvt"`` (improved CVT, which leaves out the states
                below the adiabatic threshold) or ``"muvt"`` (microcanonical
                variational TST). The threshold of ICVT and µVT is bounded from
                below by the products' zero-point level when products were
                given.
            tunneling: ``None``, ``"wigner"``, ``"eckart"``, ``"zct"``
                (zero-curvature tunneling) or ``"sct"`` (small-curvature
                tunneling). Wigner and Eckart are computed from the saddle
                point for every theory, so with the variational theories they
                do not follow the variational transition state. ZCT and SCT
                are computed along the path, and refer κ to s = 0 for
                ``"tst"`` and to s*(T) for ``"cvt"``; for ``"icvt"`` and
                ``"muvt"``, whose threshold is already V^AG, κ^CAG = 1.
            path: For ``"cvt"``, ``"icvt"``, ``"muvt"``, ``"zct"`` or
                ``"sct"``, the path to use, from
                :meth:`compute_mep`. When ``None``, :meth:`compute_mep` runs
                with its defaults (s from -0.5 to 0.5 bohr), which is free once
                stored. Pass a path to use a wider s range, another step size
                or other coordinates.
            high_level_points: With a high-level engine and a calculation
                that needs a path, where the path gets HL single points: an
                int n (n points on each side of the transition state, evenly
                spaced in s up to the end of that side) or a sequence of s
                values in bohr, each snapped to the nearest path point.
                ``None`` means 3.
            ispe_range: With a high-level engine and a calculation that needs
                a path, the range L (bohr) of the ISPE coordinate
                z = (2/π) arctan((s - s0)/L). ``None`` takes L from the
                low-level barrier and imaginary frequency.
            imaginary_modes: For ``"zct"`` and ``"sct"``, the rule for a path
                point where a generalized mode has an imaginary frequency
                beyond the threshold. ``"zero"`` keeps the point and gives the
                mode a zero-point energy of zero; ``"exclude"`` leaves the
                point out. Neither is rigorous: with ``"zero"``, a warning
                says that κ is not reliable when such points lie in the
                barrier region. The variational theories always leave such
                points out.

        With a high-level engine, the stationary points carry HL electronic
        energies (at the LL geometries, with LL frequencies), so the TST rate
        without a path, the barrier and the Eckart barriers are HL. With a
        path, the conventional TST rate ``k_tst`` is the generalized rate at
        s_max, the maximum of the corrected V_MEP, and ZCT and SCT for
        conventional TST refer to s_max; a warning says so when s_max is not
        the transition state. A calculation that needs
        a path uses the LL path with its energies corrected by interpolated
        single-point energies (ISPE): ΔV = E_HL - E_LL at the reactants,
        the products, the transition state and the ``high_level_points`` is
        interpolated in z. Such a calculation needs products. Wigner uses the
        LL imaginary frequency.

        For the variational theories, a variational transition state at either
        end of the path gives a warning that the path's s range should be
        widened. For ZCT and SCT, a path that ends before V_a^G falls to the
        reactants' or products' zero-point level gives a warning that κ is
        underestimated at low temperature; the default path is usually that
        short, so pass a wider one for accurate tunneling.

        Raises:
            ValueError: Unknown ``theory`` or ``tunneling``, invalid ``T``,
                unknown ``imaginary_modes`` or one that is not the default
                without ``"zct"`` or ``"sct"`` tunneling,
                ``high_level_points`` or ``ispe_range`` invalid, given without a
                high-level engine or for a calculation without a path, a
                dual-level path calculation without products,
                ``path`` given without a variational theory or ``"zct"`` or
                ``"sct"`` tunneling,
                or from another reaction or scale factor, an Eckart barrier
                that is not positive in both directions, or an adiabatic
                barrier that is not above the lowest tunneling energy.
        """
        t, needs_path = self._check_rate_args(
            T, theory, tunneling, path, high_level_points, ispe_range, imaginary_modes
        )

        ll_points = self.optimize()
        points = ll_points if self.high_level is None else self._dual_level_points()
        factor = optical_factor(points.reactants, points.ts)
        tst = tst_rate(points.reactants, points.ts, t, optical_factor=factor)
        cvt = None
        icvt = None
        muvt = None
        pt = None
        correction: ISPECorrection | None = None
        k_tst = np.array(tst.k)
        s_tst = 0.0
        v_max_kcal = None
        if needs_path:
            path = self._checked_path(path)
            if self.high_level is not None:
                correction = self._correction(path, high_level_points, ispe_range)
                path = self._corrected_path(path, correction)
                s_max, v_max = corrected_maximum(path)
                v_max_kcal = v_max * HARTREE_TO_KCAL_PER_MOL
                if s_max != 0.0:
                    k_at = generalized_rate_at(
                        points.reactants,
                        path,
                        t,
                        s_max,
                        points.ts.imag_threshold,
                        optical_factor=factor,
                    )
                    at_ts = float(path.v_mep[path.ts_index])
                    _warn_shifted_maximum(
                        s_max,
                        (v_max - at_ts) * HARTREE_TO_KCAL_PER_MOL,
                        usable=k_at is not None,
                    )
                    if k_at is not None:
                        k_tst, s_tst = k_at, s_max
        if theory in VARIATIONAL:
            path = cast(ReactionPath, path)
            threshold = points.ts.imag_threshold
            if theory == "cvt":
                cvt = cvt_rate(
                    points.reactants, path, t, threshold, optical_factor=factor
                )
            elif theory == "icvt":
                icvt = icvt_rate(
                    points.reactants,
                    path,
                    t,
                    threshold,
                    products=points.products,
                    optical_factor=factor,
                )
            else:
                muvt = muvt_rate(
                    points.reactants,
                    path,
                    t,
                    threshold,
                    products=points.products,
                    optical_factor=factor,
                )
        # optimize() checked that the transition state is a first-order saddle.
        nu = cast(float, points.ts.imaginary_frequency)
        if tunneling == "wigner":
            kappa = wigner(nu, t)
        elif tunneling == "eckart":
            v1 = tst.barrier_zpe
            v2 = v1
            if points.products is not None:
                v2 = zpe_energy(points.ts) - sum(zpe_energy(p) for p in points.products)
            kappa = eckart(v1, v2, nu, t)
        elif tunneling in PATH_TUNNELING:
            s_ref: FloatArray | float | None = s_tst
            if cvt is not None:
                s_ref = cvt.s_star
            elif theory in ("icvt", "muvt"):
                s_ref = None
            pt = path_tunneling(
                points.reactants,
                cast(ReactionPath, path),
                t,
                cast(Literal["zct", "sct"], tunneling),
                products=points.products,
                s_ref=s_ref,
                imag_threshold=points.ts.imag_threshold,
                # A variational theory has already warned about the points it
                # left out.
                warn_excluded=theory not in VARIATIONAL,
                imaginary_modes=imaginary_modes,
            )
            kappa = np.array(pt.kappa)
        else:
            kappa = np.ones_like(t)
        k_theory = k_tst
        for detail in (cvt, icvt, muvt):
            if detail is not None:
                k_theory = np.array(detail.k)
        k = k_theory * kappa
        for a in (t, k, k_tst, kappa):
            a.flags.writeable = False
        dual = None
        if self.high_level is not None:
            dual = replace(
                self._dual_level_result(ll_points, points, correction),
                s_tst=s_tst,
                v_max_kcal=v_max_kcal,
            )
        return RateResult(
            T=t,
            k=k,
            k_tst=k_tst,
            kappa=kappa,
            theory=theory,
            tunneling=tunneling,
            units=tst.units,
            barrier_kcal=tst.barrier_zpe * HARTREE_TO_KCAL_PER_MOL,
            cvt=cvt,
            path_tunneling=pt,
            icvt=icvt,
            muvt=muvt,
            dual_level=dual,
        )

    def _check_rate_args(
        self,
        T: npt.ArrayLike,
        theory: str,
        tunneling: str | None,
        path: ReactionPath | None,
        high_level_points: int | Sequence[float] | None,
        ispe_range: float | None,
        imaginary_modes: str = "zero",
    ) -> tuple[FloatArray, bool]:
        """Check the arguments of :meth:`rates` before any optimizer or engine call.

        Returns the checked temperatures and whether the calculation needs a
        path. Raises the same errors as :meth:`rates`.
        """
        if theory not in THEORIES:
            raise ValueError(
                f"theory: expected 'tst', 'cvt', 'icvt' or 'muvt', got {theory!r}"
            )
        if tunneling not in TUNNELING:
            raise ValueError(
                "tunneling: expected None, 'wigner', 'eckart', 'zct' or 'sct', got "
                f"{tunneling!r}"
            )
        check_imaginary_modes(imaginary_modes)
        if imaginary_modes != "zero" and tunneling not in PATH_TUNNELING:
            raise ValueError(
                'imaginary_modes: is used only with tunneling "zct" or "sct"'
            )
        needs_path = theory in VARIATIONAL or tunneling in PATH_TUNNELING
        if path is not None:
            if not needs_path:
                raise ValueError(
                    'path: is used only with theory "cvt", "icvt" or "muvt" or '
                    'tunneling "zct" or "sct"'
                )
            if not isinstance(path, ReactionPath):
                raise TypeError(
                    f"path: expected a ReactionPath, got {type(path).__name__}"
                )
        self._check_high_level(needs_path, high_level_points, ispe_range)
        t = temperatures(T)
        return t, needs_path

    def dual_level_path(
        self,
        path: ReactionPath | None = None,
        high_level_points: int | Sequence[float] | None = None,
        ispe_range: float | None = None,
    ) -> ReactionPath:
        """Return the path with its energies corrected by ISPE.

        This is the path that :meth:`rates` uses for a dual-level calculation
        with the same arguments; plot it or look at its ``table()``.

        Args:
            path: The low-level path, from :meth:`compute_mep`, checked as in
                :meth:`rates`. ``None`` runs :meth:`compute_mep` with its
                defaults.
            high_level_points: As in :meth:`rates`; ``None`` means 3.
            ispe_range: As in :meth:`rates`.

        Raises:
            ValueError: No high-level engine, no products, invalid
                ``high_level_points`` or ``ispe_range``, or a ``path`` that
                does not belong to this reaction.
        """
        if self.high_level is None:
            raise ValueError(
                "dual_level_path: needs a high-level engine (Reaction(high_level=...))"
            )
        if path is not None and not isinstance(path, ReactionPath):
            raise TypeError(f"path: expected a ReactionPath, got {type(path).__name__}")
        self._check_high_level(True, high_level_points, ispe_range)
        checked = self._checked_path(path)
        return self._corrected_path(
            checked, self._correction(checked, high_level_points, ispe_range)
        )

    def _check_high_level(
        self, needs_path: bool, points: object, length: object
    ) -> None:
        """Check the dual-level arguments before any optimizer or engine call."""
        given = points is not None or length is not None
        if given and self.high_level is None:
            raise ValueError(
                "high_level_points and ispe_range: are used only with a "
                "high-level engine (Reaction(high_level=...))"
            )
        if given and not needs_path:
            raise ValueError(
                "high_level_points and ispe_range: are used only with a "
                'calculation that needs a path: theory "cvt", "icvt" or "muvt" '
                'or tunneling "zct" or "sct"'
            )
        if points is not None:
            check_points(points)
        if length is not None:
            check_range(length)
        if self.high_level is not None and needs_path and self.products is None:
            raise ValueError(
                "dual-level path calculations need products: the ISPE correction "
                "needs high-level energies at both ends of the path; pass "
                "products to Reaction"
            )

    def _checked_path(self, path: ReactionPath | None) -> ReactionPath:
        """The default path, or ``path`` after checking it belongs here."""
        if path is None:
            return self.compute_mep()
        points = self.optimize()
        if path.molecules[path.ts_index] != points.ts.molecule:
            raise ValueError(
                "path: its transition state is not this reaction's optimized "
                "transition state; the path does not belong to this reaction"
            )
        if path.freq_scale != self._freq_scale:
            raise ValueError(
                f"path: its frequencies are scaled by {path.freq_scale}, "
                f"this reaction's by {self._freq_scale}; recompute the path "
                "for this reaction"
            )
        return path

    def _hl_energy(self, mol: Molecule) -> float:
        return cast(Engine, self._run_high).energy(mol)

    def _dual_level_points(self) -> StationaryPoints:
        """The optimized stationary points with HL electronic energies."""
        with self._hl_lock:
            if self._hl_points is None:
                ll = self.optimize()
                species = [*ll.reactants, ll.ts, *(ll.products or ())]
                energies = self._group(
                    [partial(self._hl_energy, sp.molecule) for sp in species]
                )
                found = [
                    dual_level_point(sp, energy)
                    for sp, energy in zip(species, energies, strict=True)
                ]
                n = len(ll.reactants)
                products = None if ll.products is None else tuple(found[n + 1 :])
                self._hl_points = StationaryPoints(tuple(found[:n]), found[n], products)
            return self._hl_points

    def _correction(
        self,
        path: ReactionPath,
        points: int | Sequence[float] | None,
        length: float | None,
    ) -> ISPECorrection:
        """The ISPE correction along ``path``; makes the HL path calls."""
        ll = self.optimize()
        # Selection checks the s values against the path before any HL call.
        chosen = select_points(path, DEFAULT_POINTS if points is None else points)
        nodes = sorted({*chosen, path.ts_index}, key=lambda i: float(path.s[i]))
        products = cast(tuple[StationaryPoint, ...], ll.products)
        s0, l_range = mapped_range(
            sum(r.energy for r in ll.reactants),
            ll.ts.energy,
            sum(p.energy for p in products),
            unscaled_imaginary_frequency(ll.ts),
            length,
        )
        # One group for every high-level energy, so all the jobs go out
        # together. The order of the calls is the order of the serial run:
        # the stationary points, then the path nodes.
        needed = [sp.molecule for sp in (*ll.reactants, ll.ts, *(ll.products or ()))]
        needed += [path.molecules[i] for i in nodes]
        self._group([partial(self._hl_energy, mol) for mol in needed])
        hl = self._dual_level_points()
        hl_products = cast(tuple[StationaryPoint, ...], hl.products)
        dv = [
            self._hl_energy(path.molecules[i]) - float(path.energies[i]) for i in nodes
        ]
        return ispe_correction(
            s0,
            l_range,
            sum(r.energy for r in hl.reactants) - sum(r.energy for r in ll.reactants),
            sum(p.energy for p in hl_products) - sum(p.energy for p in products),
            path.s[nodes],
            dv,
        )

    def _corrected_path(
        self, path: ReactionPath, correction: ISPECorrection
    ) -> ReactionPath:
        hl = self._dual_level_points()
        return dual_level_path(path, correction, sum(r.energy for r in hl.reactants))

    def _dual_level_result(
        self,
        ll: StationaryPoints,
        hl: StationaryPoints,
        correction: ISPECorrection | None,
    ) -> DualLevelResult:
        def barrier(points: StationaryPoints) -> float:
            v = zpe_energy(points.ts) - sum(zpe_energy(r) for r in points.reactants)
            return v * HARTREE_TO_KCAL_PER_MOL

        def energies(
            species: tuple[StationaryPoint, ...] | None,
        ) -> tuple[float, ...] | None:
            return None if species is None else tuple(sp.energy for sp in species)

        return DualLevelResult(
            ll_level=self.engine.level.key(),
            hl_level=cast(Engine, self.high_level).level.key(),
            ll_reactants=cast(tuple[float, ...], energies(ll.reactants)),
            hl_reactants=cast(tuple[float, ...], energies(hl.reactants)),
            ll_ts=ll.ts.energy,
            hl_ts=hl.ts.energy,
            ll_products=energies(ll.products),
            hl_products=energies(hl.products),
            barrier_ll_kcal=barrier(ll),
            barrier_hl_kcal=barrier(hl),
            correction=correction,
        )

    def compute_mep(
        self,
        s_min: float = -0.5,
        s_max: float = 0.5,
        ds: float | None = None,
        method: Literal["lqa", "euler"] | str = "lqa",
        hessian_every: int | None = None,
        coordinates: Literal["redundant", "cartesian"] | str = "redundant",
        internals: Sequence[Sequence[object]] | None = None,
    ) -> ReactionPath:
        """Trace the minimum-energy path through the transition state.

        The path is traced in mass-scaled coordinates (μ = 1 amu), so s is in
        bohr, with s = 0 at the transition state and s < 0 on the reactant
        side. Runs :meth:`optimize` first if needed. Every point is stored as
        soon as it is computed: a repeated call makes no engine calls, an
        interrupted call resumes from the last stored point, and a call with
        wider limits computes only the points beyond the stored ones.

        Args:
            s_min: Reactant-side limit in bohr, < 0.
            s_max: Product-side limit in bohr, > 0.
            ds: Step size in bohr, in (0, 0.1]. Defaults to 0.01 for
                ``"lqa"`` and 0.001 for ``"euler"``.
            method: ``"lqa"`` (Page-McIver local quadratic approximation, a
                Hessian at every point) or ``"euler"`` (steepest descent,
                gradient only, a Hessian every ``hessian_every`` points).
            hessian_every: For ``"euler"``, compute a Hessian every this many
                points, counting from the transition state. Defaults to 10.
            coordinates: Coordinates of the generalized frequencies:
                ``"redundant"`` (curvilinear, in redundant internal
                coordinates) or ``"cartesian"``. Cartesian frequencies carry
                the gradient times the curvature of straight-line motion, which
                on curved paths turns real bends imaginary.
            internals: For ``"redundant"``, the internal coordinates as
                ``("bond", i, j)``, ``("angle", i, j, k)``,
                ``("linear_bend", i, j, k)`` and ``("torsion", i, j, k, l)``
                tuples, with atom indices in the transition state's order.
                Generated from the optimized transition state when ``None``;
                see :func:`pyvtst.core.internals.auto_internals`. The same set
                is used at every point.

        Orientation needs the transition state's atoms in the same order, with
        the same elements and masses, as the reactants' atoms concatenated
        (and the products', when given). Otherwise the path is still computed
        but a warning says the sign of s is arbitrary. A side that stops
        before its limit (at a minimum, or because a step would go uphill)
        gives a warning.

        The path itself does not depend on ``coordinates`` or ``internals``:
        changing them recomputes the frequencies from stored Hessians, with no
        engine calls.

        Raises:
            ValueError: An argument is invalid, and nothing has been computed;
                or the internal coordinates do not span every internal motion
                at the transition state (before any path point is computed)
                or at a later point (naming its s).
        """
        lo, hi, step, every, meth = _mep_parameters(
            s_min, s_max, ds, method, hessian_every
        )
        coords, given = _coordinate_parameters(coordinates, internals, self.ts.n_atoms)
        points = self.optimize()
        ts = points.ts
        mol0 = ts.molecule
        used: tuple[Internal, ...] = ()
        if coords == "redundant":
            used = auto_internals(mol0) if given is None else given
            check_span(mol0, used, " at the transition state")
        tv = transition_vector(ts)
        sign = orient(
            mol0,
            tv,
            [r.molecule for r in points.reactants],
            None if points.products is None else [p.molecule for p in points.products],
        )
        if sign is None:
            warnings.warn(
                "the transition state's atoms do not match the reactants' (or "
                "products') atoms in element, mass and order; the path is not "
                "oriented and the sign of s is arbitrary",
                stacklevel=2,
            )
        product_branch = "minus" if sign == -1 else "plus"
        level = self.engine.level
        if meth == "euler":
            prefix = cache_key(
                "mep",
                mol0,
                level,
                method=meth,
                ds=step,
                hessian_every=every,
                engine=self._engine_id,
            )
        else:
            prefix = cache_key(
                "mep",
                mol0,
                level,
                method=meth,
                ds=step,
                engine=self._engine_id,
            )
        scale = mass_scale(mol0)
        x0 = to_mass_scaled(mol0, mol0.coords)
        ts_hessian, first = self._first_points(mol0, x0, tv, step)
        start = MEPPoint(0, x0, ts.energy, np.zeros_like(x0), ts_hessian)

        # An Euler walk with several jobs asks for gradients only. The Hessians
        # come after the walk, in one group of independent calls.
        defer = meth == "euler" and self._jobs > 1

        def make_compute(
            raw: dict[int, _PointRecord],
        ) -> Callable[[int, FloatArray], MEPPoint]:
            def compute(index: int, x: FloatArray) -> MEPPoint:
                mol = mol0.replace(coords=from_mass_scaled(mol0, x))
                wanted = index % every == 0 and not defer
                result = self._run_engine.compute(
                    mol, derivatives="hessian" if wanted else "gradient"
                )
                energy, gradient = result.energy, result.require("gradient")
                hessian = result.require("hessian") if wanted else None
                raw[index] = _PointRecord(index, mol, energy, gradient)
                return MEPPoint(
                    index,
                    to_mass_scaled(mol0, mol.coords),
                    energy,
                    gradient.reshape(-1) / scale,
                    None if hessian is None else hessian / np.outer(scale, scale),
                )

            return compute

        def basis(x: FloatArray) -> FloatArray:
            return internal_basis(mol0.replace(coords=from_mass_scaled(mol0, x)))

        def trace(
            branch: str, direction: float
        ) -> tuple[list[_PointRecord], StopReason]:
            # Each branch keeps its own records: the point numbers repeat.
            raw: dict[int, _PointRecord] = {}
            limit = hi if branch == product_branch else -lo
            return self._trace_stored(
                f"{prefix}/{branch}",
                mol0,
                start,
                first[direction],
                make_compute(raw),
                raw,
                ds=step,
                n_max=round(limit / step),
                method=meth,
                basis=basis if meth == "lqa" else None,
            )

        sides = (("minus", -1.0), ("plus", 1.0))
        traced = self._group([partial(trace, *side) for side in sides])
        branches = {side[0]: found for side, found in zip(sides, traced, strict=True)}

        reactant_branch = "plus" if product_branch == "minus" else "minus"
        reactant, stop_reactant = branches[reactant_branch]
        product, stop_product = branches[product_branch]
        for side, records, reason, limit in (
            ("reactant", reactant, stop_reactant, lo),
            ("product", product, stop_product, hi),
        ):
            if reason != "s_limit":
                reached = math.copysign(len(records) * step, limit)
                warnings.warn(
                    f"MEP: the {side} side stopped at s = {reached:+.4f} bohr, "
                    f"before the requested {limit:+.4f}: {reason}, "
                    f"{_STOP_MEANING[reason]}",
                    stacklevel=2,
                )

        ts_record = _PointRecord(0, mol0, ts.energy, self._run_engine.gradient(mol0))
        ordered = [*reversed(reactant), ts_record, *product]
        if defer:
            self._group(
                [
                    partial(self._run_engine.hessian, r.molecule)
                    for r in ordered
                    if r.index % every == 0
                ]
            )
        s = np.array(
            [-r.index * step for r in reversed(reactant)]
            + [0.0]
            + [r.index * step for r in product]
        )
        frequencies: list[FloatArray | None] = []
        curvature: list[FloatArray | None] = []
        zpe = np.full(len(ordered), np.nan)
        imaginary: list[str] = []
        for i, record in enumerate(ordered):
            if record.index % every:
                frequencies.append(None)
                curvature.append(None)
                continue
            hessian = self._run_engine.hessian(record.molecule)
            gradient = None if record.index == 0 else record.gradient
            ts_mode = ts.modes[0] if ts.modes is not None else None
            if coords == "redundant":
                freqs, modes = curvilinear_generalized_modes(
                    record.molecule,
                    hessian,
                    used,
                    gradient,
                    ts_mode,
                    reference=mol0,
                    where=f" at s = {s[i]:+.4f} bohr",
                )
            else:
                freqs, modes = generalized_normal_modes(
                    record.molecule, hessian, gradient, ts_mode
                )
            curvature.append(
                None
                if gradient is None
                else path_curvature(record.molecule, hessian, gradient, modes)
            )
            freqs = freqs * self._freq_scale
            frequencies.append(freqs)
            zpe[i] = generalized_zpe(freqs, ts.imag_threshold)
            large = freqs[freqs < -ts.imag_threshold]
            if record.index and large.size:
                listed = ", ".join(f"{f:.1f}" for f in large)
                imaginary.append(f"s = {s[i]:+.4f} ([{listed}] cm^-1)")
        if imaginary:
            hint = ""
            if coords == "cartesian":
                hint = (
                    "; Cartesian generalized frequencies are often spuriously "
                    'imaginary on curved paths; set coordinates to "redundant"'
                )
            warnings.warn(
                "MEP: imaginary generalized frequencies above the "
                f"{ts.imag_threshold:g} cm^-1 threshold, excluded from the "
                f"zero-point energy, at {'; '.join(imaginary)}{hint}",
                stacklevel=2,
            )
        return ReactionPath(
            s=s,
            molecules=tuple(r.molecule for r in ordered),
            energies=np.array([r.energy for r in ordered]),
            gradients=np.array([r.gradient for r in ordered]),
            frequencies=tuple(frequencies),
            zpe=zpe,
            reference_energy=sum(r.energy for r in points.reactants),
            reference_zpe_energy=sum(zpe_energy(r) for r in points.reactants),
            ts_index=len(reactant),
            method=meth,
            ds=step,
            stop_reactant=stop_reactant,
            stop_product=stop_product,
            oriented=sign is not None,
            coordinates=coords,
            internals=used,
            freq_scale=self._freq_scale,
            curvature=tuple(curvature),
        )

    def _first_points(
        self, mol0: Molecule, x0: FloatArray, tv: FloatArray, ds: float
    ) -> tuple[FloatArray, dict[float, FloatArray]]:
        """Return the saddle point's Hessian and the first point of each side.

        Both are mass-scaled. The points need the Hessians on the two sides of
        the saddle point along the transition vector, which cost two engine
        calls once.
        """
        scale = mass_scale(mol0)
        sides = [
            mol0.replace(coords=from_mass_scaled(mol0, x0 + sign * HESSIAN_STEP * tv))
            for sign in (1.0, -1.0)
        ]
        hessian, plus, minus = (
            h / np.outer(scale, scale)
            for h in self._group(
                [partial(self._run_engine.hessian, m) for m in (mol0, *sides)]
            )
        )
        first_plus, first_minus, corrected = first_points(
            x0,
            self._run_engine.gradient(mol0).reshape(-1) / scale,
            hessian,
            plus,
            minus,
            tv,
            ds,
            internal_basis(mol0),
        )
        if not corrected:
            warnings.warn(
                "MEP: the gradient that remains at the transition state is too "
                "large to correct the first points of the path, so the curvature "
                "near s = 0 and SCT are less accurate; optimize the saddle point "
                "more tightly",
                stacklevel=3,
            )
        return hessian, {1.0: first_plus, -1.0: first_minus}

    def _trace_stored(
        self,
        branch_key: str,
        mol0: Molecule,
        start: MEPPoint,
        first_x: FloatArray,
        compute: Callable[[int, FloatArray], MEPPoint],
        raw: dict[int, _PointRecord],
        *,
        ds: float,
        n_max: int,
        method: Method,
        basis: Callable[[FloatArray], FloatArray] | None,
    ) -> tuple[list[_PointRecord], StopReason]:
        """Trace one branch from its stored points, storing each new point.

        ``compute`` puts the Cartesian record of every point it computes in
        ``raw``, so exactly what the engine returned is stored.
        """
        stored = self._stored_points(branch_key, mol0, ds)
        new: list[_PointRecord] = []

        def on_point(p: MEPPoint) -> None:
            record = raw[p.index]
            self.store.put(f"{branch_key}/{p.index:06d}", record.as_record(ds))
            new.append(record)

        traced, reason = trace_branch(
            start,
            first_x,
            compute,
            ds=ds,
            n_max=n_max,
            method=method,
            existing=[r.point(mol0) for r in stored],
            on_point=on_point,
            basis=basis,
        )
        return (stored + new)[: len(traced)], reason

    def _stored_points(
        self, branch_key: str, mol0: Molecule, ds: float
    ) -> list[_PointRecord]:
        """Return the valid stored points of a branch, up to the first bad one."""
        points: list[_PointRecord] = []
        for key in self.store.keys(f"{branch_key}/"):
            index = len(points) + 1
            if key != f"{branch_key}/{index:06d}":
                break
            record = self.store.get(key)
            if record is None:
                break
            point = _PointRecord.read(record, index, mol0, ds)
            if point is None:
                break
            points.append(point)
        return points

    def _characterize(
        self, guess: Molecule, kind: Literal["minimum", "saddle"], role: str
    ) -> StationaryPoint:
        """Optimize ``guess`` and compute its Hessian, once for each run.

        Threads of one run that ask for the same species wait for the first
        one, also in other channels, so each species is computed once.
        """
        shared = self._shared
        key = cache_key(
            f"species/{kind}",
            guess,
            self.engine.level,
            optimizer="" if guess.n_atoms == 1 else self.optimizer.key(),
            engine=self._engine_id,
            freq_scale=self._freq_scale,
            store=id(self.store),
            # Not in the molecule key, but part of the shared point.
            levels=str(guess.effective_levels),
            symmetry_number=guess.symmetry_number,
            optical_isomers=guess.optical_isomers,
        )

        def lookup() -> StationaryPoint | None:
            with shared.lock:
                return shared.species.get(key)

        def compute() -> StationaryPoint:
            sp = self._computed_species(guess, kind, role)
            with shared.lock:
                shared.species[key] = sp
            return sp

        return shared.flights.run(key, lookup, compute)

    def _computed_species(
        self, guess: Molecule, kind: Literal["minimum", "saddle"], role: str
    ) -> StationaryPoint:
        label = species_label(guess, role)
        if guess.n_atoms == 1:
            return StationaryPoint.from_frequencies(
                guess,
                self._run_engine.energy(guess),
                [],
                freq_scale=self._freq_scale,
            )
        mol, energy = self._optimized(guess, kind, label)
        sp = StationaryPoint.from_hessian(
            mol, energy, self._run_engine.hessian(mol), freq_scale=self._freq_scale
        )
        check_character(sp, kind, label)
        return sp

    def _optimized(
        self, guess: Molecule, kind: Literal["minimum", "saddle"], label: str
    ) -> tuple[Molecule, float]:
        """Return the optimized molecule and energy, from the store if there."""
        optimizer = self.optimizer
        key = cache_key(
            "opt/min" if kind == "minimum" else "opt/saddle",
            guess,
            self.engine.level,
            optimizer=optimizer.key(),
            engine=self._engine_id,
        )
        record = self.store.get(key)
        if record is not None:
            hit = _from_record(guess, record)
            if hit is not None:
                return hit
        try:
            with self._slot():
                if kind == "minimum":
                    result = optimizer.minimize(guess, self._run_engine)
                else:
                    result = optimizer.saddle(guess, self._run_engine)
        except ConvergenceError as exc:
            raise ConvergenceError(f"{label}: {exc}", exc.last_molecule) from exc
        mol = guess.replace(coords=result.molecule.coords)
        energy = float(result.energy)
        self.store.put(
            key,
            {
                "coords": np.array(mol.coords),
                "energy": energy,
                "n_iterations": int(result.n_iterations),
            },
        )
        return mol, energy


@dataclass(frozen=True, eq=False)
class _PointRecord:
    """A stored MEP point: Cartesian geometry, energy and gradient."""

    index: int
    molecule: Molecule
    energy: float
    gradient: FloatArray

    def point(self, mol0: Molecule) -> MEPPoint:
        scale = mass_scale(mol0)
        return MEPPoint(
            self.index,
            to_mass_scaled(mol0, self.molecule.coords),
            self.energy,
            self.gradient.reshape(-1) / scale,
        )

    def as_record(self, ds: float) -> dict[str, np.ndarray | float]:
        return {
            "coords": np.array(self.molecule.coords),
            "energy": self.energy,
            "gradient": np.array(self.gradient),
            "s": self.index * ds,
        }

    @classmethod
    def read(
        cls, record: Mapping[str, object], index: int, mol0: Molecule, ds: float
    ) -> _PointRecord | None:
        coords, energy = record.get("coords"), record.get("energy")
        gradient, s = record.get("gradient"), record.get("s")
        shape = (mol0.n_atoms, 3)
        if not (
            isinstance(coords, np.ndarray)
            and isinstance(gradient, np.ndarray)
            and isinstance(energy, float)
            and isinstance(s, float)
            and coords.shape == shape
            and gradient.shape == shape
            and np.all(np.isfinite(gradient))
            and math.isfinite(energy)
            and abs(s - index * ds) <= 1e-12
        ):
            return None
        try:
            mol = mol0.replace(coords=coords)
        except ValueError:
            return None
        return cls(index, mol, energy, np.array(gradient, dtype=np.float64))


def _mep_parameters(
    s_min: object,
    s_max: object,
    ds: object,
    method: object,
    hessian_every: object,
) -> tuple[float, float, float, int, Method]:
    """Validate compute_mep arguments; return them with defaults filled in."""
    if method not in METHODS:
        raise ValueError(f"method: expected 'lqa' or 'euler', got {method!r}")
    meth: Method = method
    lo = _real(s_min, "s_min")
    if not lo < 0:
        raise ValueError(f"s_min: must be negative, got {lo}")
    hi = _real(s_max, "s_max")
    if not hi > 0:
        raise ValueError(f"s_max: must be positive, got {hi}")
    step = DEFAULT_DS[meth] if ds is None else _real(ds, "ds")
    if not 0 < step <= MAX_DS:
        raise ValueError(f"ds: must be in (0, {MAX_DS}] bohr, got {step}")
    if hessian_every is None:
        every = DEFAULT_HESSIAN_EVERY if meth == "euler" else 1
    elif (
        isinstance(hessian_every, bool)
        or not isinstance(hessian_every, numbers.Integral)
        or hessian_every < 1
    ):
        raise ValueError(
            f"hessian_every: must be a positive integer, got {hessian_every!r}"
        )
    else:
        every = int(hessian_every)
    if meth == "lqa" and every != 1:
        raise ValueError(
            "hessian_every: LQA needs a Hessian at every point; set method to "
            '"euler" for sparse Hessians'
        )
    return lo, hi, step, every, meth


def _coordinate_parameters(
    coordinates: object, internals: Sequence[Sequence[object]] | None, n_atoms: int
) -> tuple[Coordinates, tuple[Internal, ...] | None]:
    """Validate compute_mep's coordinate arguments."""
    if coordinates not in COORDINATES:
        raise ValueError(
            f"coordinates: expected 'redundant' or 'cartesian', got {coordinates!r}"
        )
    coords: Coordinates = coordinates
    if internals is None:
        return coords, None
    if coords == "cartesian":
        raise ValueError(
            'internals: only used with coordinates "redundant"; leave internals '
            "unset for Cartesian frequencies"
        )
    return coords, validate_internals(internals, n_atoms)


def _real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name}: expected a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name}: must be finite, got {number}")
    return number


def _from_record(
    guess: Molecule, record: Mapping[str, object]
) -> tuple[Molecule, float] | None:
    coords, energy = record.get("coords"), record.get("energy")
    if not isinstance(coords, np.ndarray) or not isinstance(energy, float):
        return None
    try:
        return guess.replace(coords=coords), energy
    except ValueError:
        return None


def _check_balance(
    reactants: tuple[Molecule, ...],
    other: Molecule | tuple[Molecule, ...],
    name: str,
) -> None:
    others = (other,) if isinstance(other, Molecule) else other
    left = [s for m in reactants for s in m.symbols]
    right = [s for m in others for s in m.symbols]
    if Counter(left) != Counter(right):
        raise ValueError(
            f"element composition differs: reactants {formula(left)}, "
            f"{name} {formula(right)}"
        )
    q_left = sum(m.charge for m in reactants)
    q_right = sum(m.charge for m in others)
    if q_left != q_right:
        raise ValueError(f"total charge differs: reactants {q_left}, {name} {q_right}")


def _check_spin(
    reactants: tuple[Molecule, ...],
    ts: Molecule,
    products: tuple[Molecule, ...] | None,
) -> None:
    """Warn when the TS multiplicity cannot couple from reactants or products."""
    for name, group in (("reactants", reactants), ("products", products)):
        if group is None:
            continue
        allowed = _coupled_multiplicities([m.mult for m in group])
        if ts.mult not in allowed:
            listed = ", ".join(str(m) for m in sorted(allowed))
            warnings.warn(
                f"total spin is not conserved: the {name} can couple to "
                f"multiplicities {listed}, but the transition state has {ts.mult}",
                stacklevel=3,
            )


def _coupled_multiplicities(mults: list[int]) -> set[int]:
    """Multiplicities 2S + 1 reachable by coupling the spins of ``mults``."""
    allowed = {1}
    for m in mults:
        allowed = {c for a in allowed for c in range(abs(a - m) + 1, a + m, 2)}
    return allowed
