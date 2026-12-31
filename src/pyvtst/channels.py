"""Rate constants of a reaction with several channels from the same reactants.

Each channel is a :class:`~pyvtst.Reaction` with its own transition state.
:class:`MultiChannelReaction` checks that the channels share their reactants
and settings, and :class:`MultiChannelResult` gives the total rate constant,
the rate constant of each channel and the branching ratios.
"""

from __future__ import annotations

import itertools
import re
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from pyvtst.core.arrhenius import ArrheniusFit, MultiArrheniusFit, _fit
from pyvtst.core.molecule import Molecule
from pyvtst.core.stationary import StationaryPoint, species_label
from pyvtst.engines.cached import CachedEngine
from pyvtst.parallel import Limiter, run_group
from pyvtst.reaction import (
    PATH_TUNNELING,
    VARIATIONAL,
    RateResult,
    Reaction,
    StationaryPoints,
    _Shared,
    check_jobs,
)

FloatArray = npt.NDArray[np.float64]

NAME_RULE: Final = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")
"""A channel name starts with a letter and has only letters, digits, _ and -."""

ENERGY_TOLERANCE: Final = 1e-6
"""Largest energy difference, hartree, of two species that agree."""

FREQUENCY_TOLERANCE: Final = 1.0
"""Largest difference of each sorted frequency, cm⁻¹, of two species that agree."""

OPTIONS: Final = (
    "theory",
    "tunneling",
    "path",
    "high_level_points",
    "ispe_range",
    "imaginary_modes",
)
"""The options of :meth:`MultiChannelReaction.rates` that a channel can replace."""


def check_name(name: object) -> str:
    """Return ``name`` if it follows the channel name rule.

    Raises:
        ValueError: ``name`` is not a string that follows the rule.
    """
    if not isinstance(name, str) or NAME_RULE.fullmatch(name) is None:
        raise ValueError(
            f"channel name {name!r}: a name starts with a letter and has only "
            "letters, digits, '_' and '-'"
        )
    return name


@dataclass(frozen=True, eq=False)
class MultiChannelResult:
    """Rate constants of several channels and their sum.

    Attributes:
        T: Temperatures in kelvin.
        k: The total rate constant, the sum of the channels' ``k``.
        units: Unit of ``k``, the same for every channel.
        channels: Read-only mapping from each channel name, in channel order,
            to its :class:`~pyvtst.RateResult`.
        branching: Read-only mapping from each channel name to its ``k``
            divided by the total ``k``.

    All arrays have one value per temperature and are read-only.
    """

    T: FloatArray
    k: FloatArray
    units: str
    channels: Mapping[str, RateResult]
    branching: Mapping[str, FloatArray]

    @classmethod
    def _from_results(cls, results: Mapping[str, RateResult]) -> MultiChannelResult:
        """Add the channel results, which must share their temperatures and unit.

        Only :meth:`MultiChannelReaction.rates` calls this, after its checks
        of the reactants.

        Raises:
            ValueError: No results, or results with other temperatures or units.
        """
        ordered = dict(results)
        if not ordered:
            raise ValueError("results: expected at least one channel result")
        first_name, first = next(iter(ordered.items()))
        for name, result in ordered.items():
            if not np.array_equal(result.T, first.T):
                raise ValueError(
                    f"channel {name!r}: its temperatures differ from those of "
                    f"channel {first_name!r}"
                )
            if result.units != first.units:
                raise ValueError(
                    f"channel {name!r}: its unit {result.units!r} differs from "
                    f"{first.units!r} of channel {first_name!r}"
                )
        t = np.array(first.T)
        total = np.sum([np.asarray(r.k) for r in ordered.values()], axis=0)
        branching = {name: np.asarray(r.k) / total for name, r in ordered.items()}
        for a in (t, total, *branching.values()):
            a.flags.writeable = False
        return cls(
            T=t,
            k=total,
            units=first.units,
            channels=MappingProxyType(ordered),
            branching=MappingProxyType(branching),
        )

    def table(self) -> str:
        """Return a plain-text table, one row per T.

        The first line gives the unit of k. The columns are T, ``k_<name>`` for
        each channel, the total ``k`` and ``f_<name>``, the branching ratio of
        each channel.
        """
        names = list(self.channels)
        k_heads = [f"k_{name}" for name in names] + ["k"]
        f_heads = [f"f_{name}" for name in names]
        k_width = max(12, *(len(h) for h in k_heads))
        f_width = max(10, *(len(h) for h in f_heads))
        header = f"{'T (K)':>9}  " + "  ".join(f"{h:>{k_width}}" for h in k_heads)
        header += "  " + "  ".join(f"{h:>{f_width}}" for h in f_heads)
        lines = [f"k in {self.units}", header]
        for i, t in enumerate(self.T):
            values = [float(self.channels[n].k[i]) for n in names] + [float(self.k[i])]
            line = f"{float(t):>9.2f}  "
            line += "  ".join(f"{v:>{k_width}.4e}" for v in values)
            line += "  " + "  ".join(
                f"{float(self.branching[n][i]):>{f_width}.4f}" for n in names
            )
            lines.append(line)
        return "\n".join(lines)

    def fit_arrhenius(self, model: str = "modified") -> ArrheniusFit:
        """Fit the total ``k`` over ``T`` to an Arrhenius form.

        Same as :func:`pyvtst.fit_arrhenius` on ``T`` and ``k``, with the fit's
        ``units`` set to this result's ``units``.

        Raises:
            ValueError: Unknown model, or fewer distinct temperatures than the
                model has parameters.
        """
        return _fit(self.T, self.k, model, self.units, stacklevel=3)

    def fit_channels(self, model: str = "modified") -> MultiArrheniusFit:
        """Fit each channel's ``k`` over ``T``, and return the sum of the fits.

        Each channel fit is the same as that channel's
        ``RateResult.fit_arrhenius(model)`` and gives its own poor-fit warning.
        The deviation of the sum is measured against the total ``k``.
        """
        # A plain loop: on Python 3.11 a comprehension has its own frame, and
        # the poor-fit warning must point at the caller.
        fits: dict[str, ArrheniusFit] = {}
        for name, result in self.channels.items():
            fits[name] = _fit(self.T, result.k, model, self.units, stacklevel=3)
        return MultiArrheniusFit.from_fits(fits, self.T, self.k)


class MultiChannelReaction:
    """A reaction with several channels from the same reactants.

    Add one :class:`~pyvtst.Reaction` for each channel with
    :meth:`add_channel`. The first channel sets the reactants, the frequency
    scale factor, the engine and the high-level engine; each later channel
    must have the same. The store, the optimizer, the transition state and the
    products can differ. A shared store lets the channels reuse one
    optimization of the reactants.

    Args:
        jobs: The largest number of engine and optimizer calls that run at the
            same time over all the channels during :meth:`rates`, an integer
            of at least 1. With more than 1, the channels run in threads, and
            a species that several channels share is computed once. During
            that call the ``jobs`` of each channel's ``Reaction`` does not
            apply. The engines and optimizers must be safe to call from
            several threads. Results do not depend on ``jobs``.

    The sum of the channels is correct for parallel, irreversible channels
    from the same reactants at the high-pressure limit. It does not describe
    an adduct that dissociates back to the reactants, falloff or a
    pre-reactive complex.

    Example::

        system = MultiChannelReaction()
        system.add_channel("addition", Reaction([benzene, oh], ts_add, engine))
        system.add_channel("abstraction", Reaction([benzene, oh], ts_abs, engine))
        total = system.rates(
            T, theory="cvt", overrides={"addition": {"theory": "muvt"}}
        )
        print(total.table())
    """

    def __init__(self, *, jobs: int = 1) -> None:
        self._channels: dict[str, Reaction] = {}
        self._jobs = check_jobs(jobs)

    @property
    def names(self) -> tuple[str, ...]:
        """The channel names, in the order of the :meth:`add_channel` calls."""
        return tuple(self._channels)

    def __len__(self) -> int:
        return len(self._channels)

    def __getitem__(self, name: str) -> Reaction:
        try:
            return self._channels[name]
        except KeyError:
            raise KeyError(
                f"no channel {name!r}; the channels are {list(self._channels)}"
            ) from None

    def add_channel(self, name: str, reaction: Reaction) -> None:
        """Add ``reaction`` as the channel ``name``; make no engine calls.

        Raises:
            ValueError: An invalid name, a name in use, a ``Reaction`` that is
                already a channel, or a ``Reaction`` whose reactants, frequency
                scale factor, engine or high-level engine differ from the
                first channel's.
            TypeError: ``reaction`` is not a ``Reaction``.
        """
        check_name(name)
        if not isinstance(reaction, Reaction):
            raise TypeError(
                f"channel {name!r}: expected a Reaction, got {type(reaction).__name__}"
            )
        if name in self._channels:
            raise ValueError(f"channel {name!r}: the name is already in use")
        for other, rxn in self._channels.items():
            if rxn is reaction:
                raise ValueError(
                    f"channel {name!r}: this Reaction is already channel {other!r}"
                )
        if self._channels:
            first_name, first = next(iter(self._channels.items()))
            _check_shared(name, reaction, first_name, first)
        self._channels[name] = reaction

    def rates(
        self,
        T: npt.ArrayLike,
        theory: str = "tst",
        tunneling: str | None = None,
        high_level_points: int | Sequence[float] | None = None,
        ispe_range: float | None = None,
        overrides: Mapping[str, Mapping[str, Any]] | None = None,
        imaginary_modes: str = "zero",
    ) -> MultiChannelResult:
        """Return the rate constants of every channel and their sum.

        Args:
            T: A temperature or array of temperatures in kelvin, all > 0.
            theory: The theory of every channel, as in :meth:`Reaction.rates`.
            tunneling: The tunneling correction of every channel.
            high_level_points: With a high-level engine, the HL points of every
                channel whose calculation needs a path.
            ispe_range: With a high-level engine, the ISPE range of every
                channel whose calculation needs a path.
            overrides: For each channel that needs other options, a mapping of
                ``theory``, ``tunneling``, ``path``, ``high_level_points``,
                ``ispe_range`` and ``imaginary_modes`` that replace the shared
                values for that channel.
            imaginary_modes: The rule for imaginary generalized modes of every
                channel with ``"zct"`` or ``"sct"`` tunneling, as in
                :meth:`Reaction.rates`.

        All options of all channels are checked before any optimizer or engine
        call. The channels then run in the order of :attr:`names`. Before the
        sum, the optimized reactants of every channel are compared with those
        of the first channel. Two channels with the same transition state give
        a warning.

        Raises:
            ValueError: No channels, an unknown channel or option in
                ``overrides``, shared ``high_level_points`` or ``ispe_range``
                without a high-level engine or without a channel that needs a
                path, a shared ``imaginary_modes`` that is not the default
                without a channel with ``"zct"`` or ``"sct"``, an invalid
                option of a channel (the message names the channel), or
                optimized reactants that do not agree.
        """
        if not self._channels:
            raise ValueError("the system has no channels; add one with add_channel")
        options = self._merge(
            self._options(
                theory, tunneling, high_level_points, ispe_range, imaginary_modes
            ),
            overrides,
        )
        for name, rxn in self._channels.items():
            try:
                rxn._check_rate_args(T, **options[name])
            except (ValueError, TypeError) as exc:
                raise type(exc)(f"channel {name!r}: {exc}") from exc
        results = self._run_channels(T, options)
        self._check_reactants()
        self._warn_duplicates()
        return MultiChannelResult._from_results(results)

    def _run_channels(
        self, T: npt.ArrayLike, options: dict[str, dict[str, Any]]
    ) -> dict[str, RateResult]:
        """Run every channel with one limiter and one table of species."""
        limiter = Limiter(self._jobs) if self._jobs > 1 else None
        shared = _Shared()
        channels = list(self._channels.items())
        for _, rxn in channels:
            rxn._share(self._jobs, limiter, shared if limiter else _Shared())
        try:
            found = run_group(
                [partial(rxn.rates, T, **options[name]) for name, rxn in channels],
                jobs=self._jobs,
                limiter=limiter,
            )
        finally:
            for _, rxn in channels:
                rxn._unshare()
        return {name: result for (name, _), result in zip(channels, found, strict=True)}

    def _options(
        self,
        theory: str,
        tunneling: str | None,
        high_level_points: object,
        ispe_range: object,
        imaginary_modes: str = "zero",
    ) -> dict[str, dict[str, Any]]:
        """The shared options of each channel, before the overrides."""
        shared = high_level_points is not None or ispe_range is not None
        first = next(iter(self._channels.values()))
        if shared and first.high_level is None:
            raise ValueError(
                "high_level_points and ispe_range: are used only with a "
                "high-level engine (Reaction(high_level=...))"
            )
        return {
            name: {
                "theory": theory,
                "tunneling": tunneling,
                "path": None,
                "high_level_points": high_level_points,
                "ispe_range": ispe_range,
                "imaginary_modes": imaginary_modes,
            }
            for name in self._channels
        }

    def _merge(
        self,
        options: dict[str, dict[str, Any]],
        overrides: Mapping[str, Mapping[str, Any]] | None,
    ) -> dict[str, dict[str, Any]]:
        """Apply the overrides; give shared HL options only to path channels."""
        overrides = {} if overrides is None else dict(overrides)
        for name, given in overrides.items():
            if name not in self._channels:
                raise ValueError(
                    f"overrides: no channel {name!r}; the channels are "
                    f"{list(self._channels)}"
                )
            unknown = sorted(set(given) - set(OPTIONS))
            if unknown:
                raise ValueError(
                    f"overrides[{name!r}]: unknown option {unknown[0]!r}; the "
                    f"options are {list(OPTIONS)}"
                )
        shared = {k: options[next(iter(options))][k] for k in OPTIONS}
        shared_hl = (
            shared["high_level_points"] is not None or shared["ispe_range"] is not None
        )
        merged: dict[str, dict[str, Any]] = {}
        any_path = False
        any_tunneling = False
        for name in self._channels:
            given = dict(overrides.get(name, {}))
            opts = dict(options[name])
            opts.update(given)
            needs_path = (
                opts["theory"] in VARIATIONAL or opts["tunneling"] in PATH_TUNNELING
            )
            any_path = any_path or needs_path
            if not needs_path:
                for key in ("high_level_points", "ispe_range"):
                    if key not in given:
                        opts[key] = None
            if opts["tunneling"] in PATH_TUNNELING:
                any_tunneling = True
            elif "imaginary_modes" not in given:
                opts["imaginary_modes"] = "zero"
            merged[name] = opts
        if shared["imaginary_modes"] != "zero" and not any_tunneling:
            raise ValueError(
                'imaginary_modes: is used only with tunneling "zct" or "sct"; '
                "no channel has it"
            )
        if shared_hl and not any_path:
            raise ValueError(
                "high_level_points and ispe_range: are used only with a "
                'calculation that needs a path: theory "cvt", "icvt" or "muvt" '
                'or tunneling "zct" or "sct"; no channel needs a path'
            )
        return merged

    def _check_reactants(self) -> None:
        """Raise unless every channel's optimized reactants agree with the first's."""
        first_name, first = next(iter(self._channels.items()))
        reference = _points(first)
        for name, rxn in itertools.islice(self._channels.items(), 1, None):
            points = _points(rxn)
            for levels in zip(reference, points, strict=True):
                pairs = _matched(levels[0].reactants, levels[1].reactants)
                for ref, sp in pairs:
                    diff = _difference(ref, sp)
                    if diff is not None:
                        raise ValueError(
                            f"channel {name!r}: optimized reactant "
                            f"{species_label(sp.molecule)} does not agree with "
                            f"channel {first_name!r}: {diff}; use one store and "
                            "one optimizer for all channels"
                        )

    def _warn_duplicates(self) -> None:
        """Warn when two channels have the same optimized transition state."""
        tss = {name: rxn.optimize().ts for name, rxn in self._channels.items()}
        for (a, ts_a), (b, ts_b) in itertools.combinations(tss.items(), 2):
            if _difference(ts_a, ts_b) is None:
                warnings.warn(
                    f"channels {a!r} and {b!r} have the same transition state; "
                    "the sum can count one transition state two times. For two "
                    "mirror-image transition states, use one channel with "
                    "optical_isomers=2 on its transition state",
                    UserWarning,
                    stacklevel=3,
                )


def _check_shared(name: str, new: Reaction, first_name: str, first: Reaction) -> None:
    """Raise unless ``new`` has the reactants and settings of the first channel."""

    def fail(setting: str, detail: str) -> None:
        raise ValueError(
            f"channel {name!r}: its {setting} differs from that of channel "
            f"{first_name!r}: {detail}"
        )

    if not _reactants_match(new.reactants, first.reactants):
        fail(
            "reactants",
            f"{_describe(new.reactants)} against {_describe(first.reactants)}"
            f"{_differing_fields(new.reactants, first.reactants)}",
        )
    if new.freq_scale != first.freq_scale:
        fail("frequency scale factor", f"{new.freq_scale} against {first.freq_scale}")
    if _identity(new.engine) != _identity(first.engine):
        fail(
            "engine level",
            f"{_identity(new.engine)} against {_identity(first.engine)}",
        )
    if (new.high_level is None) != (first.high_level is None):
        fail(
            "high-level engine",
            "one channel has a high-level engine and the other has none",
        )
    if (
        new.high_level is not None
        and first.high_level is not None
        and _identity(new.high_level) != _identity(first.high_level)
    ):
        fail(
            "high-level engine",
            f"{_identity(new.high_level)} against {_identity(first.high_level)}",
        )


def _identity(engine: object) -> tuple[str, object]:
    """The engine's identity in the store and its level of theory."""
    cached = engine if isinstance(engine, CachedEngine) else None
    engine_id = cached.engine_id if cached is not None else type(engine).__name__
    return engine_id, getattr(engine, "level", None)


def _same_species(a: Molecule, b: Molecule) -> bool:
    return (
        a.symbols == b.symbols
        and a.charge == b.charge
        and a.mult == b.mult
        and a.symmetry_number == b.symmetry_number
        and a.optical_isomers == b.optical_isomers
        and a.effective_levels == b.effective_levels
        and np.array_equal(a.masses, b.masses)
    )


def _order(
    new: Sequence[Molecule], reference: Sequence[Molecule]
) -> tuple[int, ...] | None:
    """The order of ``new`` that matches ``reference``, or ``None``."""
    if len(new) != len(reference):
        return None
    for order in itertools.permutations(range(len(new))):
        if all(
            _same_species(new[i], ref) for i, ref in zip(order, reference, strict=True)
        ):
            return order
    return None


def _reactants_match(new: Sequence[Molecule], reference: Sequence[Molecule]) -> bool:
    return _order(new, reference) is not None


def _describe(molecules: Sequence[Molecule]) -> str:
    return " + ".join(species_label(m) for m in molecules)


def _differing_fields(new: Sequence[Molecule], reference: Sequence[Molecule]) -> str:
    """The fields that differ between reactants of the same elements."""

    def values(molecules: Sequence[Molecule], field: str) -> list[tuple[str, str]]:
        return sorted(
            (" ".join(m.symbols), str(np.array(getattr(m, field)).tolist()))
            for m in molecules
        )

    if values(new, "symbols") != values(reference, "symbols"):
        return ""
    names = {
        "charge": "charge",
        "mult": "mult",
        "symmetry_number": "symmetry_number",
        "optical_isomers": "optical_isomers",
        "effective_levels": "electronic_levels",
        "masses": "masses",
    }
    differing = [
        name
        for field, name in names.items()
        if values(new, field) != values(reference, field)
    ]
    return f" (different {', '.join(differing)})" if differing else ""


def _points(rxn: Reaction) -> tuple[StationaryPoints, ...]:
    """The optimized points, and with a high-level engine the HL points too."""
    points = rxn.optimize()
    if rxn.high_level is None:
        return (points,)
    return points, rxn._dual_level_points()


def _matched(
    reference: Sequence[StationaryPoint], points: Sequence[StationaryPoint]
) -> list[tuple[StationaryPoint, StationaryPoint]]:
    order = _order([sp.molecule for sp in points], [sp.molecule for sp in reference])
    assert order is not None, "add_channel checked the reactants"
    return [(ref, points[i]) for i, ref in zip(order, reference, strict=True)]


def _difference(a: StationaryPoint, b: StationaryPoint) -> str | None:
    """Why two stationary points do not agree, or ``None`` when they do."""
    de = abs(a.energy - b.energy)
    if de > ENERGY_TOLERANCE:
        return f"the energies differ by {de:.3g} hartree"
    fa, fb = np.sort(a.frequencies), np.sort(b.frequencies)
    if fa.shape != fb.shape:
        return f"{fa.size} and {fb.size} frequencies"
    if fa.size:
        df = float(np.max(np.abs(fa - fb)))
        if df > FREQUENCY_TOLERANCE:
            return f"a frequency differs by {df:.3g} cm^-1"
    return None
