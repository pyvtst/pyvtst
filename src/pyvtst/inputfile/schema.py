"""Parse and validate pyvtst TOML input files.

:func:`load` reads a file, checks every key against the format and returns an
immutable :class:`InputSpec`. It collects every error in the file and raises
them together as one :class:`InputError`, before any engine is built.
"""

from __future__ import annotations

import difflib
import math
import os
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

from pyvtst.channels import NAME_RULE
from pyvtst.core.arrhenius import MODELS, check_count
from pyvtst.core.dual_level import check_points, check_range
from pyvtst.core.electronic import ELECTRONIC_LEVELS, Levels, check_levels
from pyvtst.core.internals import Internal, validate_internals
from pyvtst.core.mep import COORDINATES, METHODS
from pyvtst.core.molecule import Molecule
from pyvtst.core.rates import IMAGINARY_MODES
from pyvtst.core.stationary import check_freq_scale
from pyvtst.inputfile.registry import (
    DEFAULT_REGISTRY,
    AdapterEntry,
    Field,
    Registry,
)
from pyvtst.io.xyz import read_xyz
from pyvtst.io.zmatrix import from_zmatrix
from pyvtst.reaction import (
    PATH_TUNNELING,
    THEORIES,
    TUNNELING,
    VARIATIONAL,
    _check_balance,
    _coordinate_parameters,
    _mep_parameters,
)

# Reaction takes one or two reactants.
MAX_REACTANTS = 2

# Relative tolerance on the last temperature of a { start, stop, step } range.
T_RANGE_RTOL = 1e-9


class InputError(ValueError):
    """An input file could not be loaded.

    Attributes:
        errors: Every error found, each ``"<file>: <key path>: <message>"``.
    """

    def __init__(self, errors: Sequence[str]) -> None:
        self.errors = tuple(errors)
        super().__init__("\n".join(self.errors))


@dataclass(frozen=True)
class AdapterSpec:
    """A selected engine or optimizer with all of its options.

    Attributes:
        type: The registry key, lower case.
        options: ``(name, value)`` pairs for every declared option, absent ones
            at their default.
    """

    type: str
    options: tuple[tuple[str, object], ...]

    @property
    def kwargs(self) -> dict[str, object]:
        return dict(self.options)


@dataclass(frozen=True)
class MEPSpec:
    """The ``[mep]`` settings, with defaults filled in."""

    s_min: float
    s_max: float
    ds: float
    method: str
    hessian_every: int
    coordinates: str
    internals: tuple[Internal, ...] | None

    @property
    def kwargs(self) -> dict[str, object]:
        """Keyword arguments for :meth:`pyvtst.Reaction.compute_mep`."""
        return {
            "s_min": self.s_min,
            "s_max": self.s_max,
            "ds": self.ds,
            "method": self.method,
            "hessian_every": self.hessian_every,
            "coordinates": self.coordinates,
            "internals": self.internals,
        }


@dataclass(frozen=True)
class RateJob:
    """One ``[[rates]]`` job.

    ``arrhenius`` is the Arrhenius fit model, or ``None`` for no fit.
    ``high_level_points`` and ``ispe_range`` are the dual-level arguments of
    :meth:`pyvtst.Reaction.rates`, or ``None`` for its defaults.
    ``imaginary_modes`` is the argument of the same name, or ``None`` for its
    default.
    """

    T: tuple[float, ...]
    theory: str
    tunneling: str | None
    arrhenius: str | None = None
    high_level_points: int | tuple[float, ...] | None = None
    ispe_range: float | None = None
    overrides: tuple[tuple[str, tuple[tuple[str, object], ...]], ...] = ()
    imaginary_modes: str | None = None

    @property
    def needs_path(self) -> bool:
        """Whether the shared options need a path."""
        return _needs_path(self.theory, self.tunneling)

    @property
    def overrides_dict(self) -> dict[str, dict[str, object]]:
        """``overrides`` as the mapping of ``MultiChannelReaction.rates``."""
        return {name: dict(options) for name, options in self.overrides}

    def channel_options(self, name: str) -> dict[str, object]:
        """The theory and tunneling of channel ``name`` after the overrides."""
        options: dict[str, object] = {
            "theory": self.theory,
            "tunneling": self.tunneling,
        }
        options.update(self.overrides_dict.get(name, {}))
        return options

    def channel_needs_path(self, name: str) -> bool:
        """Whether channel ``name`` needs a path in this job."""
        options = self.channel_options(name)
        return _needs_path(options["theory"], options["tunneling"])


def _needs_path(theory: object, tunneling: object) -> bool:
    return theory in VARIATIONAL or tunneling in PATH_TUNNELING


@dataclass(frozen=True, eq=False)
class ChannelSpec:
    """One ``[channels.<name>]`` table.

    Attributes:
        name: The channel name.
        ts: The transition-state guess.
        products: Product molecules, or ``None``.
        mep: The channel's ``[mep]`` settings, or ``None`` for the top-level
            ones.
    """

    name: str
    ts: Molecule
    products: tuple[Molecule, ...] | None
    mep: MEPSpec | None


@dataclass(frozen=True, eq=False)
class InputSpec:
    """A validated input file.

    Attributes:
        path: The input file, as given.
        text: The file's text.
        title: The ``title``, or ``None``.
        store: The store path, resolved, or ``None`` for an in-memory store.
        freq_scale: The frequency scale factor.
        reactants: One or two reactant molecules.
        ts: The transition-state guess, or ``None`` with ``channels``.
        products: Product molecules, or ``None``.
        engine: The selected engine.
        optimizer: The selected optimizer, or ``None`` for the default.
        high_level: The selected high-level engine, or ``None``.
        mep: The ``[mep]`` settings, or ``None`` when the section is absent.
        rates: The rate jobs, in file order.
        channels: The ``[channels]`` tables in file order, or ``None`` for a
            file with ``[ts]``.
        jobs: The largest number of engine and optimizer calls in progress at
            one time.
        scheduler: The selected batch scheduler, or ``None`` for local runs.
    """

    path: Path
    text: str
    title: str | None
    store: Path | None
    freq_scale: float
    reactants: tuple[Molecule, ...]
    ts: Molecule | None
    products: tuple[Molecule, ...] | None
    engine: AdapterSpec
    optimizer: AdapterSpec | None
    mep: MEPSpec | None
    rates: tuple[RateJob, ...]
    high_level: AdapterSpec | None = None
    channels: tuple[ChannelSpec, ...] | None = None
    jobs: int = 1
    scheduler: AdapterSpec | None = None

    @property
    def needs_path(self) -> bool:
        """Whether the run computes a reaction path (for a file with ``[ts]``)."""
        return self.mep is not None or any(job.needs_path for job in self.rates)

    def channel_needs_path(self, channel: ChannelSpec) -> bool:
        """Whether the run computes a reaction path for ``channel``."""
        return (
            self.mep is not None
            or channel.mep is not None
            or any(job.channel_needs_path(channel.name) for job in self.rates)
        )

    def channel_mep(self, channel: ChannelSpec) -> MEPSpec | None:
        """The path settings of ``channel``: its own, else the top-level ones."""
        return channel.mep if channel.mep is not None else self.mep


TOP_FIELDS = (
    Field("title", "str"),
    Field("store", "str"),
    Field("freq_scale", "float", default=1.0),
    Field("jobs", "int", default=1),
    Field("reactants", "any", required=True),
    Field("ts", "table"),
    Field("channels", "table"),
    Field("products", "any"),
    Field("engine", "table", required=True),
    Field("high_level", "table"),
    Field("optimizer", "table"),
    Field("scheduler", "table"),
    Field("mep", "table"),
    Field("rates", "any", required=True),
)

MOLECULE_FIELDS = (
    Field("name", "str"),
    Field("charge", "int", default=0),
    Field("mult", "int", default=1),
    Field("symmetry_number", "int", default=1),
    Field("optical_isomers", "int", default=1),
    Field("masses", "floats"),
    Field("electronic_levels", "any"),
    Field("xyz", "str"),
    Field("zmatrix", "str"),
    Field("file", "str"),
    Field("units", "str", default="angstrom", choices=("angstrom", "bohr")),
)

MEP_FIELDS = (
    Field("s_min", "float", default=-0.5),
    Field("s_max", "float", default=0.5),
    Field("ds", "float"),
    Field("method", "str", default="lqa", choices=METHODS),
    Field("hessian_every", "int"),
    Field("coordinates", "str", default="redundant", choices=COORDINATES),
    Field("internals", "list"),
)

RATE_FIELDS = (
    Field("T", "any", required=True),
    Field("theory", "str", default="tst", choices=THEORIES),
    Field(
        "tunneling",
        "str",
        default="none",
        choices=("none", *(t for t in TUNNELING if t is not None)),
    ),
    Field("arrhenius", "str", default="none", choices=("none", *MODELS)),
    Field("high_level_points", "any"),
    Field("ispe_range", "float"),
    Field("imaginary_modes", "str", choices=IMAGINARY_MODES),
    Field("overrides", "table"),
)

CHANNEL_FIELDS = (
    Field("ts", "table", required=True),
    Field("products", "any"),
    Field("mep", "table"),
)

OVERRIDE_FIELDS = (
    Field("theory", "str", choices=THEORIES),
    Field(
        "tunneling",
        "str",
        choices=("none", *(t for t in TUNNELING if t is not None)),
    ),
    Field("high_level_points", "any"),
    Field("ispe_range", "float"),
)

T_RANGE_FIELDS = (
    Field("start", "float", required=True),
    Field("stop", "float", required=True),
    Field("step", "float", required=True),
)

_EXPECTED = {
    "str": "a string",
    "int": "an integer",
    "float": "a number",
    "bool": "a boolean",
    "floats": "an array of numbers",
    "list": "an array",
    "table": "a table",
}


def load(path: str | os.PathLike[str], registry: Registry | None = None) -> InputSpec:
    """Read and validate an input file.

    Args:
        path: The TOML input file.
        registry: The engines and optimizers ``type`` may select. ``None``
            means :data:`~pyvtst.inputfile.registry.DEFAULT_REGISTRY`.

    Raises:
        InputError: The file is missing or unreadable, is not valid TOML, or
            breaks the format. It carries every error found.
    """
    file = Path(path)
    name = os.fspath(path)
    try:
        text = file.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise InputError([f"{name}: no such file"]) from None
    except (OSError, UnicodeDecodeError) as exc:
        raise InputError([f"{name}: cannot read the file: {exc}"]) from None
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise InputError([f"{name}: invalid TOML: {exc}"]) from None
    ctx = _Context(name, file.resolve().parent)
    spec = _input(
        ctx, data, file, text, DEFAULT_REGISTRY if registry is None else registry
    )
    if ctx.errors or spec is None:
        raise InputError(ctx.errors)
    return spec


class _Context:
    """The file name, its directory and the errors collected so far."""

    def __init__(self, file: str, base_dir: Path) -> None:
        self.file = file
        self.base_dir = base_dir
        self.errors: list[str] = []

    def error(self, path: str, message: str) -> None:
        where = f"{self.file}: {path}" if path else self.file
        self.errors.append(f"{where}: {message}")

    def resolve(self, value: str) -> Path:
        p = Path(value).expanduser()
        return p if p.is_absolute() else self.base_dir / p

    def keyed_error(
        self, path: str, exc: Exception, keys: Mapping[str, str], fallback: str = ""
    ) -> None:
        """Report a ``"<key>: <message>"`` error at ``path.<keys[key]>``.

        An empty ``keys[key]`` reports it at ``path`` itself.
        """
        message = str(exc)
        head, sep, rest = message.partition(": ")
        if sep and head in keys:
            self.error(_key(path, keys[head]) if keys[head] else path, rest)
        else:
            self.error(_key(path, fallback) if fallback else path, message)


def _key(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


def _toml_type(value: object) -> str:
    if isinstance(value, bool):
        return "a boolean"
    if isinstance(value, int):
        return "an integer"
    if isinstance(value, float):
        return "a float"
    if isinstance(value, str):
        return "a string"
    if isinstance(value, list):
        return "an array"
    if isinstance(value, dict):
        return "a table"
    return f"a {type(value).__name__}"


def _number(value: object) -> float | None:
    """``value`` as a float if it is a TOML integer or float, else ``None``."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _convert(value: object, f: Field) -> tuple[object, str | None]:
    """Return ``(converted value, None)`` or ``(None, error message)``."""
    wrong = f"expected {_EXPECTED.get(f.kind, f.kind)}, found {_toml_type(value)}"
    if f.kind == "any":
        return value, None
    if f.kind == "str":
        if not isinstance(value, str):
            return None, wrong
        if f.choices is not None:
            for choice in f.choices:
                if value.lower() == choice.lower():
                    return choice, None
            listed = ", ".join(repr(c) for c in f.choices)
            return None, f"expected one of {listed}, got {value!r}"
        return value, None
    if f.kind == "bool":
        return (value, None) if isinstance(value, bool) else (None, wrong)
    if f.kind == "int":
        if isinstance(value, bool):
            return None, wrong
        if isinstance(value, int):
            return value, None
        if isinstance(value, float) and value.is_integer():
            return int(value), None
        return None, wrong
    if f.kind == "float":
        number = _number(value)
        if number is None:
            return None, wrong
        if not math.isfinite(number):
            return None, f"must be finite, got {number}"
        return number, None
    if f.kind == "floats":
        if not isinstance(value, list):
            return None, wrong
        numbers = [_number(v) for v in value]
        bad = [i for i, n in enumerate(numbers) if n is None or not math.isfinite(n)]
        if bad:
            return (
                None,
                f"{wrong.split(',')[0]}; element {bad[0]} is not a finite number",
            )
        return tuple(n for n in numbers if n is not None), None
    if f.kind == "list":
        return (value, None) if isinstance(value, list) else (None, wrong)
    # "table"
    return (value, None) if isinstance(value, dict) else (None, wrong)


def _read_table(
    ctx: _Context, data: object, fields: Sequence[Field], path: str
) -> dict[str, Any] | None:
    """:func:`_read_fields` for a value that may not be a table.

    Returns ``None``, after reporting it, when ``data`` is not a table.
    """
    if not isinstance(data, dict):
        ctx.error(path, f"expected a table, found {_toml_type(data)}")
        return None
    return _read_fields(ctx, data, fields, path)


def _read_fields(
    ctx: _Context, data: Mapping[str, object], fields: Sequence[Field], path: str
) -> dict[str, Any]:
    """Check a table against ``fields``; return every field's value or default.

    A field whose value is wrong is left out of the result.
    """
    names = [f.name for f in fields]
    for key in data:
        if key not in names:
            close = difflib.get_close_matches(key, names, n=1)
            hint = f", did you mean {close[0]!r}?" if close else ""
            allowed = ", ".join(names) if names else "none"
            ctx.error(_key(path, key), f"unknown key{hint} (allowed keys: {allowed})")
    values: dict[str, Any] = {}
    for f in fields:
        if f.name not in data:
            if f.required:
                ctx.error(_key(path, f.name), "missing required key")
            else:
                values[f.name] = f.default
            continue
        value, problem = _convert(data[f.name], f)
        if problem is not None:
            ctx.error(_key(path, f.name), problem)
        else:
            values[f.name] = value
    return values


def _input(
    ctx: _Context, data: dict[str, Any], file: Path, text: str, registry: Registry
) -> InputSpec | None:
    top = _read_fields(ctx, data, TOP_FIELDS, "")
    freq_scale = 1.0
    if "freq_scale" in top:
        try:
            freq_scale = check_freq_scale(top["freq_scale"])
        except ValueError as exc:
            ctx.keyed_error("", exc, {"freq_scale": "freq_scale"})
    jobs = 1
    if isinstance(top.get("jobs"), int) and not isinstance(top["jobs"], bool):
        if top["jobs"] < 1:
            ctx.error("jobs", f"must be at least 1, got {top['jobs']}")
        else:
            jobs = top["jobs"]
    store = None if top.get("store") is None else ctx.resolve(top["store"])

    reactants = None
    if top.get("reactants") is not None:
        reactants = _molecules(ctx, top["reactants"], "reactants", "r", MAX_REACTANTS)
    ts = _molecule(ctx, top["ts"], "ts") if top.get("ts") is not None else None
    products = None
    if top.get("products") is not None:
        products = _molecules(ctx, top["products"], "products", "p", None)

    channels: list[ChannelSpec | None] | None = None
    if top.get("channels") is not None:
        for key in ("ts", "products"):
            if key in data:
                ctx.error(
                    key,
                    f"belongs in a channel table [channels.<name>.{key}] when the "
                    "file has [channels]",
                )
        channels = _channels(ctx, top["channels"])
    elif "ts" not in data and "channels" not in data:
        ctx.error(
            "ts",
            "missing required key: give a [ts] table, or [channels.<name>] "
            "tables for a reaction with several channels",
        )
    channel_names = None
    if isinstance(top.get("channels"), dict):
        channel_names = tuple(top["channels"])

    engine = None
    if "engine" in top:
        engine = _adapter(
            ctx, top["engine"], "engine", registry.engines, energy_only=False
        )
    high_level = None
    if top.get("high_level") is not None:
        high_level = _adapter(
            ctx, top["high_level"], "high_level", registry.engines, energy_only=True
        )
    optimizer = None
    if top.get("optimizer") is not None:
        optimizer = _adapter(ctx, top["optimizer"], "optimizer", registry.optimizers)
    paired = registry.optimizers.get(optimizer.type) if optimizer else None
    if (
        optimizer is not None
        and paired is not None
        and paired.requires_engine is not None
        and engine is not None
    ):
        optimizer = _paired_optimizer(ctx, optimizer, engine, paired)
    scheduler = None
    if top.get("scheduler") is not None:
        scheduler = _adapter(ctx, top["scheduler"], "scheduler", registry.schedulers)
    if (
        scheduler is not None
        and engine is not None
        and not _runs_programs(registry, engine, top.get("optimizer"), high_level)
    ):
        ctx.error(
            "scheduler.type",
            "the scheduler needs an adapter that runs an external program "
            "(a Gaussian or ORCA [engine], [optimizer] or [high_level])",
        )
    mep = None
    if top.get("mep") is not None:
        mep_ts = ts
        if mep_ts is None and channels:
            mep_ts = next((c.ts for c in channels if c is not None), None)
        mep = _mep(ctx, top["mep"], mep_ts)
    rates = None
    if "rates" in top:
        rates = _rate_jobs(ctx, top["rates"], "high_level" in data, channel_names)

    if reactants is not None and all(m is not None for m in reactants):
        reacts = tuple(m for m in reactants if m is not None)
        if ts is not None:
            _balance(ctx, reacts, ts, "transition state", "ts")
        if products is not None and all(m is not None for m in products):
            prods = tuple(m for m in products if m is not None)
            _balance(ctx, reacts, prods, "products", "products")
        for channel in channels or ():
            if channel is None:
                continue
            where = f"channels.{channel.name}"
            _balance(ctx, reacts, channel.ts, "transition state", f"{where}.ts")
            if channel.products is not None:
                _balance(ctx, reacts, channel.products, "products", f"{where}.products")

    if (
        ctx.errors
        or reactants is None
        or (ts is None and not channels)
        or (channels is not None and not all(channels))
        or engine is None
        or rates is None
        or (top.get("optimizer") is not None and optimizer is None)
        or (top.get("high_level") is not None and high_level is None)
        or (top.get("scheduler") is not None and scheduler is None)
        or (top.get("mep") is not None and mep is None)
    ):
        return None
    return InputSpec(
        path=file,
        text=text,
        title=top.get("title"),
        store=store,
        freq_scale=freq_scale,
        reactants=tuple(m for m in reactants if m is not None),
        ts=ts,
        products=None
        if products is None
        else tuple(m for m in products if m is not None),
        engine=engine,
        optimizer=optimizer,
        mep=mep,
        rates=rates,
        high_level=high_level,
        channels=None
        if channels is None
        else tuple(c for c in channels if c is not None),
        jobs=jobs,
        scheduler=scheduler,
    )


def _runs_programs(
    registry: Registry,
    engine: AdapterSpec | None,
    optimizer: object,
    high_level: AdapterSpec | None,
) -> bool:
    """Whether a selected adapter runs an external program."""
    entries = [
        registry.engines.get(engine.type) if engine else None,
        registry.engines.get(high_level.type) if high_level else None,
    ]
    if isinstance(optimizer, dict) and isinstance(optimizer.get("type"), str):
        entries.append(registry.optimizers.get(optimizer["type"].lower()))
    return any(entry is not None and entry.accepts_runner for entry in entries)


def _channels(ctx: _Context, value: object) -> list[ChannelSpec | None] | None:
    """The ``[channels.<name>]`` tables in file order; ``None`` after a
    structural error. A channel with errors is ``None`` in the list."""
    example = "[channels.<name>.ts]"
    assert isinstance(value, dict)  # the check of the top-level table
    if not value:
        ctx.error("channels", f"at least one channel is required: {example}")
        return None
    channels: list[ChannelSpec | None] = []
    for name, item in value.items():
        path = _key("channels", name)
        if NAME_RULE.fullmatch(name) is None:
            ctx.error(
                path,
                "a channel name starts with a letter and has only letters, "
                "digits, '_' and '-'",
            )
            channels.append(None)
            continue
        n_errors = len(ctx.errors)
        values = _read_table(ctx, item, CHANNEL_FIELDS, path)
        if values is None:
            channels.append(None)
            continue
        ts = None
        if values.get("ts") is not None:
            ts = _molecule(ctx, values["ts"], _key(path, "ts"), f"{name}.ts")
        products = None
        if values.get("products") is not None:
            raw = _molecules(
                ctx,
                values["products"],
                _key(path, "products"),
                "p",
                None,
                name_prefix=f"{name}.",
            )
            if raw is not None and all(m is not None for m in raw):
                products = tuple(m for m in raw if m is not None)
        mep = None
        if values.get("mep") is not None:
            mep = _mep(ctx, values["mep"], ts, _key(path, "mep"))
        if len(ctx.errors) > n_errors or ts is None:
            channels.append(None)
            continue
        channels.append(ChannelSpec(name, ts, products, mep))
    return channels


def _balance(
    ctx: _Context,
    reactants: tuple[Molecule, ...],
    other: Molecule | tuple[Molecule, ...],
    name: str,
    path: str,
) -> None:
    try:
        _check_balance(reactants, other, name)
    except ValueError as exc:
        ctx.error(path, str(exc))


def _tables(ctx: _Context, value: object, path: str) -> list[object] | None:
    """The items of an array of tables; ``None`` (with an error) otherwise."""
    if isinstance(value, dict):
        ctx.error(path, f"expected an array of tables: write [[{path}]], not [{path}]")
        return None
    if not isinstance(value, list):
        ctx.error(path, f"expected an array of tables, found {_toml_type(value)}")
        return None
    if not value:
        ctx.error(path, "expected at least one table")
        return None
    return value


def _molecules(
    ctx: _Context,
    value: object,
    path: str,
    prefix: str,
    limit: int | None,
    name_prefix: str = "",
) -> list[Molecule | None] | None:
    """The numbered molecule tables ``[<path>.<prefix>1]``, ``[<path>.<prefix>2]``,
    ..., in number order; ``None`` after reporting a structural error.

    Numbers start at 1 without gaps; ``limit`` caps the count.
    """
    example = f"[{path}.{prefix}1], [{path}.{prefix}2]"
    if isinstance(value, list):
        ctx.error(path, f"write numbered tables {example}, not [[{path}]]")
        return None
    if not isinstance(value, dict):
        ctx.error(path, f"expected tables {example}, found {_toml_type(value)}")
        return None
    if not value:
        ctx.error(path, f"expected at least one molecule: {example}")
        return None
    n_errors = len(ctx.errors)
    numbered: dict[int, object] = {}
    for key, item in value.items():
        match = re.fullmatch(prefix + r"([1-9][0-9]*)", key)
        if match is None:
            ctx.error(
                _key(path, key),
                f"unknown key; {path} are numbered tables {example}, ...",
            )
            continue
        number = int(match.group(1))
        if limit is not None and number > limit:
            allowed = " and ".join(f"{prefix}{i}" for i in range(1, limit + 1))
            ctx.error(
                _key(path, key),
                f"a reaction has one or two {path} ({allowed}), got {key}",
            )
            continue
        numbered[number] = item
    if numbered:
        missing = sorted(set(range(1, max(numbered) + 1)) - set(numbered))
        for number in missing:
            ctx.error(
                _key(path, f"{prefix}{number}"),
                f"missing: number the {path} from {prefix}1 without gaps",
            )
    # Molecules are still checked after a numbering error, so every error in
    # the file is reported, but none is returned: the set is incomplete.
    misnumbered = len(ctx.errors) > n_errors
    molecules: list[Molecule | None] = []
    for number in sorted(numbered):
        key = f"{prefix}{number}"
        item = numbered[number]
        if not isinstance(item, dict):
            ctx.error(
                _key(path, key),
                f"expected a table [{path}.{key}], found {_toml_type(item)}",
            )
            molecules.append(None)
            continue
        molecules.append(
            _molecule(ctx, item, _key(path, key), default_name=name_prefix + key)
        )
    return None if misnumbered else molecules


_MOLECULE_KEYS = {
    "charge": "charge",
    "mult": "mult",
    "symmetry_number": "symmetry_number",
    "optical_isomers": "optical_isomers",
    "masses": "masses",
    "electronic_levels": "electronic_levels",
}


def _molecule(
    ctx: _Context, data: dict[str, Any], path: str, default_name: str | None = None
) -> Molecule | None:
    """:func:`_read_molecule`, with a check of a species name for the levels."""
    mol = _read_molecule(ctx, data, path, default_name)
    species = data.get("electronic_levels")
    if mol is None or not isinstance(species, str):
        return mol
    elements = sorted(re.findall("[A-Z][a-z]?", species))
    if elements == sorted(mol.symbols) and mol.charge == 0:
        return mol
    ctx.error(
        _key(path, "electronic_levels"),
        f"{species!r} gives the levels of neutral {species}, but the molecule has "
        f"the atoms {' '.join(mol.symbols)} and charge {mol.charge}",
    )
    return None


def _read_molecule(
    ctx: _Context, data: dict[str, Any], path: str, default_name: str | None
) -> Molecule | None:
    """Build one molecule table's molecule; ``None`` after reporting errors.

    The geometry comes from exactly one of ``xyz``, ``zmatrix`` and ``file``.
    The name is ``name``, else the XYZ file's comment line, else
    ``default_name`` (or ``path``).
    """
    n_errors = len(ctx.errors)
    values = _read_fields(ctx, data, MOLECULE_FIELDS, path)
    xyz, zmatrix, file = values.get("xyz"), values.get("zmatrix"), values.get("file")
    if sum(key in data for key in ("xyz", "zmatrix", "file")) != 1:
        ctx.error(path, "exactly one of 'xyz', 'zmatrix' and 'file' is required")
    elif "file" in data and "units" in data:
        ctx.error(
            _key(path, "units"),
            "XYZ files are always in angstrom; "
            "'units' applies only to inline 'xyz' and 'zmatrix'",
        )
    levels = _electronic_levels(ctx, values.get("electronic_levels"), path)
    if len(ctx.errors) > n_errors:
        return None

    name = values["name"]
    masses = values["masses"]
    common = {
        "charge": values["charge"],
        "mult": values["mult"],
        "symmetry_number": values["symmetry_number"],
        "optical_isomers": values["optical_isomers"],
        "electronic_levels": levels,
    }
    if xyz is not None:
        source = _key(path, "xyz")
        parsed = _parse_xyz(ctx, xyz, source)
        if parsed is None:
            return None
        symbols, coords = parsed
        if not _mass_count(ctx, masses, len(symbols), path):
            return None
        try:
            return Molecule(
                symbols,
                coords,
                units=values["units"],
                masses=masses,
                name=name or default_name or path,
                **common,
            )
        except ValueError as exc:
            keys = {**_MOLECULE_KEYS, "symbols": "xyz", "coords": "xyz"}
            ctx.keyed_error(path, exc, keys, fallback="xyz")
            return None

    if zmatrix is not None:
        try:
            mol = from_zmatrix(
                zmatrix,
                name=name or default_name or path,
                units=values["units"],
                **common,
            )
        except ValueError as exc:
            keys = {**_MOLECULE_KEYS, "symbols": "zmatrix", "coords": "zmatrix"}
            ctx.keyed_error(path, exc, keys, fallback="zmatrix")
            return None
        if masses is None:
            return mol
        if not _mass_count(ctx, masses, mol.n_atoms, path):
            return None
        return mol.replace(masses=masses)

    resolved = ctx.resolve(cast(str, file))  # exactly one source, and not xyz
    if not resolved.is_file():
        ctx.error(_key(path, "file"), f"no such file: {resolved}")
        return None
    try:
        mol = read_xyz(resolved, name=name, **common)
    except ValueError as exc:
        keys = {**_MOLECULE_KEYS, "symbols": "file", "coords": "file"}
        ctx.keyed_error(path, exc, keys, fallback="file")
        return None
    if masses is not None:
        if not _mass_count(ctx, masses, mol.n_atoms, path):
            return None
        try:
            mol = mol.replace(masses=masses)
        except ValueError as exc:
            ctx.keyed_error(path, exc, _MOLECULE_KEYS)
            return None
    if not mol.name:
        mol = mol.replace(name=default_name or path)
    return mol


def _electronic_levels(ctx: _Context, value: object, path: str) -> Levels | None:
    """The levels of an array of pairs or a species name; ``None`` when absent
    or after reporting an error.
    """
    if value is None:
        return None
    if isinstance(value, str):
        if value not in ELECTRONIC_LEVELS:
            ctx.error(
                _key(path, "electronic_levels"),
                f"unknown species {value!r} "
                f"(available: {', '.join(ELECTRONIC_LEVELS)})",
            )
        return ELECTRONIC_LEVELS.get(value)
    try:
        return check_levels(cast("list[list[Any]]", value))
    except ValueError as exc:
        ctx.keyed_error(path, exc, _MOLECULE_KEYS, fallback="electronic_levels")
        return None


def _mass_count(
    ctx: _Context, masses: tuple[float, ...] | None, n_atoms: int, path: str
) -> bool:
    if masses is None or len(masses) == n_atoms:
        return True
    ctx.error(
        _key(path, "masses"),
        f"the molecule has {n_atoms} atoms but {len(masses)} masses are given",
    )
    return False


def _parse_xyz(
    ctx: _Context, text: str, path: str
) -> tuple[list[str], list[list[float]]] | None:
    """Parse inline ``symbol x y z`` lines; ``None`` after reporting errors."""
    symbols: list[str] = []
    coords: list[list[float]] = []
    ok = True
    for lineno, line in enumerate(text.splitlines(), start=1):
        fields = line.split()
        if not fields:
            continue
        shown = line.strip()
        if len(fields) != 4:
            ctx.error(path, f"line {lineno}: expected 'symbol x y z', got {shown!r}")
            ok = False
            continue
        try:
            xyz = [float(v) for v in fields[1:]]
        except ValueError:
            ctx.error(path, f"line {lineno}: non-numeric coordinate in {shown!r}")
            ok = False
            continue
        symbols.append(fields[0])
        coords.append(xyz)
    if ok and not symbols:
        ctx.error(path, "no atoms: expected one 'symbol x y z' line per atom")
        return None
    return (symbols, coords) if ok else None


def _adapter(
    ctx: _Context,
    data: dict[str, Any],
    path: str,
    entries: Mapping[str, AdapterEntry],
    *,
    energy_only: bool = True,
) -> AdapterSpec | None:
    """Validate an adapter table.

    With ``energy_only`` false, a method that gives energies only is an error.
    """
    kind = "engine" if path == "high_level" else path  # "engine" or "optimizer"
    registered = ", ".join(repr(k) for k in sorted(entries))
    if "type" not in data:
        ctx.error(_key(path, "type"), f"missing required key (one of {registered})")
        return None
    name = data["type"]
    if not isinstance(name, str):
        ctx.error(_key(path, "type"), f"expected a string, found {_toml_type(name)}")
        return None
    entry = entries.get(name.lower())
    if entry is None:
        ctx.error(
            _key(path, "type"),
            f"unknown {kind} type {name!r}; registered {kind}s: {registered}",
        )
        return None
    options = {k: v for k, v in data.items() if k != "type"}
    n_errors = len(ctx.errors)
    values = _read_fields(ctx, options, entry.fields, path)
    if len(ctx.errors) > n_errors:
        return None
    method = values.get("method")
    if (
        not energy_only
        and isinstance(method, str)
        and method.strip().lower() in entry.energy_only
    ):
        ctx.error(
            _key(path, "method"),
            f"method {method!r} gives energies only and cannot drive the "
            "optimizer or the path; use it in [high_level]",
        )
        return None
    for key in entry.path_keys:
        if values.get(key) is not None:
            values[key] = str(ctx.resolve(values[key]))
    return AdapterSpec(
        type=name.lower(),
        options=tuple((f.name, values[f.name]) for f in entry.fields),
    )


def _paired_optimizer(
    ctx: _Context, optimizer: AdapterSpec, engine: AdapterSpec, entry: AdapterEntry
) -> AdapterSpec | None:
    """Pair a program's optimizer with the same program's engine.

    The optimizer runs at the engine's level with the engine's programs and
    resources, so it takes the entry's ``shared_keys`` from the engine.
    """
    if engine.type != entry.requires_engine:
        ctx.error(
            "optimizer.type",
            f"the {optimizer.type!r} optimizer needs the "
            f"{entry.requires_engine!r} engine, got engine type {engine.type!r}",
        )
        return None
    shared = engine.kwargs
    return AdapterSpec(
        type=optimizer.type,
        options=(
            *optimizer.options,
            *((key, shared[key]) for key in entry.shared_keys),
        ),
    )


_MEP_KEYS = {k: k for k in ("s_min", "s_max", "ds", "method", "hessian_every")}


def _mep(
    ctx: _Context, data: object, ts: Molecule | None, path: str = "mep"
) -> MEPSpec | None:
    n_errors = len(ctx.errors)
    values = _read_table(ctx, data, MEP_FIELDS, path)
    if values is None or len(ctx.errors) > n_errors:
        return None
    try:
        s_min, s_max, ds, every, method = _mep_parameters(
            values["s_min"],
            values["s_max"],
            values["ds"],
            values["method"],
            values["hessian_every"],
        )
    except ValueError as exc:
        ctx.keyed_error(path, exc, _MEP_KEYS)
        return None

    raw = values["internals"]
    internals: tuple[Internal, ...] | None = None
    if raw is not None:
        if ts is None:
            return None  # the transition state's errors are already reported
        entries: list[tuple[object, ...]] = []
        for i, entry in enumerate(raw):
            item = tuple(entry) if isinstance(entry, list) else entry
            try:
                validate_internals([item], ts.n_atoms)
            except ValueError as exc:
                ctx.keyed_error(f"{path}.internals[{i}]", exc, {"internals": ""})
                continue
            entries.append(item)
        if len(ctx.errors) > n_errors:
            return None
        raw = entries
    try:
        coordinates, internals = _coordinate_parameters(
            values["coordinates"], raw, 1 if ts is None else ts.n_atoms
        )
    except ValueError as exc:
        ctx.keyed_error(
            path, exc, {"coordinates": "coordinates", "internals": "internals"}
        )
        return None
    return MEPSpec(s_min, s_max, ds, method, every, coordinates, internals)


def _rate_jobs(
    ctx: _Context,
    value: object,
    has_high_level: bool = False,
    channel_names: tuple[str, ...] | None = None,
) -> tuple[RateJob, ...] | None:
    items = _tables(ctx, value, "rates")
    if items is None:
        return None
    jobs = []
    for i, item in enumerate(items):
        path = f"rates[{i}]"
        n_errors = len(ctx.errors)
        values = _read_table(ctx, item, RATE_FIELDS, path)
        if values is None:
            continue
        temps = (
            _temperatures(ctx, values["T"], _key(path, "T")) if "T" in values else None
        )
        if temps is None or len(ctx.errors) > n_errors:
            continue
        tunneling = None if values["tunneling"] == "none" else values["tunneling"]
        model = None if values["arrhenius"] == "none" else values["arrhenius"]
        if model is not None:
            try:
                check_count(model, len(set(temps)))
            except ValueError as exc:
                ctx.error(_key(path, "arrhenius"), str(exc))
                continue
        job = RateJob(temps, values["theory"], tunneling, model)
        overrides = _overrides(
            ctx, values.get("overrides"), path, job, channel_names, has_high_level
        )
        job = replace(job, overrides=overrides)
        if channel_names is None:
            needs_path = job.needs_path
        else:
            needs_path = any(job.channel_needs_path(n) for n in channel_names)
        points, length = _dual_level_options(
            ctx, values, path, needs_path, has_high_level, channel_names is not None
        )
        rule = values["imaginary_modes"]
        if rule is not None:
            names = [None] if channel_names is None else list(channel_names)
            tunnels = (
                job.tunneling if n is None else job.channel_options(n)["tunneling"]
                for n in names
            )
            if not any(tun in PATH_TUNNELING for tun in tunnels):
                ctx.error(
                    _key(path, "imaginary_modes"),
                    'needs tunneling = "zct" or "sct"'
                    + ("; no channel of the job has it" if channel_names else ""),
                )
        if len(ctx.errors) > n_errors:
            continue
        jobs.append(
            replace(
                job, high_level_points=points, ispe_range=length, imaginary_modes=rule
            )
        )
    return tuple(jobs) if len(jobs) == len(items) else None


def _overrides(
    ctx: _Context,
    value: object,
    path: str,
    job: RateJob,
    channel_names: tuple[str, ...] | None,
    has_high_level: bool,
) -> tuple[tuple[str, tuple[tuple[str, object], ...]], ...]:
    """Check a job's ``[rates.overrides.<name>]`` tables; report errors."""
    if value is None:
        return ()
    where = _key(path, "overrides")
    if channel_names is None:
        ctx.error(where, "needs [channels] tables, which are missing")
        return ()
    assert isinstance(value, dict)  # the check of the job table
    listed = ", ".join(channel_names)
    out: list[tuple[str, tuple[tuple[str, object], ...]]] = []
    for name, item in value.items():
        opath = _key(where, name)
        if name not in channel_names:
            ctx.error(opath, f"no such channel; the channels are {listed}")
            continue
        n_errors = len(ctx.errors)
        values = _read_table(ctx, item, OVERRIDE_FIELDS, opath)
        if values is None:
            continue
        given: dict[str, object] = {}
        assert isinstance(item, dict)
        if "theory" in item and "theory" in values:
            given["theory"] = values["theory"]
        if "tunneling" in item and "tunneling" in values:
            tun = values["tunneling"]
            given["tunneling"] = None if tun == "none" else tun
        merged = replace(job, overrides=((name, tuple(given.items())),))
        needs_path = merged.channel_needs_path(name)
        if "high_level_points" in item:
            given["high_level_points"] = _points(
                ctx, item["high_level_points"], _key(opath, "high_level_points")
            )
        if "ispe_range" in item and "ispe_range" in values:
            try:
                check_range(values["ispe_range"])
                given["ispe_range"] = values["ispe_range"]
            except ValueError as exc:
                ctx.error(_key(opath, "ispe_range"), str(exc).partition(": ")[2])
        for key in ("high_level_points", "ispe_range"):
            if key not in item:
                continue
            if not has_high_level:
                ctx.error(
                    _key(opath, key), "needs a [high_level] table, which is missing"
                )
            elif not needs_path:
                ctx.error(
                    _key(opath, key),
                    "is used only when the channel needs a path: theory "
                    '"cvt", "icvt" or "muvt" or tunneling "zct" or "sct"',
                )
        if len(ctx.errors) == n_errors:
            out.append((name, tuple(given.items())))
    return tuple(out)


def _dual_level_options(
    ctx: _Context,
    values: Mapping[str, Any],
    path: str,
    needs_path: bool,
    has_high_level: bool,
    channels: bool = False,
) -> tuple[int | tuple[float, ...] | None, float | None]:
    """Check a job's `high_level_points` and `ispe_range`; report errors."""
    points = values["high_level_points"]
    length = values["ispe_range"]
    points_path = _key(path, "high_level_points")
    length_path = _key(path, "ispe_range")
    checked: int | tuple[float, ...] | None = None
    if points is not None:
        checked = _points(ctx, points, points_path)
    if length is not None:
        try:
            check_range(length)
        except ValueError as exc:
            ctx.error(length_path, str(exc).partition(": ")[2])
    for given, where in ((points, points_path), (length, length_path)):
        if given is None:
            continue
        if not has_high_level:
            ctx.error(where, "needs a [high_level] table, which is missing")
        elif not needs_path:
            ctx.error(
                where,
                'is used only by a job that needs a path: theory "cvt", '
                '"icvt" or "muvt" or tunneling "zct" or "sct"'
                + ("; no channel of the job needs a path" if channels else ""),
            )
    return checked, length


def _points(ctx: _Context, value: object, path: str) -> int | tuple[float, ...] | None:
    """`high_level_points` as a count or a tuple of s values; ``None`` if invalid."""
    if isinstance(value, list):
        if not value:
            ctx.error(path, "expected at least one s value")
            return None
        s_values: list[float] = []
        for i, item in enumerate(value):
            s = _number(item)
            if s is None:
                ctx.error(
                    f"{path}[{i}]", f"expected a number, found {_toml_type(item)}"
                )
            elif not math.isfinite(s) or s == 0.0:
                ctx.error(f"{path}[{i}]", f"the s values must be non-zero, got {s:g}")
            else:
                s_values.append(s)
        return tuple(s_values) if len(s_values) == len(value) else None
    if isinstance(value, bool) or not isinstance(value, int):
        ctx.error(
            path,
            f"expected an integer or an array of s values, found {_toml_type(value)}",
        )
        return None
    try:
        check_points(value)
        return value
    except ValueError as exc:
        ctx.error(path, str(exc).partition(": ")[2])
        return None


_T_FORMS = "a number, an array of numbers or a table { start, stop, step }"


def _temperatures(ctx: _Context, value: object, path: str) -> tuple[float, ...] | None:
    if isinstance(value, dict):
        n_errors = len(ctx.errors)
        r = _read_fields(ctx, value, T_RANGE_FIELDS, path)
        if len(ctx.errors) > n_errors:
            return None
        start, stop, step = r["start"], r["stop"], r["step"]
        if not start > 0:
            ctx.error(_key(path, "start"), f"temperatures must be > 0 K, got {start:g}")
        if not step > 0:
            ctx.error(_key(path, "step"), f"must be > 0, got {step:g}")
        if not stop >= start:
            ctx.error(_key(path, "stop"), f"must be >= start ({start:g}), got {stop:g}")
        if len(ctx.errors) > n_errors:
            return None
        n = math.floor((stop * (1 + T_RANGE_RTOL) - start) / step)
        return tuple(start + i * step for i in range(n + 1))
    if isinstance(value, list):
        if not value:
            ctx.error(path, "expected at least one temperature")
            return None
        temps: list[float] = []
        for i, v in enumerate(value):
            t = _checked_temperature(ctx, v, f"{path}[{i}]")
            if t is not None:
                temps.append(t)
        return tuple(temps) if len(temps) == len(value) else None
    if _number(value) is None:
        ctx.error(path, f"expected {_T_FORMS}, found {_toml_type(value)}")
        return None
    t = _checked_temperature(ctx, value, path)
    return None if t is None else (t,)


def _checked_temperature(ctx: _Context, value: object, path: str) -> float | None:
    t = _number(value)
    if t is None:
        ctx.error(path, f"expected a number, found {_toml_type(value)}")
        return None
    if not (math.isfinite(t) and t > 0):
        ctx.error(path, f"temperatures must be finite and > 0 K, got {t:g}")
        return None
    return t
