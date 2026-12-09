"""Adapters an input file can select by ``type``, and the fields they accept.

Each :class:`AdapterEntry` declares the options of one engine or optimizer
and how to build it. Supporting a new adapter in input files means adding one
entry; the parser does not change. ``build`` imports the adapter's class when
called, so importing this module imports no third-party tool.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Literal, get_args

FieldKind = Literal["str", "int", "float", "bool", "floats", "list", "table", "any"]


@dataclass(frozen=True)
class Field:
    """One key of an input-file table.

    Attributes:
        name: The key.
        kind: The TOML type accepted: ``"str"``, ``"int"``, ``"float"`` (an
            integer or a float, finite), ``"bool"``, ``"floats"`` (an array of
            numbers), ``"list"`` (any array), ``"table"`` or ``"any"``.
        required: Whether the key must be present.
        default: The value used when the key is absent and not required.
        choices: For ``"str"``, the accepted values, matched
            case-insensitively; the value is replaced by the matching choice.
    """

    name: str
    kind: FieldKind
    required: bool = False
    default: object = None
    choices: tuple[str, ...] | None = None


@dataclass(frozen=True)
class AdapterEntry:
    """An engine or optimizer that input files can select.

    Attributes:
        fields: The adapter's options, without ``type``.
        build: Builds the adapter from the validated options, every field
            present (absent ones at their default).
        path_keys: Options that are paths, resolved against the input file's
            directory.
        requires_engine: For an optimizer that runs a program at the level of
            that program's engine: the engine type it needs. Loading fails at
            ``optimizer.type`` with any other engine.
        shared_keys: Options the optimizer takes from the ``[engine]`` table,
            so both run with the same programs and resources. They are not
            keys of the optimizer table.
        energy_only: Lower-case ``method`` values that give energies only.
            Loading fails when ``[engine]`` selects one; ``[high_level]``
            accepts them.
        accepts_runner: Whether the adapter runs an external program and
            takes a ``runner``, so that ``[scheduler]`` applies to it.
    """

    fields: tuple[Field, ...]
    build: Callable[[Mapping[str, Any]], Any]
    path_keys: frozenset[str] = field(default_factory=frozenset)
    requires_engine: str | None = None
    shared_keys: tuple[str, ...] = ()
    energy_only: frozenset[str] = frozenset()
    accepts_runner: bool = False


@dataclass(frozen=True)
class Registry:
    """The engines, optimizers and schedulers available to input files, by
    lower-case type."""

    engines: Mapping[str, AdapterEntry]
    optimizers: Mapping[str, AdapterEntry]
    schedulers: Mapping[str, AdapterEntry] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("engines", "optimizers", "schedulers"):
            entries = {k.lower(): v for k, v in getattr(self, name).items()}
            object.__setattr__(self, name, MappingProxyType(entries))

    def with_engine(self, name: str, entry: AdapterEntry) -> Registry:
        """Return a copy with the engine ``name`` added or replaced."""
        return replace(self, engines={**self.engines, name.lower(): entry})

    def with_optimizer(self, name: str, entry: AdapterEntry) -> Registry:
        """Return a copy with the optimizer ``name`` added or replaced."""
        return replace(self, optimizers={**self.optimizers, name.lower(): entry})

    def with_scheduler(self, name: str, entry: AdapterEntry) -> Registry:
        """Return a copy with the scheduler ``name`` added or replaced."""
        return replace(self, schedulers={**self.schedulers, name.lower(): entry})


def _build_pyscf(options: Mapping[str, Any]) -> Any:
    from pyvtst.engines import PySCFEngine  # noqa: PLC0415

    return PySCFEngine(**options)


def _build_geometric(options: Mapping[str, Any]) -> Any:
    from pyvtst.optimizers import GeometricOptimizer  # noqa: PLC0415

    return GeometricOptimizer(**options)


def _build_gaussian_engine(options: Mapping[str, Any]) -> Any:
    from pyvtst.engines import GaussianEngine  # noqa: PLC0415

    return GaussianEngine(**options)


def _build_gaussian_optimizer(options: Mapping[str, Any]) -> Any:
    from pyvtst.optimizers import GaussianOptimizer  # noqa: PLC0415

    return GaussianOptimizer(**options)


def _pyscf_entry() -> AdapterEntry:
    # The PySCF module imports PySCF itself only when an engine is built.
    from pyvtst.engines.pyscf import (  # noqa: PLC0415
        COUPLED_CLUSTER,
        HessianMode,
        Reference,
    )

    return AdapterEntry(
        fields=(
            Field("method", "str", required=True),
            Field("basis", "str", required=True),
            Field("reference", "str", default="auto", choices=get_args(Reference)),
            Field("hessian", "str", default="auto", choices=get_args(HessianMode)),
            Field("fd_step", "float", default=5e-3),
            Field("conv_tol", "float", default=1e-10),
            Field("grid_level", "int", default=3),
            Field("max_cycle", "int", default=50),
            Field("max_memory_mb", "int", default=None),
            Field("frozen_core", "bool", default=False),
            Field("verbose", "bool", default=False),
        ),
        build=_build_pyscf,
        energy_only=frozenset(COUPLED_CLUSTER),
    )


def _geometric_entry() -> AdapterEntry:
    from pyvtst.optimizers.geometric import (  # noqa: PLC0415
        CONVERGENCE_SETS,
        COORDINATE_SYSTEMS,
    )

    return AdapterEntry(
        fields=(
            Field(
                "convergence",
                "str",
                default="GAU_TIGHT",
                choices=tuple(sorted(CONVERGENCE_SETS)),
            ),
            Field("max_iterations", "int", default=300),
            Field(
                "coordsys",
                "str",
                default="tric",
                choices=tuple(sorted(COORDINATE_SYSTEMS)),
            ),
            Field("workdir", "str", default=None),
            Field("verbose", "bool", default=False),
        ),
        build=_build_geometric,
        path_keys=frozenset({"workdir"}),
    )


# Gaussian optimizer options taken from the [engine] table, so that a
# Gaussian engine and optimizer run with the same programs and resources.
GAUSSIAN_SHARED_KEYS = ("nprocs", "memory", "executable", "formchk")


def _gaussian_engine_entry() -> AdapterEntry:
    from pyvtst.programs.gaussian import REFERENCES  # noqa: PLC0415

    return AdapterEntry(
        fields=(
            Field("method", "str", required=True),
            Field("basis", "str", required=True),
            Field("keywords", "str", default=""),
            Field("reference", "str", default="auto", choices=REFERENCES),
            Field("nprocs", "int", default=1),
            Field("memory", "str", default="2GB"),
            Field("executable", "str", default=None),
            Field("formchk", "str", default=None),
            Field("workdir", "str", default=None),
            Field("timeout", "float", default=None),
            Field("verbose", "bool", default=False),
        ),
        build=_build_gaussian_engine,
        path_keys=frozenset({"executable", "formchk", "workdir"}),
        accepts_runner=True,
    )


def _gaussian_optimizer_entry() -> AdapterEntry:
    """The optimizer's own keys; the schema adds :data:`GAUSSIAN_SHARED_KEYS`
    from the Gaussian engine."""
    from pyvtst.optimizers.gaussian import CONVERGENCE  # noqa: PLC0415

    return AdapterEntry(
        fields=(
            Field("convergence", "str", default="tight", choices=CONVERGENCE),
            Field("max_cycles", "int", default=100),
            Field("workdir", "str", default=None),
            Field("timeout", "float", default=None),
            Field("verbose", "bool", default=False),
        ),
        build=_build_gaussian_optimizer,
        path_keys=frozenset({"workdir"}),
        requires_engine="gaussian",
        shared_keys=GAUSSIAN_SHARED_KEYS,
        accepts_runner=True,
    )


def _build_orca_engine(options: Mapping[str, Any]) -> Any:
    from pyvtst.engines import OrcaEngine  # noqa: PLC0415

    return OrcaEngine(**options)


def _build_orca_optimizer(options: Mapping[str, Any]) -> Any:
    from pyvtst.optimizers import OrcaOptimizer  # noqa: PLC0415

    return OrcaOptimizer(**options)


# ORCA optimizer options taken from the [engine] table, so that an ORCA engine
# and optimizer run with the same program and resources.
ORCA_SHARED_KEYS = ("nprocs", "maxcore", "executable")


def _orca_engine_entry() -> AdapterEntry:
    from pyvtst.programs.orca import HESSIANS, REFERENCES  # noqa: PLC0415

    return AdapterEntry(
        fields=(
            Field("method", "str", required=True),
            Field("basis", "str", default=None),
            Field("keywords", "str", default=""),
            Field("blocks", "str", default=""),
            Field("reference", "str", default="auto", choices=REFERENCES),
            Field("hessian", "str", default="analytic", choices=HESSIANS),
            Field("nprocs", "int", default=1),
            Field("maxcore", "int", default=2000),
            Field("executable", "str", default=None),
            Field("workdir", "str", default=None),
            Field("timeout", "float", default=None),
            Field("verbose", "bool", default=False),
        ),
        build=_build_orca_engine,
        path_keys=frozenset({"executable", "workdir"}),
        accepts_runner=True,
    )


def _orca_optimizer_entry() -> AdapterEntry:
    """The optimizer's own keys; the schema adds :data:`ORCA_SHARED_KEYS` from
    the ORCA engine."""
    from pyvtst.programs.orca import CONVERGENCE  # noqa: PLC0415

    return AdapterEntry(
        fields=(
            Field("convergence", "str", default="tight", choices=CONVERGENCE),
            Field("max_cycles", "int", default=100),
            Field("workdir", "str", default=None),
            Field("timeout", "float", default=None),
            Field("verbose", "bool", default=False),
        ),
        build=_build_orca_optimizer,
        path_keys=frozenset({"workdir"}),
        requires_engine="orca",
        shared_keys=ORCA_SHARED_KEYS,
        accepts_runner=True,
    )


def _build_htcondor(options: Mapping[str, Any]) -> Any:
    # The runner finds the scheduler commands when it is built, at the start
    # of the run; loading a file needs no scheduler.
    from pyvtst.programs.htcondor import HTCondorRunner  # noqa: PLC0415

    return HTCondorRunner(**options)


def _build_slurm(options: Mapping[str, Any]) -> Any:
    from pyvtst.programs.slurm import SlurmRunner  # noqa: PLC0415

    return SlurmRunner(**options)


# Options that every scheduler runner accepts.
SCHEDULER_FIELDS = (
    Field("setup", "list", default=()),
    Field("extra", "list", default=()),
    Field("memory_mb", "int", default=None),
    Field("queue_timeout", "float", default=None),
    Field("poll_interval", "float", default=30.0),
)


def _htcondor_entry() -> AdapterEntry:
    return AdapterEntry(
        fields=(
            *SCHEDULER_FIELDS,
            Field("requirements", "str", default=None),
            Field("transfer_files", "bool", default=True),
        ),
        build=_build_htcondor,
    )


def _slurm_entry() -> AdapterEntry:
    return AdapterEntry(
        fields=(
            *SCHEDULER_FIELDS,
            Field("partition", "str", default=None),
            Field("account", "str", default=None),
            Field("qos", "str", default=None),
        ),
        build=_build_slurm,
    )


DEFAULT_REGISTRY = Registry(
    engines={
        "gaussian": _gaussian_engine_entry(),
        "orca": _orca_engine_entry(),
        "pyscf": _pyscf_entry(),
    },
    optimizers={
        "gaussian": _gaussian_optimizer_entry(),
        "geometric": _geometric_entry(),
        "orca": _orca_optimizer_entry(),
    },
    schedulers={
        "htcondor": _htcondor_entry(),
        "slurm": _slurm_entry(),
    },
)
"""The built-in adapters: engines ``"gaussian"``, ``"orca"`` and ``"pyscf"``,
optimizers ``"gaussian"``, ``"geometric"`` and ``"orca"``, and schedulers
``"htcondor"`` and ``"slurm"``."""
