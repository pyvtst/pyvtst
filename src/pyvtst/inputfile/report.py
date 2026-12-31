"""The plain-text report of an input-file run."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from pyvtst.channels import MultiChannelResult
from pyvtst.core.dual_level import DualLevelResult
from pyvtst.core.mep import ReactionPath
from pyvtst.core.molecule import Molecule
from pyvtst.core.rates import path_degeneracy
from pyvtst.core.stationary import StationaryPoint
from pyvtst.core.units import HARTREE_TO_KCAL_PER_MOL
from pyvtst.inputfile.build import ChannelFits, RunLog, Terminated
from pyvtst.inputfile.registry import DEFAULT_REGISTRY, Registry
from pyvtst.inputfile.schema import AdapterSpec, InputSpec, MEPSpec
from pyvtst.ports.errors import JobsPendingError
from pyvtst.reaction import RateResult, StationaryPoints

WIDTH = 78
RULE = "=" * WIDTH
FREQS_PER_LINE = 6
_STOP_TEXT = {
    "s_limit": "reached the s limit",
    "minimum": "reached a minimum (the gradient vanished)",
    "energy_rise": "stopped: the next step would raise the energy",
}


def write_report(log: RunLog, output: str | os.PathLike[str]) -> Path:
    """Write the report of ``log`` to ``output``, creating its directory.

    When the run computed a reaction path, its geometries are also written
    next to the report, as :func:`mep_xyz_path` names them; for a file with
    channels, one file for each channel with a path.
    """
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    trajectory = None
    if log.path is not None:
        trajectory = mep_xyz_path(path)
        trajectory.write_text(mep_xyz(log.path), encoding="utf-8")
    channel_trajectories: dict[str, Path] = {}
    for name, channel_path in log.channel_paths.items():
        channel_trajectories[name] = mep_xyz_path(path, name)
        channel_trajectories[name].write_text(mep_xyz(channel_path), encoding="utf-8")
    path.write_text(render(log, trajectory, channel_trajectories), encoding="utf-8")
    return path


def mep_xyz_path(report: Path, channel: str | None = None) -> Path:
    """The path-geometry file of a report: ``h3.out`` gives ``h3_mep.xyz``.

    For a ``channel``, ``c6h6_oh.out`` gives ``c6h6_oh_<channel>_mep.xyz``.
    """
    infix = "" if channel is None else f"_{channel}"
    return report.with_name(f"{report.stem}{infix}_mep.xyz")


def mep_xyz(path: ReactionPath) -> str:
    """Multi-frame XYZ text of a reaction path, one frame per point in s order.

    Coordinates are in ångström. Each comment line holds ``key=value`` pairs
    (``index``, ``s_bohr``, ``energy_hartree``, ``v_mep_kcal_mol``, relative
    to the reactants), which ASE reads into ``atoms.info``.
    """
    lines: list[str] = []
    for i in np.argsort(path.s, kind="stable"):
        mol = path.molecules[i]
        v_mep = (path.energies[i] - path.reference_energy) * HARTREE_TO_KCAL_PER_MOL
        lines.append(str(mol.n_atoms))
        lines.append(
            f"index={int(i)} s_bohr={float(path.s[i]):.6f} "
            f"energy_hartree={float(path.energies[i]):.10f} "
            f"v_mep_kcal_mol={float(v_mep):.6f}"
        )
        for symbol, (x, y, z) in zip(mol.symbols, mol.coords_angstrom, strict=True):
            lines.append(f"{symbol:<3}{x:14.8f}{y:14.8f}{z:14.8f}")
    return "\n".join(lines) + "\n"


def render(
    log: RunLog,
    trajectory: Path | None = None,
    channel_trajectories: dict[str, Path] | None = None,
) -> str:
    """Return the report text: the sections in order, ending with the outcome.

    ``trajectory`` names the file the path geometries were written to, and
    ``channel_trajectories`` the file of each channel's path.
    """
    from pyvtst import __version__  # noqa: PLC0415

    spec = log.spec
    out: list[str] = []
    header = [
        f"pyvtst {__version__}",
        f"date:  {log.started.isoformat(timespec='seconds')}",
        f"input: {spec.path}",
    ]
    if spec.title is not None:
        header.append(f"title: {spec.title}")
    _section(out, "PYVTST", header)
    _section(out, "INPUT", spec.text.rstrip("\n").splitlines())
    _section(out, "SETTINGS", _settings(log))
    if spec.channels is None:
        if log.points is not None:
            _section(out, "STATIONARY POINTS", _stationary_points(log, log.points))
        if log.results and isinstance(log.results[0], RateResult):
            assert spec.ts is not None
            degeneracy = path_degeneracy(spec.reactants, spec.ts)
            _section(out, "BARRIER", _barrier(log.results[0], degeneracy))
        if log.path is not None:
            _section(out, "REACTION PATH", _path(log.path, trajectory))
    else:
        if log.channel_points:
            _section(out, "STATIONARY POINTS", _channel_stationary_points(log))
        if log.results:
            _section(out, "BARRIER", _channel_barriers(log))
        if log.channel_paths:
            _section(
                out,
                "REACTION PATH",
                _channel_path_lines(log, channel_trajectories or {}),
            )
    if log.results:
        _section(out, "RATE CONSTANTS", _rates(log))
    _section(out, "WARNINGS", log.warnings or ["none"])
    out.append(RULE)
    exc = log.exception
    if exc is None:
        out.append("pyvtst finished normally")
    elif isinstance(exc, Terminated):
        out.append("pyvtst stopped with an error: terminated by SIGTERM")
    elif isinstance(exc, KeyboardInterrupt):
        out.append("pyvtst stopped with an error: interrupted")
    elif isinstance(exc, JobsPendingError):
        out.append(f"pyvtst stopped: {exc}")
        out.append("pending jobs (scheduler, identifier, directory):")
        out.extend(
            f"  {job.scheduler}  {job.identifier}  {job.directory}" for job in exc.jobs
        )
    else:
        out.append(f"pyvtst stopped with an error: {exc}")
    return "\n".join(out) + "\n"


def _section(out: list[str], title: str, lines: list[str]) -> None:
    out.extend([RULE, title, RULE, *lines, ""])


def _adapter(label: str, spec: AdapterSpec) -> list[str]:
    lines = [f"{label}: {spec.type}"]
    lines += [f"  {name} = {value!r}" for name, value in spec.options]
    return lines


def _default_optimizer(registry: Registry) -> list[str]:
    # Reaction builds GeometricOptimizer() when no optimizer is given.
    entry = (
        registry.optimizers.get("geometric") or DEFAULT_REGISTRY.optimizers["geometric"]
    )
    lines = ["optimizer: geometric (default)"]
    lines += [f"  {f.name} = {f.default!r}" for f in entry.fields]
    return lines


def _settings(log: RunLog) -> list[str]:
    spec = log.spec
    lines = _adapter("engine", spec.engine)
    if spec.high_level is not None:
        lines += _adapter("high-level engine", spec.high_level)
    if spec.optimizer is not None:
        lines += _adapter("optimizer", spec.optimizer)
    else:
        lines += _default_optimizer(log.registry)
    if spec.scheduler is not None:
        lines += _adapter("scheduler", spec.scheduler)
    lines.append(f"jobs: {spec.jobs}")
    lines.append(f"freq_scale: {spec.freq_scale:g}")
    lines.append(f"store: {spec.store if spec.store is not None else 'in memory'}")
    lines.append("inline geometries: angstrom unless 'units' says otherwise")
    if spec.channels is None:
        if spec.needs_path:
            lines += _mep_settings("reaction path", spec.mep)
        return lines
    lines.append(f"channels: {', '.join(c.name for c in spec.channels)}")
    for channel in spec.channels:
        if spec.channel_needs_path(channel):
            lines += _mep_settings(
                f"reaction path of channel {channel.name}", spec.channel_mep(channel)
            )
    return lines


def _mep_settings(label: str, mep: MEPSpec | None) -> list[str]:
    if mep is None:
        return [f"{label}: compute_mep() defaults"]
    return [
        f"{label}:",
        *(f"  {name} = {value!r}" for name, value in mep.kwargs.items()),
    ]


def _stationary_points(log: RunLog, points: StationaryPoints) -> list[str]:
    spec = log.spec
    assert spec.ts is not None
    dual = next(
        (
            r.dual_level
            for r in log.results
            if isinstance(r, RateResult) and r.dual_level
        ),
        None,
    )
    entries = _entries(spec.reactants, spec.ts, spec.products, points)
    hl_energies = None if dual is None else _hl_energies(dual)
    return _species(entries, hl_energies)


def _entries(
    reactants: tuple[Molecule, ...] | None,
    ts: Molecule,
    products: tuple[Molecule, ...] | None,
    points: StationaryPoints,
) -> list[tuple[str, Molecule, StationaryPoint]]:
    """``(role, input molecule, stationary point)`` in report order.

    ``reactants`` is ``None`` to leave the reactants out.
    """
    entries: list[tuple[str, Molecule, StationaryPoint]] = []
    if reactants is not None:
        entries += [
            ("reactant", m, p) for m, p in zip(reactants, points.reactants, strict=True)
        ]
    entries.append(("transition state", ts, points.ts))
    if products is not None and points.products is not None:
        entries += [
            ("product", m, p) for m, p in zip(products, points.products, strict=True)
        ]
    return entries


def _channel_stationary_points(log: RunLog) -> list[str]:
    """The reactants once, then each channel's transition state and products."""
    spec = log.spec
    assert spec.channels is not None
    lines: list[str] = []
    for n, channel in enumerate(spec.channels):
        points = log.channel_points.get(channel.name)
        if points is None:
            continue
        dual = _channel_dual(log, channel.name)
        hl = None if dual is None else _hl_energies(dual)
        if n == 0:
            entries = _entries(spec.reactants, channel.ts, None, points)[:-1]
            lines += _species(entries, None if hl is None else hl[: len(entries)])
            lines.append("")
        lines.append(f"channel {channel.name}")
        entries = _entries(None, channel.ts, channel.products, points)
        n_reactants = len(spec.reactants)
        lines += _species(entries, None if hl is None else hl[n_reactants:])
        lines.append("")
    return lines[:-1]


def _channel_dual(log: RunLog, name: str) -> DualLevelResult | None:
    for result in log.results:
        # A file with channels gives only MultiChannelResult jobs.
        assert isinstance(result, MultiChannelResult)
        dual = result.channels[name].dual_level
        if dual is not None:
            return dual
    return None


def _species(
    entries: list[tuple[str, Molecule, StationaryPoint]],
    hl_energies: list[float] | None,
) -> list[str]:
    lines: list[str] = []
    for n, (role, guess, sp) in enumerate(entries):
        mol = sp.molecule
        lines.append(f"{role} {guess.name!r}")
        lines.append(
            f"  charge {mol.charge}  mult {mol.mult}  "
            f"symmetry number {mol.symmetry_number}  "
            f"optical isomers {mol.optical_isomers}"
        )
        if guess.electronic_levels is not None:
            lines.append("  electronic levels (degeneracy, energy in cm^-1):")
            lines += [f"    {g:<3d}{e:12.3f}" for g, e in guess.electronic_levels]
        lines.append(f"  energy: {sp.energy:.10f} hartree")
        if hl_energies is not None and n < len(hl_energies):
            lines.append(f"  high-level energy: {hl_energies[n]:.10f} hartree")
        lines.append("  geometry (angstrom):")
        for symbol, (x, y, z) in zip(mol.symbols, mol.coords_angstrom, strict=True):
            lines.append(f"    {symbol:<3}{x:14.6f}{y:14.6f}{z:14.6f}")
        lines.append(f"  frequencies (cm^-1, scale {sp.freq_scale:g}):")
        freqs = [_frequency(float(v)) for v in sp.frequencies]
        if not freqs:
            lines.append("    none")
        for i in range(0, len(freqs), FREQS_PER_LINE):
            lines.append("    " + "".join(freqs[i : i + FREQS_PER_LINE]))
        lines.append("")
    return lines[:-1]


def _frequency(value: float) -> str:
    return f"{abs(value):11.2f}" + ("i" if value < 0 else " ")


def _path(path: ReactionPath, trajectory: Path | None) -> list[str]:
    lines = [
        f"s from {float(path.s[0]):.4f} to {float(path.s[-1]):.4f} bohr, "
        f"{len(path.s)} points, method {path.method}, ds {path.ds:g} bohr",
        f"reactant side: {_STOP_TEXT.get(path.stop_reactant, path.stop_reactant)}",
        f"product side:  {_STOP_TEXT.get(path.stop_product, path.stop_product)}",
    ]
    if trajectory is not None:
        lines.append(f"geometries (angstrom): {trajectory.name}")
    return lines


def _channel_path_lines(log: RunLog, trajectories: dict[str, Path]) -> list[str]:
    lines: list[str] = []
    for name, path in log.channel_paths.items():
        lines.append(f"channel {name}")
        lines += ["  " + line for line in _path(path, trajectories.get(name))]
    return lines


def _channel_barriers(log: RunLog) -> list[str]:
    spec = log.spec
    assert spec.channels is not None
    first = log.results[0]
    assert isinstance(first, MultiChannelResult)
    lines: list[str] = []
    for channel in spec.channels:
        degeneracy = path_degeneracy(spec.reactants, channel.ts)
        lines.append(f"channel {channel.name}")
        lines += [
            "  " + line for line in _barrier(first.channels[channel.name], degeneracy)
        ]
    return lines


def _rates(log: RunLog) -> list[str]:
    lines: list[str] = []
    for i, (job, result, fit) in enumerate(
        zip(log.spec.rates, log.results, log.fits, strict=False), start=1
    ):
        if isinstance(result, MultiChannelResult):
            lines.append(f"job {i}")
            lines += _channel_job(log.spec, result, fit)
            continue
        tunneling = job.tunneling if job.tunneling is not None else "none"
        lines.append(f"job {i}: theory {job.theory}, tunneling {tunneling}")
        lines += _rate_table(result)
        lines += _fit_lines(fit if not isinstance(fit, ChannelFits) else None)
        lines.append("")
    return lines[:-1]


def _rate_table(result: RateResult) -> list[str]:
    lines: list[str] = []
    if result.dual_level is not None:
        lines.extend(_ispe_table(result.dual_level))
    lines.append(f"k in {result.units}")
    lines.extend(result.table().splitlines())
    return lines


def _fit_lines(fit: object, label: str = "Arrhenius fit") -> list[str]:
    if isinstance(fit, str):
        return ["", f"{label} failed: {fit}"]
    if fit is not None:
        return ["", *str(fit).splitlines()]
    return []


def _channel_job(spec: InputSpec, result: MultiChannelResult, fit: object) -> list[str]:
    """Each channel's table, then the total table and the fits."""
    lines: list[str] = []
    for name, channel in result.channels.items():
        tunneling = channel.tunneling if channel.tunneling is not None else "none"
        lines.append(f"channel {name}: theory {channel.theory}, tunneling {tunneling}")
        lines += _rate_table(channel)
        lines.append("")
    lines.append("total of all channels")
    lines.extend(result.table().splitlines())
    if isinstance(fit, ChannelFits):
        lines += _fit_lines(fit.total, "Arrhenius fit of the total")
        lines += _fit_lines(fit.channels, "Arrhenius fits of the channels")
    lines.append("")
    return lines


def _hl_energies(dual: DualLevelResult) -> list[float]:
    """The HL energies in report order: reactants, transition state, products."""
    return [*dual.hl_reactants, dual.hl_ts, *(dual.hl_products or ())]


def _barrier(result: RateResult, degeneracy: float) -> list[str]:
    dual = result.dual_level
    if dual is None:
        lines = [f"ZPE-corrected barrier dE0: {result.barrier_kcal:.4f} kcal/mol"]
    else:
        ll, hl = dual.barrier_ll_kcal, dual.barrier_hl_kcal
        lines = [
            f"low-level ZPE-corrected barrier dE0:  {ll:.4f} kcal/mol",
            f"high-level ZPE-corrected barrier dE0: {hl:.4f} kcal/mol",
        ]
    lines.append(
        f"reaction-path degeneracy L: {degeneracy:g} "
        "(from the symmetry numbers and optical isomers)"
    )
    return lines


def _ispe_table(dual: DualLevelResult) -> list[str]:
    """The ISPE nodes of a job that uses a path; nothing without a correction."""
    if dual.correction is None:
        return []
    lines = [
        f"ISPE: s0 = {dual.correction.s0:.6f} bohr, "
        f"L = {dual.correction.length:.6f} bohr",
        f"conventional TST dividing surface: s = {dual.s_tst:.4f} bohr",
        f"maximum of the corrected V_MEP: {dual.v_max_kcal:.4f} kcal/mol "
        "above the reactants",
        f"{'s (bohr)':>12}{'z':>12}{'dV (kcal/mol)':>16}",
    ]
    for s, z, dv in zip(
        dual.correction.nodes_s,
        dual.correction.nodes_z,
        dual.correction.nodes_dv,
        strict=True,
    ):
        lines.append(f"{s:12.4f}{z:12.6f}{dv * HARTREE_TO_KCAL_PER_MOL:16.6f}")
    lines.append("")
    return lines
