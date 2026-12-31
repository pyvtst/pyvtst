"""Run a validated input: build the adapters and the Reaction, then each job."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from pyvtst.channels import MultiChannelReaction, MultiChannelResult
from pyvtst.core.arrhenius import ArrheniusFit, MultiArrheniusFit
from pyvtst.core.mep import ReactionPath
from pyvtst.inputfile.registry import AdapterEntry, Registry
from pyvtst.inputfile.schema import AdapterSpec, InputSpec, RateJob
from pyvtst.ports import Engine, Optimizer
from pyvtst.reaction import RateResult, Reaction, StationaryPoints
from pyvtst.stores import open_store


@dataclass(frozen=True)
class ChannelFits:
    """The Arrhenius fits of a job of a file with channels.

    Each field is the fit, the fit's error message, or ``None`` when the job
    asks for no fit.
    """

    total: ArrheniusFit | str | None
    channels: MultiArrheniusFit | str | None


class Terminated(KeyboardInterrupt):
    """The run stopped because the process got SIGTERM.

    It is a :class:`KeyboardInterrupt`, so every interrupt path (the
    cancellation of scheduler jobs) also handles it.
    """


@dataclass
class RunLog:
    """What a run produced, filled in as each step finishes.

    Attributes:
        spec: The input.
        registry: The registry the adapters were built from.
        started: When the run started, local time.
        points: The stationary points, once optimized.
        path: The reaction path, once computed (when the run needs one).
        channel_points: For a file with channels, the stationary points of
            each channel, once optimized.
        channel_paths: For a file with channels, the reaction path of each
            channel that needs one, once computed.
        results: One rate result per finished job, in file order: a
            ``RateResult``, or a ``MultiChannelResult`` for a file with
            channels.
        fits: One entry per finished job: its Arrhenius fit, the fit's error
            message, or ``None`` when the job asks for no fit; for a file with
            channels, a :class:`ChannelFits`.
        warnings: The text of every warning issued during the run.
        exception: The exception that stopped the run, or ``None``.
    """

    spec: InputSpec
    registry: Registry
    started: datetime
    points: StationaryPoints | None = None
    path: ReactionPath | None = None
    channel_points: dict[str, StationaryPoints] = field(default_factory=dict)
    channel_paths: dict[str, ReactionPath] = field(default_factory=dict)
    results: list[RateResult | MultiChannelResult] = field(default_factory=list)
    fits: list[ArrheniusFit | str | ChannelFits | None] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    exception: BaseException | None = None


def execute(
    spec: InputSpec,
    registry: Registry,
    *,
    jobs: int | None = None,
    wait: bool = True,
) -> RunLog:
    """Run every step of ``spec``, recording results, warnings and any error.

    ``jobs`` replaces the input's ``jobs`` value when it is not ``None``.
    ``wait=False`` gives the scheduler runner the no-wait mode.

    Exceptions (and Ctrl-C) are recorded in :attr:`RunLog.exception` rather
    than raised, so the caller can report what finished before them.
    """
    log = RunLog(spec, registry, datetime.now().astimezone())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            _steps(spec, registry, log, spec.jobs if jobs is None else jobs, wait)
        except (Exception, KeyboardInterrupt) as exc:
            log.exception = exc
    log.warnings = [str(w.message) for w in caught]
    return log


def _steps(
    spec: InputSpec, registry: Registry, log: RunLog, jobs: int, wait: bool
) -> None:
    runner = None
    if spec.scheduler is not None:
        entry = registry.schedulers[spec.scheduler.type]
        runner = entry.build({**spec.scheduler.kwargs, "wait": wait})
    workdir = str(Path(spec.path).absolute().parent / f"{Path(spec.path).stem}-jobs")

    def build(entry: AdapterEntry, adapter: AdapterSpec) -> Any:
        kwargs = adapter.kwargs
        if runner is not None and entry.accepts_runner:
            # One runner for every adapter, so one poll thread for the run.
            kwargs["runner"] = runner
            if kwargs.get("workdir") is None:
                kwargs["workdir"] = workdir
        return entry.build(kwargs)

    engine = build(registry.engines[spec.engine.type], spec.engine)
    optimizer = None
    if spec.optimizer is not None:
        optimizer = build(registry.optimizers[spec.optimizer.type], spec.optimizer)
    high_level = None
    if spec.high_level is not None:
        high_level = build(registry.engines[spec.high_level.type], spec.high_level)
    if spec.channels is not None:
        _channel_steps(spec, engine, optimizer, high_level, log, jobs)
        return
    assert spec.ts is not None  # the loader gives [ts] or [channels]
    rxn = Reaction(
        spec.reactants,
        spec.ts,
        engine,
        products=spec.products,
        optimizer=optimizer,
        store=spec.store,
        freq_scale=spec.freq_scale,
        high_level=high_level,
        jobs=jobs,
    )
    log.points = rxn.optimize()
    if spec.needs_path:
        kwargs = {} if spec.mep is None else spec.mep.kwargs
        log.path = rxn.compute_mep(**kwargs)  # type: ignore[arg-type]
    for job in spec.rates:
        path = log.path if job.needs_path else None
        result = rxn.rates(
            job.T,
            job.theory,
            job.tunneling,
            path=path,
            high_level_points=job.high_level_points,
            ispe_range=job.ispe_range,
            **_rule(job),
        )
        log.results.append(result)
        log.fits.append(_fit(result, job.arrhenius))


def _channel_steps(
    spec: InputSpec,
    engine: Engine,
    optimizer: Optimizer | None,
    high_level: Engine | None,
    log: RunLog,
    jobs: int,
) -> None:
    """Run a file with channels: one Reaction per channel on one store."""
    assert spec.channels is not None
    store = open_store(spec.store)
    system = MultiChannelReaction(jobs=jobs)
    for channel in spec.channels:
        system.add_channel(
            channel.name,
            Reaction(
                spec.reactants,
                channel.ts,
                engine,
                products=channel.products,
                optimizer=optimizer,
                store=store,
                freq_scale=spec.freq_scale,
                high_level=high_level,
                jobs=jobs,
            ),
        )
    for channel in spec.channels:
        log.channel_points[channel.name] = system[channel.name].optimize()
    for channel in spec.channels:
        if spec.channel_needs_path(channel):
            mep = spec.channel_mep(channel)
            kwargs = {} if mep is None else mep.kwargs
            log.channel_paths[channel.name] = system[channel.name].compute_mep(
                **kwargs  # type: ignore[arg-type]
            )
    for job in spec.rates:
        result = system.rates(
            job.T,
            job.theory,
            job.tunneling,
            high_level_points=job.high_level_points,
            ispe_range=job.ispe_range,
            overrides=_channel_overrides(job, log.channel_paths),
            **_rule(job),
        )
        log.results.append(result)
        log.fits.append(_channel_fits(result, job.arrhenius))


def _rule(job: RateJob) -> dict[str, str]:
    """The job's ``imaginary_modes`` as a keyword argument, when the file has it."""
    if job.imaginary_modes is None:
        return {}
    return {"imaginary_modes": job.imaginary_modes}


def _channel_overrides(
    job: RateJob, paths: dict[str, ReactionPath]
) -> dict[str, dict[str, Any]]:
    """The job's overrides, with the computed path of each channel that needs one."""
    overrides: dict[str, dict[str, Any]] = job.overrides_dict
    for name, path in paths.items():
        if job.channel_needs_path(name):
            overrides.setdefault(name, {})["path"] = path
    return overrides


def _channel_fits(result: MultiChannelResult, model: str | None) -> ChannelFits | None:
    """Fit the total and each channel; keep each fit's error message."""
    if model is None:
        return None
    total: ArrheniusFit | str
    channels: MultiArrheniusFit | str
    try:
        total = result.fit_arrhenius(model)
    except ValueError as exc:
        total = str(exc)
    try:
        channels = result.fit_channels(model)
    except ValueError as exc:
        channels = str(exc)
    return ChannelFits(total, channels)


def _fit(result: RateResult, model: str | None) -> ArrheniusFit | str | None:
    """Fit ``result``, or return the fit's error message so later jobs still run."""
    if model is None:
        return None
    try:
        return result.fit_arrhenius(model)
    except ValueError as exc:
        return str(exc)
