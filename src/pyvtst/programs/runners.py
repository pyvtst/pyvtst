"""Runners: how a Gaussian or ORCA job gets run.

A job is a list of commands for one directory. A runner runs the commands in
order and reports what happened. :class:`LocalRunner` starts local processes.
The scheduler runners send the job to a batch scheduler. This module imports
only the standard library.
"""

from __future__ import annotations

import functools
import subprocess  # nosec B404
import threading
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, ParamSpec, Protocol, TypeVar, runtime_checkable

from pyvtst.ports.errors import ConvergenceError, EngineError
from pyvtst.programs import process

P = ParamSpec("P")
R = TypeVar("R")

__all__ = [
    "Command",
    "Job",
    "JobOutcome",
    "LocalRunner",
    "Resources",
    "Runner",
    "cancel_all",
    "check_runner",
    "checks_executables",
    "note_job",
    "rejects_failed_jobs",
    "use_runner",
]


@dataclass(frozen=True)
class Resources:
    """What a job asks of the machine.

    Attributes:
        cpus: The number of processes or threads.
        memory_mb: The memory that the program uses in MB (Gaussian's
            ``%Mem``, or ORCA's ``maxcore`` times the processes), or ``None``.
            A scheduler runner asks for more than this.
        wall_time: The time limit in seconds, or ``None`` for no limit.
        parallel: ``"threads"`` for one process with several threads (Gaussian)
            or ``"mpi"`` for several processes (ORCA).
    """

    cpus: int = 1
    memory_mb: int | None = None
    wall_time: float | None = None
    parallel: Literal["threads", "mpi"] = "threads"


@dataclass(frozen=True)
class Command:
    """One program call in a job.

    Attributes:
        args: The program and its arguments.
        requires: The name of a file in the job directory. The command runs
            only if this file exists when its turn comes.
        stdout: The name of a file for the standard output, or ``None``.
        stderr: The name of a file for the standard error, or ``None``.
    """

    args: tuple[str, ...]
    requires: str | None = None
    stdout: str | None = None
    stderr: str | None = None


@dataclass(frozen=True)
class Job:
    """The commands of one job and the directory where they run.

    Attributes:
        directory: The new job directory. It holds the input files.
        name: A readable name, for example ``freq-H3``.
        commands: The program calls, in order.
        resources: What the job asks of the machine.
        verbose: Pass the program output through (local runs only).
        inputs: The names of the input files in ``directory``.
        scratch: Name patterns of large scratch files that a scheduler job
            removes before it ends.
    """

    directory: Path
    name: str
    commands: tuple[Command, ...]
    resources: Resources = field(default_factory=Resources)
    verbose: bool = False
    inputs: tuple[str, ...] = ()
    scratch: tuple[str, ...] = ()


@dataclass(frozen=True)
class JobOutcome:
    """What happened to a job.

    Attributes:
        statuses: The exit status of each command that ran, in order. A
            command that was skipped has no entry. ``None`` means that the
            command could not start.
        outputs: The captured output of each command that ran. It is ``""``
            for a command whose output went to a file or to the terminal.
        timed_out: ``True`` if the job was stopped because of the wall time.
        reason: Why a scheduler job failed, as a full sentence with the job
            identifier, or ``None``.
        directory: The directory that holds the outputs, when it is not the
            job directory (a job of an earlier run that the runner found).
    """

    statuses: tuple[int | None, ...]
    outputs: tuple[str, ...]
    timed_out: bool = False
    reason: str | None = None
    directory: Path | None = None


@runtime_checkable
class Runner(Protocol):
    """The interface of a runner."""

    needs_workdir: bool
    checks_executables: bool

    def run(self, job: Job) -> JobOutcome:
        """Run ``job`` and wait for the end."""
        ...

    def cancel(self) -> None:
        """Stop every job that this runner runs now."""
        ...


def use_runner(runner: object, workdir: object) -> Runner | None:
    """Check a ``runner`` argument and the ``workdir`` that goes with it.

    Raises:
        TypeError: ``runner`` is not a runner.
        ValueError: The runner needs a ``workdir`` and there is none.
    """
    if runner is None:
        return None
    checked = check_runner(runner)
    if checked.needs_workdir and workdir is None:
        raise ValueError(
            "workdir: a scheduler job cannot use a temporary directory; "
            "set workdir= to a directory that the compute nodes can reach"
        )
    return checked


def checks_executables(runner: Runner | None) -> bool:
    """Whether the executables are checked on the submit host."""
    return True if runner is None else runner.checks_executables


def check_runner(runner: object) -> Runner:
    """Return ``runner``, or raise ``TypeError`` if it is not a runner."""
    if not isinstance(runner, Runner):
        raise TypeError(
            f"runner: must be a runner such as LocalRunner(), got {runner!r}"
        )
    return runner


# The last job of each thread, so that a rejected result can mark its record.
_LAST_JOB = threading.local()


def note_job(runner: Runner, directory: Path) -> None:
    """Remember the job that this thread ran last."""
    _LAST_JOB.job = (runner, directory)


def rejects_failed_jobs(func: Callable[P, R]) -> Callable[P, R]:
    """Mark the job of a failed call, so that a later run does not reuse it.

    A program engine or optimizer method that raises :class:`EngineError` or
    :class:`ConvergenceError` after its job ends rejects the job's outputs. A
    scheduler runner then submits the job again in a later run.
    """

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        _LAST_JOB.job = None
        try:
            return func(*args, **kwargs)
        except (EngineError, ConvergenceError):
            job = getattr(_LAST_JOB, "job", None)
            if job is not None:
                reject = getattr(job[0], "reject", None)
                if reject is not None:
                    reject(job[1])
            raise

    return wrapper


_LIVE: weakref.WeakSet[Runner] = weakref.WeakSet()
_LIVE_LOCK = threading.Lock()


def register(runner: Runner) -> None:
    """Add ``runner`` to the set that :func:`cancel_all` stops."""
    with _LIVE_LOCK:
        _LIVE.add(runner)


def cancel_all() -> None:
    """Call ``cancel()`` on every runner that exists."""
    with _LIVE_LOCK:
        runners = list(_LIVE)
    for runner in runners:
        runner.cancel()


class LocalRunner:
    """Run each job as local processes, in the job directory.

    Calls from several threads are safe. Each process starts in a new session,
    so ``cancel()`` and a time-out can stop it with every process it started.
    """

    needs_workdir = False
    checks_executables = True

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._live: set[subprocess.Popen[str] | subprocess.Popen[bytes]] = set()
        self._generation = 0
        register(self)

    def __repr__(self) -> str:
        return "LocalRunner()"

    def run(self, job: Job) -> JobOutcome:
        with self._lock:
            generation = self._generation
        deadline = (
            None
            if job.resources.wall_time is None
            else time.monotonic() + job.resources.wall_time
        )
        statuses: list[int | None] = []
        outputs: list[str] = []
        for command in job.commands:
            if command.requires and not (job.directory / command.requires).is_file():
                continue
            with self._lock:
                if generation != self._generation:
                    raise KeyboardInterrupt
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                return JobOutcome(tuple(statuses), tuple(outputs), timed_out=True)
            try:
                status, output = process.execute(
                    list(command.args),
                    job.directory,
                    timeout=remaining,
                    verbose=job.verbose,
                    stdout_path=_path(job, command.stdout),
                    stderr_path=_path(job, command.stderr),
                    on_start=self._add,
                    on_end=self._remove,
                )
            except subprocess.TimeoutExpired:
                return JobOutcome(tuple(statuses), tuple(outputs), timed_out=True)
            statuses.append(status)
            outputs.append(output)
        return JobOutcome(tuple(statuses), tuple(outputs))

    def cancel(self) -> None:
        with self._lock:
            self._generation += 1
            live = list(self._live)
        for proc in live:
            process.kill_process(proc)

    def _add(self, proc: subprocess.Popen[str] | subprocess.Popen[bytes]) -> None:
        with self._lock:
            self._live.add(proc)

    def _remove(self, proc: subprocess.Popen[str] | subprocess.Popen[bytes]) -> None:
        with self._lock:
            self._live.discard(proc)


def _path(job: Job, name: str | None) -> Path | None:
    return None if name is None else job.directory / name
