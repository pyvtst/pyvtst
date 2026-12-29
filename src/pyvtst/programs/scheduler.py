"""Shared code of the scheduler runners: job scripts, job records, polling.

A scheduler runner writes a POSIX shell script into each job directory and
gives it to the scheduler. One thread for each runner asks the scheduler for
the state of all the jobs that the runner waits for, with one query for each
poll. Each job directory holds a job record (:data:`RECORD_NAME`). A later run
with the same ``workdir`` uses the record to find a job that is in the queue or
that has finished, so the job is not submitted again.

The scheduler commands run through ``subprocess``, from a list of arguments and
without a shell. This module imports only the standard library and core.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import shlex
import shutil
import subprocess  # nosec B404
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import ClassVar, Literal

from pyvtst.ports.errors import EngineError, JobsPendingError, PendingJob
from pyvtst.programs.runners import Job, JobOutcome, register

SCRIPT_NAME = "job.sh"
STATUS_NAME = "pyvtst-status"
RECORD_NAME = "pyvtst-job.json"
MEMORY_FACTOR = 1.25
"""The memory request is this factor times the program memory."""

# Seconds that a finished job can stay without a status file, for a shared
# file system that shows new files late.
STATUS_GRACE = 30.0

StateKind = Literal["queued", "running", "held", "done", "failed", "gone"]


@dataclass(frozen=True)
class State:
    """The state of a job as the scheduler reports it.

    Attributes:
        kind: ``"queued"`` (waits for a start), ``"running"``, ``"held"``,
            ``"done"`` (the scheduler no longer runs it), ``"failed"`` (the
            scheduler stopped it) or ``"gone"`` (the scheduler does not know
            it).
        reason: The scheduler's state name or reason, or ``None``.
        timed_out: The scheduler stopped the job at its time limit.
    """

    kind: StateKind
    reason: str | None = None
    timed_out: bool = False


@dataclass
class _Watch:
    """A job that the runner waits for."""

    identifier: str
    directory: Path
    submitted: float
    started: bool = False
    ended_since: float | None = None
    cancelled: bool = False
    state: State | None = None
    failure: str | None = None
    done: threading.Event = field(default_factory=threading.Event)


def _positive(value: object, name: str, *, allow_none: bool) -> float | None:
    if value is None and allow_none:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name}: must be a positive number, got {value!r}")
    return float(value)


def _lines(value: object, name: str) -> tuple[str, ...]:
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ValueError(f"{name}: must be a list of strings, got {value!r}")
    if not all(isinstance(line, str) for line in value):
        raise ValueError(f"{name}: must be a list of strings, got {value!r}")
    return tuple(value)


def optional_text(value: object, name: str) -> str | None:
    """Return ``value`` if it is ``None`` or a non-empty string."""
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name}: must be a non-empty string, got {value!r}")
    return value


class SchedulerRunner(ABC):
    """The base of the scheduler runners, for example :class:`HTCondorRunner`.

    Subclasses give the scheduler name, the commands and the four scheduler
    steps: write the submission, submit, query and remove.
    """

    name: ClassVar[str] = ""
    commands: ClassVar[tuple[str, ...]] = ()
    needs_workdir = True
    checks_executables = False
    status_grace: float = STATUS_GRACE

    def __init__(
        self,
        *,
        setup: Sequence[str] = (),
        extra: Sequence[str] = (),
        memory_mb: int | None = None,
        queue_timeout: float | None = None,
        poll_interval: float = 30.0,
        wait: bool = True,
    ) -> None:
        self.setup = _lines(setup, "setup")
        self.extra = _lines(extra, "extra")
        if memory_mb is not None and (
            isinstance(memory_mb, bool)
            or not isinstance(memory_mb, int)
            or memory_mb < 1
        ):
            raise ValueError(
                f"memory_mb: must be a positive integer or None, got {memory_mb!r}"
            )
        self.memory_mb = memory_mb
        self.queue_timeout = _positive(queue_timeout, "queue_timeout", allow_none=True)
        interval = _positive(poll_interval, "poll_interval", allow_none=False)
        assert interval is not None
        self.poll_interval = interval
        if not isinstance(wait, bool):
            raise ValueError(f"wait: must be True or False, got {wait!r}")
        self.wait = wait
        self._paths = {command: locate(command) for command in self.commands}
        self._lock = threading.Lock()
        self._watches: dict[int, _Watch] = {}
        self._wake = threading.Condition(self._lock)
        self._poller: threading.Thread | None = None
        self._indexes: dict[Path, dict[str, list[Path]]] = {}
        self._known: dict[str, State] = {}
        self._generation = 0
        register(self)

    # --- The steps of each scheduler -----------------------------------------

    @abstractmethod
    def _write_submission(self, job: Job, script: str) -> None:
        """Write the job script and the files that the scheduler needs."""

    @abstractmethod
    def _submit(self, job: Job) -> str:
        """Submit ``job`` and return its identifier."""

    @abstractmethod
    def _query(self, identifiers: Sequence[str]) -> dict[str, State]:
        """The state of each job; a job that the scheduler does not know is
        left out."""

    @abstractmethod
    def _remove(self, identifiers: Sequence[str]) -> None:
        """Remove the jobs from the scheduler."""

    def _prologue(self, job: Job) -> list[str]:
        """Lines of the job script before the commands (directives)."""
        return []

    @abstractmethod
    def _shared_directory(self) -> bool:
        """Whether the job runs in its job directory on a shared file system."""

    # --- Helpers for subclasses ------------------------------------------------

    def _command(
        self, args: Sequence[str], cwd: Path | None = None
    ) -> subprocess.CompletedProcess[str]:
        """Run a scheduler command; ``args[0]`` is the command name."""
        full = [self._paths[args[0]], *args[1:]]
        # A list of arguments and no shell; the commands were found on PATH.
        return subprocess.run(  # nosec B603
            full,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )

    def _request_mb(self, job: Job) -> int | None:
        """The memory request in MB: ``memory_mb``, else 1.25 times the
        program memory, rounded up."""
        if self.memory_mb is not None:
            return self.memory_mb
        program = job.resources.memory_mb
        return None if program is None else math.ceil(MEMORY_FACTOR * program)

    @staticmethod
    def _minutes(job: Job) -> int | None:
        """The wall time in whole minutes, rounded up, or ``None``."""
        wall = job.resources.wall_time
        return None if wall is None else max(1, math.ceil(wall / 60.0))

    # --- The Runner interface ------------------------------------------------

    def __repr__(self) -> str:
        return f"{type(self).__name__}(wait={self.wait})"

    def run(self, job: Job) -> JobOutcome:
        with self._lock:
            generation = self._generation
        fingerprint = job_fingerprint(self.name, job)
        root = job.directory.parent
        found = self._attach(root, fingerprint)
        if found is not None:
            directory, identifier, submitted, finished = found
            # The new directory holds only the input files.
            shutil.rmtree(job.directory, ignore_errors=True)
            if finished:
                return self._outcome(identifier, directory, State("done"))
        else:
            directory = job.directory
            if self._cancelled_since(generation):
                raise KeyboardInterrupt
            identifier, submitted = self._submit_new(job, root, fingerprint)
        if not self.wait:
            raise JobsPendingError([PendingJob(self.name, identifier, directory)])
        watch = _Watch(identifier, directory, submitted)
        self._watch(watch)
        if self._cancelled_since(generation):
            # cancel() came while this job was submitted.
            self._cancel([watch])
            raise KeyboardInterrupt
        try:
            while not watch.done.wait(1.0):
                pass
        except KeyboardInterrupt:
            self._cancel([watch])
            raise
        if watch.cancelled:
            raise KeyboardInterrupt
        return self._outcome(identifier, directory, watch.state, watch.failure)

    def cancel(self) -> None:
        with self._lock:
            self._generation += 1
            watches = list(self._watches.values())
        self._cancel(watches)

    def _cancelled_since(self, generation: int) -> bool:
        with self._lock:
            return self._generation != generation

    def reject(self, directory: Path) -> None:
        """Mark the job in ``directory`` as failed, so no run uses it again."""
        update_record(directory, state="failed")

    # --- Submission and attachment -------------------------------------------

    def _submit_new(self, job: Job, root: Path, fingerprint: str) -> tuple[str, float]:
        self._write_submission(job, self._script(job))
        submitted = time.time()
        write_record(
            job.directory,
            {
                "scheduler": self.name,
                "identifier": None,
                "fingerprint": fingerprint,
                "submitted": submitted,
                "state": "submitted",
            },
        )
        try:
            identifier = self._submit(job)
        except EngineError:
            update_record(job.directory, state="failed")
            raise
        update_record(job.directory, identifier=identifier)
        with self._lock:
            self._indexes.setdefault(root, {}).setdefault(fingerprint, []).append(
                job.directory
            )
        return identifier, submitted

    def _attach(
        self, root: Path, fingerprint: str
    ) -> tuple[Path, str, float, bool] | None:
        """A usable earlier job with this fingerprint: its directory,
        identifier, submission time and whether it finished."""
        index = self._index(root)
        candidates = []
        for directory in index.get(fingerprint, []):
            record = read_record(directory)
            if record is None or record.get("scheduler") != self.name:
                continue
            identifier = record.get("identifier")
            if not isinstance(identifier, str) or record.get("state") != "submitted":
                continue
            submitted = record.get("submitted")
            when = float(submitted) if isinstance(submitted, int | float) else 0.0
            candidates.append((when, directory, identifier))
        for when, directory, identifier in sorted(candidates, reverse=True):
            statuses = read_status(directory)
            if statuses is not None:
                if statuses and statuses[0] == 0:
                    return directory, identifier, when, True
                continue
            state = self._state_of(identifier)
            if state.kind in ("queued", "running", "held"):
                return directory, identifier, when, False
        return None

    def _index(self, root: Path) -> dict[str, list[Path]]:
        """The job directories under ``root`` by fingerprint; read once."""
        with self._lock:
            if root in self._indexes:
                return self._indexes[root]
        index: dict[str, list[Path]] = {}
        open_ids: list[str] = []
        # The new job directory is in root, so root exists.
        for directory in sorted(root.iterdir()):
            record = read_record(directory)
            if record is None or record.get("scheduler") != self.name:
                continue
            fingerprint = record.get("fingerprint")
            if not isinstance(fingerprint, str):
                continue
            index.setdefault(fingerprint, []).append(directory)
            identifier = record.get("identifier")
            if (
                isinstance(identifier, str)
                and record.get("state") == "submitted"
                and read_status(directory) is None
            ):
                open_ids.append(identifier)
        # One query for all the jobs of earlier runs that may still run.
        states = self._safe_query(open_ids) if open_ids else {}
        with self._lock:
            for identifier in open_ids:
                self._known[identifier] = states.get(identifier, State("gone"))
            return self._indexes.setdefault(root, index)

    def _state_of(self, identifier: str) -> State:
        with self._lock:
            known = self._known.get(identifier)
        if known is not None:
            return known
        states = self._safe_query([identifier])
        return states.get(identifier, State("gone"))

    def _safe_query(self, identifiers: Sequence[str]) -> dict[str, State]:
        try:
            return self._query(identifiers)
        except (OSError, ValueError):
            return {}

    # --- The job script --------------------------------------------------------

    def _script(self, job: Job) -> str:
        """The POSIX shell script of ``job``."""
        lines = ["#!/bin/sh", *self._prologue(job)]
        lines.append(f"# pyvtst job {job.name}")
        if self._shared_directory():
            lines.append(f"cd {shlex.quote(str(job.directory))} || exit 1")
        lines.extend(self.setup)
        lines.append(': "${GAUSS_SCRDIR:=${TMPDIR:-$PWD}}"; export GAUSS_SCRDIR')
        part = shlex.quote(STATUS_NAME + ".part")
        lines.append(f"rm -f {part}")
        for index, command in enumerate(job.commands):
            call = " ".join(shlex.quote(arg) for arg in command.args)
            if command.stdout:
                call += f" > {shlex.quote(command.stdout)}"
            if command.stderr:
                call += f" 2> {shlex.quote(command.stderr)}"
            step = [call, f'echo "{index} $?" >> {part}']
            if command.requires:
                lines.append(f"if [ -f {shlex.quote(command.requires)} ]; then")
                lines.extend(f"  {line}" for line in step)
                lines.append("fi")
            else:
                lines.extend(step)
        if job.scratch:
            # The patterns are simple globs; they stay unquoted.
            lines.append("rm -f " + " ".join(job.scratch))
        lines.append(f"mv {part} {shlex.quote(STATUS_NAME)}")
        return "\n".join(lines) + "\n"

    # --- Waiting -----------------------------------------------------------------

    def _watch(self, watch: _Watch) -> None:
        with self._lock:
            self._watches[id(watch)] = watch
            if self._poller is None or not self._poller.is_alive():
                self._poller = threading.Thread(
                    target=self._poll_loop,
                    name=f"pyvtst-{self.name}-poll",
                    daemon=True,
                )
                self._poller.start()

    def _poll_loop(self) -> None:
        while True:
            with self._lock:
                self._wake.wait(self.poll_interval)
                watches = list(self._watches.values())
                if not watches:
                    self._poller = None
                    return
            try:
                self._poll(watches)
            except Exception:
                # A failed query is tried again at the next poll.
                continue

    def _poll(self, watches: list[_Watch]) -> None:
        states = self._query([w.identifier for w in watches])
        now = time.time()
        held: list[_Watch] = []
        late: list[_Watch] = []
        for watch in watches:
            state = states.get(watch.identifier, State("gone"))
            if state.kind == "running":
                watch.started = True
            if state.kind == "held":
                watch.failure = (
                    f"{self.name} job {watch.identifier} was held and removed: "
                    f"{state.reason or 'no reason given'}"
                )
                held.append(watch)
            elif state.kind == "queued":
                timeout = self.queue_timeout
                if timeout is not None and now - watch.submitted > timeout:
                    watch.failure = (
                        f"{self.name} job {watch.identifier} did not start within "
                        f"{timeout:g} s and was removed"
                    )
                    late.append(watch)
            elif state.kind == "failed":
                self._finish(watch, state)
            elif state.kind in ("done", "gone"):
                if read_status(watch.directory) is not None:
                    self._finish(watch, State("done"))
                elif watch.ended_since is None:
                    watch.ended_since = now
                elif now - watch.ended_since > self.status_grace:
                    watch.failure = (
                        f"{self.name} job {watch.identifier} ended without "
                        f"writing {STATUS_NAME}"
                        + (f" (state {state.reason})" if state.reason else "")
                    )
                    self._finish(watch, State("failed", state.reason))
        stopped = held + late
        if stopped:
            self._remove([w.identifier for w in stopped])
            for watch in stopped:
                self._finish(watch, State("failed"))

    def _finish(self, watch: _Watch, state: State) -> None:
        watch.state = state
        if state.kind == "failed":
            update_record(watch.directory, state="failed")
        with self._lock:
            self._watches.pop(id(watch), None)
        watch.done.set()

    def _cancel(self, watches: Iterable[_Watch]) -> None:
        open_watches = [w for w in watches if not w.done.is_set()]
        if not open_watches:
            return
        with contextlib.suppress(OSError, EngineError):
            self._remove([w.identifier for w in open_watches])
        for watch in open_watches:
            watch.cancelled = True
            update_record(watch.directory, state="cancelled")
            with self._lock:
                self._watches.pop(id(watch), None)
            watch.done.set()

    def _outcome(
        self,
        identifier: str,
        directory: Path,
        state: State | None,
        failure: str | None = None,
    ) -> JobOutcome:
        if state is not None and state.kind == "failed":
            if failure is None:
                if state.timed_out:
                    failure = (
                        f"{self.name} job {identifier} was stopped at its time limit"
                    )
                else:
                    failure = (
                        f"{self.name} job {identifier} was stopped by the scheduler: "
                        f"{state.reason or 'no reason given'}"
                    )
            return JobOutcome(
                (),
                (),
                timed_out=state.timed_out,
                reason=failure,
                directory=directory,
            )
        statuses = read_status(directory) or ()
        return JobOutcome(tuple(statuses), ("",) * len(statuses), directory=directory)


# --- Job records, status files and fingerprints ----------------------------


def job_fingerprint(scheduler: str, job: Job) -> str:
    """A SHA-256 of the scheduler, the input files, the commands and the
    resources of ``job``. The job directory is not part of it."""
    files = {}
    for name in sorted(job.inputs):
        path = job.directory / name
        files[name] = path.read_text(encoding="utf-8") if path.is_file() else None
    data = {
        "scheduler": scheduler,
        "files": files,
        "commands": [asdict(command) for command in job.commands],
        "resources": asdict(job.resources),
        "scratch": list(job.scratch),
    }
    text = json.dumps(data, sort_keys=True, default=list)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_record(directory: Path) -> dict[str, object] | None:
    """The job record in ``directory``, or ``None`` if it cannot be read."""
    try:
        data = json.loads((directory / RECORD_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def write_record(directory: Path, record: dict[str, object]) -> None:
    """Write the job record; a reader sees the old or the new record."""
    part = directory / (RECORD_NAME + ".part")
    part.write_text(json.dumps(record, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(part, directory / RECORD_NAME)


def update_record(directory: Path, **changes: object) -> None:
    """Change fields of the job record in ``directory``, if there is one."""
    record = read_record(directory)
    if record is None:
        return
    record.update(changes)
    with contextlib.suppress(OSError):
        write_record(directory, record)


def read_status(directory: Path) -> list[int | None] | None:
    """The exit status of each command that ran, from the status file, or
    ``None`` when there is no status file."""
    try:
        text = (directory / STATUS_NAME).read_text(encoding="utf-8")
    except OSError:
        return None
    statuses: dict[int, int | None] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        statuses[int(parts[0])] = (
            int(parts[1]) if parts[1].lstrip("-").isdigit() else None
        )
    return [statuses[i] for i in sorted(statuses)]


def locate(command: str) -> str:
    """The path of a scheduler command on ``PATH``.

    Raises:
        FileNotFoundError: The command is not on ``PATH``.
    """
    found = shutil.which(command)
    if found is None:
        raise FileNotFoundError(
            f"cannot find {command}: the scheduler commands must be on PATH"
        )
    return found
