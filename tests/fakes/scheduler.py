"""The shared part of the fake scheduler commands.

The fakes keep the queue as one JSON file for each job in a state directory,
named by ``$FAKE_SCHEDULER_STATE``. A submission starts a worker process that
runs ``job.sh`` with ``sh``, unless ``$FAKE_SCHEDULER_MODE`` is ``idle``: then
each job stays in the queue until a test changes it. With ``reject``, every
submission fails. Every command call is
recorded in ``calls.jsonl``.

The fakes need ``sh`` and ``fcntl``, so they work on Linux and macOS only.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tests.fakes.program import python_program

if sys.platform != "win32":
    import fcntl

ROOT = Path(__file__).resolve().parents[2]
STATE_VARIABLE = "FAKE_SCHEDULER_STATE"
MODE_VARIABLE = "FAKE_SCHEDULER_MODE"

Job = dict[str, Any]


def state_dir() -> Path:
    return Path(os.environ[STATE_VARIABLE])


@contextlib.contextmanager
def locked() -> Iterator[None]:
    """Hold the lock of the state directory."""
    path = state_dir() / "lock"
    with open(path, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def record_call(name: str, args: list[str]) -> None:
    with locked(), open(state_dir() / "calls.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps([name, *args]) + "\n")


def job_path(identifier: str) -> Path:
    return state_dir() / "jobs" / f"{identifier}.json"


def load(identifier: str) -> Job | None:
    try:
        return dict(json.loads(job_path(identifier).read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return None


def save(job: Job) -> None:
    path = job_path(str(job["id"]))
    part = path.with_suffix(".part")
    part.write_text(json.dumps(job), encoding="utf-8")
    os.replace(part, path)


def change(identifier: str, func: Callable[[Job], None]) -> Job | None:
    """Apply ``func`` to a job under the lock and save it."""
    with locked():
        job = load(identifier)
        if job is None:
            return None
        func(job)
        save(job)
        return job


def all_jobs() -> list[Job]:
    folder = state_dir() / "jobs"
    if not folder.is_dir():
        return []
    jobs = [load(p.stem) for p in folder.glob("*.json")]
    return sorted((j for j in jobs if j is not None), key=lambda j: int(j["id"]))


def rejected() -> bool:
    """Whether the submission commands must fail (mode ``reject``)."""
    if os.environ.get(MODE_VARIABLE) == "reject":
        print("ERROR: the queue does not accept jobs", file=sys.stderr)
        return True
    return False


def new_job(fields: Job) -> Job:
    """Add a queued job with the next identifier and start its worker."""
    folder = state_dir() / "jobs"
    folder.mkdir(parents=True, exist_ok=True)
    with locked():
        number = max((int(p.stem) for p in folder.glob("*.json")), default=100) + 1
        job: Job = {"id": str(number), "status": "queued", **fields}
        save(job)
    if os.environ.get(MODE_VARIABLE, "run") != "idle":
        start_worker(job["id"])
    return job


def start_worker(identifier: str) -> None:
    source = (
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from tests.fakes.scheduler import worker\n"
        f"worker({identifier!r})\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", source],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    change(identifier, lambda j: j.update(pid=proc.pid))


def worker(identifier: str) -> None:
    """Run the job script as the execute point does, then end the job."""

    def begin(j: Job) -> None:
        if j.get("status") == "queued":
            j["status"] = "running"

    job = change(identifier, begin)
    if job is None or job.get("status") != "running":
        return
    directory = Path(job["dir"])
    command = job.get("command")
    if command is not None:
        # The local universe: the command runs on the access point, in the
        # initial directory, with the environment of the submitter.
        out_path = directory / job.get("stdout", "fake.out")
        err_path = directory / (job.get("stderr") or "fake.err")
        with open(out_path, "w") as out, open(err_path, "w") as err:
            code = subprocess.call(command, cwd=directory, stdout=out, stderr=err)
        change(identifier, lambda j: finish(j, code))
        return
    if job.get("transfer"):
        run_dir = state_dir() / "execute" / identifier
        run_dir.mkdir(parents=True)
        for name in ["job.sh", *job.get("inputs", [])]:
            shutil.copy2(directory / name, run_dir / name)
    else:
        run_dir = directory
    with open(directory / job.get("stdout", "fake.out"), "w") as out:
        code = subprocess.call(["sh", "job.sh"], cwd=run_dir, stdout=out, stderr=out)
    if job.get("transfer"):
        # HTCondor copies back every file that the job made or changed.
        sent = {"job.sh", *job.get("inputs", [])}
        for path in run_dir.iterdir():
            if path.is_file() and path.name not in sent:
                shutil.copy2(path, directory / path.name)

    change(identifier, lambda j: finish(j, code))


def finish(j: Job, code: int) -> None:
    if j.get("status") == "running":
        j["status"] = "completed"
        j["exit_code"] = code


def stop(identifier: str, reason: str) -> None:
    """Remove a job: stop its worker and mark it as removed."""

    def remove(j: Job) -> None:
        pid = j.get("pid")
        if pid and j.get("status") == "running":
            # HTCondor sends SIGTERM to a local-universe job first.
            kill = signal.SIGTERM if j.get("command") else signal.SIGKILL
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(int(pid), kill)
        j["status"] = "removed"
        j["remove_reason"] = reason
        j.pop("hold_reason", None)

    change(identifier, remove)


def record_of(directory: Path | str) -> dict[str, Any]:
    """The job record in ``directory``; it must exist."""
    data = json.loads((Path(directory) / "pyvtst-job.json").read_text())
    assert isinstance(data, dict)
    return data


def ids_from(args: list[str]) -> list[str]:
    """The job identifiers among the arguments (``12``, ``12.0``, ``1,2``)."""
    found = []
    for arg in args:
        for part in arg.split(","):
            head = part.split(".")[0]
            if head.isdigit():
                found.append(head)
    return found


@dataclass(frozen=True)
class FakeScheduler:
    """Installed fake commands, their state and the record of their calls."""

    bin_dir: Path
    state: Path

    def jobs(self) -> list[Job]:
        with _state(self.state):
            return all_jobs()

    def job(self, identifier: str) -> Job:
        with _state(self.state):
            job = load(identifier)
        assert job is not None, identifier
        return job

    def change(self, identifier: str, **fields: Any) -> None:
        with _state(self.state):
            change(identifier, lambda j: j.update(fields))

    def start(self, identifier: str) -> None:
        """Start the worker of a job that waits in the queue (idle mode)."""
        with _state(self.state):
            start_worker(identifier)

    def wait_for(self, count: int, timeout: float = 20.0) -> list[Job]:
        """Wait until the queue holds ``count`` jobs; return them."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            jobs = self.jobs()
            if len(jobs) >= count:
                return jobs
            time.sleep(0.02)
        raise AssertionError(f"expected {count} jobs, got {len(self.jobs())}")

    def wait_until_ended(
        self, identifiers: list[str] | None = None, timeout: float = 30.0
    ) -> None:
        """Wait until no job (of ``identifiers``, else of all) is queued or
        running."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            jobs = [
                j for j in self.jobs() if identifiers is None or j["id"] in identifiers
            ]
            if all(j["status"] not in ("queued", "running") for j in jobs):
                return
            time.sleep(0.02)
        raise AssertionError("jobs did not end")

    def stop_workers(self) -> None:
        """Stop every worker that still runs."""
        for job in self.jobs():
            pid = job.get("pid")
            if pid and job["status"] == "running":
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(int(pid), signal.SIGKILL)

    def calls(self, name: str | None = None) -> list[list[str]]:
        path = self.state / "calls.jsonl"
        if not path.is_file():
            return []
        calls = [json.loads(line) for line in path.read_text().splitlines()]
        return [c for c in calls if name is None or c[0] == name]


@contextlib.contextmanager
def _state(path: Path) -> Iterator[None]:
    old = os.environ.get(STATE_VARIABLE)
    os.environ[STATE_VARIABLE] = str(path)
    try:
        yield
    finally:
        if old is None:
            del os.environ[STATE_VARIABLE]
        else:
            os.environ[STATE_VARIABLE] = old


def install(directory: Path, module: str, commands: tuple[str, ...]) -> FakeScheduler:
    """Write the fake ``commands`` of ``tests.fakes.<module>`` into
    ``directory/bin``; each runs the function of the same name."""
    bin_dir = directory / "bin"
    state = directory / "state"
    state.mkdir(parents=True, exist_ok=True)
    for command in commands:
        source = (
            "import sys\n"
            f"sys.path.insert(0, {str(ROOT)!r})\n"
            f"from tests.fakes.{module} import {command}\n"
            f"sys.exit({command}(sys.argv[1:]))"
        )
        python_program(bin_dir / command, source)
    return FakeScheduler(bin_dir, state)
