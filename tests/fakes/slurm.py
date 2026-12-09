"""Fake ``sbatch``, ``squeue``, ``sacct`` and ``scancel``.

The output follows the Slurm documentation: ``sbatch --parsable`` prints
``<id>`` (or ``<id>;<cluster>``), ``squeue -h -o "%i|%T|%r"`` prints one line
for each job in the queue, and ``sacct -n -P -X -o JobID,State,ExitCode``
prints ``|``-separated values. ``squeue -j`` with only unknown jobs prints an
error and exits with status 1, as Slurm does. A test sets ``slurm_state`` on a
job to report a final state such as ``TIMEOUT``.
"""

from __future__ import annotations

import sys
from pathlib import Path

from tests.fakes import scheduler
from tests.fakes.scheduler import FakeScheduler, Job, ids_from

COMMANDS = ("sbatch", "squeue", "sacct", "scancel")


def install(directory: Path) -> FakeScheduler:
    return scheduler.install(directory, "slurm", COMMANDS)


def directives(text: str) -> dict[str, str]:
    """The ``#SBATCH --key=value`` lines of a batch script."""
    values = {}
    for line in text.splitlines():
        if line.startswith("#SBATCH "):
            option = line.split(None, 1)[1].strip()
            key, _, value = option.partition("=")
            values[key.lstrip("-")] = value
    return values


def sbatch(args: list[str]) -> int:
    scheduler.record_call("sbatch", args)
    if scheduler.rejected():
        return 1
    script = Path(args[-1])
    options = directives(script.read_text(encoding="utf-8"))
    directory = Path(options.get("chdir", str(script.parent.absolute())))
    job = scheduler.new_job(
        {
            "dir": str(directory),
            "transfer": False,
            "stdout": options.get("output", "slurm.out"),
            "description": options,
        }
    )
    print(job["id"] if "--parsable" in args else f"Submitted batch job {job['id']}")
    return 0


def _state(job: Job) -> str:
    if job.get("slurm_state"):
        return str(job["slurm_state"])
    status = job["status"]
    if status == "queued":
        return "PENDING"
    if status == "running":
        return "RUNNING"
    if status == "removed":
        return "CANCELLED by 1000"
    return "COMPLETED" if job.get("exit_code", 0) == 0 else "FAILED"


def _selected(args: list[str]) -> set[str]:
    if "-j" not in args:
        return set()
    return set(ids_from([args[args.index("-j") + 1]]))


def squeue(args: list[str]) -> int:
    scheduler.record_call("squeue", args)
    ids = _selected(args)
    shown = [
        job
        for job in scheduler.all_jobs()
        if (not ids or job["id"] in ids) and _state(job) in ("PENDING", "RUNNING")
    ]
    if ids and not shown:
        print("slurm_load_jobs error: Invalid job id specified", file=sys.stderr)
        return 1
    for job in shown:
        print(f"{job['id']}|{_state(job)}|None")
    return 0


def sacct(args: list[str]) -> int:
    scheduler.record_call("sacct", args)
    ids = _selected(args)
    for job in scheduler.all_jobs():
        if (not ids or job["id"] in ids) and _state(job) not in ("PENDING", "RUNNING"):
            print(f"{job['id']}|{_state(job)}|{job.get('exit_code', 0)}:0")
    return 0


def scancel(args: list[str]) -> int:
    scheduler.record_call("scancel", args)
    for identifier in ids_from(args):
        scheduler.stop(identifier, "scancel")
    return 0
