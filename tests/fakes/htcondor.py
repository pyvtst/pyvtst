"""Fake ``condor_submit``, ``condor_q``, ``condor_history`` and ``condor_rm``.

The output follows what a real HTCondor pool printed: ``-terse``
prints ``<cluster>.0 - <cluster>.0``, ``-af:t`` prints tab-separated values, and
a missing attribute prints ``undefined``. JobStatus is 1 (idle), 2 (running),
3 (removed), 4 (completed) or 5 (held). A removed job loses its HoldReason.
"""

from __future__ import annotations

from pathlib import Path

from tests.fakes import scheduler
from tests.fakes.scheduler import FakeScheduler, Job, ids_from

COMMANDS = ("condor_submit", "condor_q", "condor_history", "condor_rm")
CODES = {"queued": "1", "running": "2", "removed": "3", "completed": "4", "held": "5"}


def install(directory: Path) -> FakeScheduler:
    return scheduler.install(directory, "htcondor", COMMANDS)


def parse_submit(text: str) -> dict[str, str]:
    """The ``key = value`` lines of a submit description."""
    values = {}
    for line in text.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key.strip().lower()] = value.strip()
    return values


def condor_submit(args: list[str]) -> int:
    scheduler.record_call("condor_submit", args)
    if scheduler.rejected():
        return 1
    path = Path(args[-1])
    description = parse_submit(path.read_text(encoding="utf-8"))
    directory = Path(description.get("initialdir", str(path.parent.absolute())))
    transfer = description.get("should_transfer_files", "NO").upper() == "YES"
    inputs = [
        name.strip()
        for name in description.get("transfer_input_files", "").split(",")
        if name.strip()
    ]
    job = scheduler.new_job(
        {
            "dir": str(directory),
            "transfer": transfer,
            "inputs": inputs,
            "stdout": description.get("output", "condor.out"),
            "description": description,
        }
    )
    print(f"{job['id']}.0 - {job['id']}.0")
    return 0


def _attribute(job: Job, name: str) -> str:
    value = {
        "ClusterId": job["id"],
        "JobStatus": CODES.get(job["status"], "2"),
        "HoldReason": job.get("hold_reason"),
        "ExitCode": job.get("exit_code"),
        "RemoveReason": job.get("remove_reason"),
    }.get(name)
    return "undefined" if value is None else str(value)


def _print(args: list[str], statuses: set[str]) -> None:
    ids = set(ids_from([a for a in args if not a.startswith("-")]))
    names = args[args.index("-af:t") + 1 :] if "-af:t" in args else []
    for job in scheduler.all_jobs():
        if job["status"] in statuses and (not ids or job["id"] in ids):
            print("\t".join(_attribute(job, name) for name in names))


def condor_q(args: list[str]) -> int:
    scheduler.record_call("condor_q", args)
    _print(args, {"queued", "running", "held"})
    return 0


def condor_history(args: list[str]) -> int:
    scheduler.record_call("condor_history", args)
    _print(args, {"removed", "completed"})
    return 0


def condor_rm(args: list[str]) -> int:
    scheduler.record_call("condor_rm", args)
    for identifier in ids_from(args):
        scheduler.stop(identifier, "via condor_rm (by user test)")
        print(f"Job {identifier}.0 marked for removal")
    return 0
