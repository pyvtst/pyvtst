"""Run Gaussian and ORCA jobs on a Slurm cluster.

The runner calls ``sbatch``, ``squeue``, ``sacct`` and ``scancel``. It follows
the Slurm documentation of these commands; it is not yet checked on a real
cluster.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from pyvtst.ports.errors import EngineError
from pyvtst.programs.runners import Job
from pyvtst.programs.scheduler import (
    SCRIPT_NAME,
    SchedulerRunner,
    State,
    optional_text,
)

OUT_NAME = "slurm.out"
ERR_NAME = "slurm.err"

_QUEUED = {"PENDING", "REQUEUED", "REQUEUE_FED", "REQUEUE_HOLD", "RESV_DEL_HOLD"}
_RUNNING = {
    "RUNNING",
    "CONFIGURING",
    "COMPLETING",
    "SUSPENDED",
    "RESIZING",
    "SIGNALING",
    "STAGE_OUT",
    "STOPPED",
}
_STOPPED = {"OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE"}


class SlurmRunner(SchedulerRunner):
    """Submit each job to Slurm and wait for it.

    Args:
        setup: Shell lines that the job script runs before the programs, for
            example ``"module load orca/6.0.1"``.
        extra: Lines added to the batch script after the ``#SBATCH`` lines
            of pyvtst, as they are given, for example
            ``"#SBATCH --constraint=avx2"``.
        memory_mb: The memory request in MB. ``None`` asks for 1.25 times the
            program memory: Gaussian's ``memory``, or ORCA's ``maxcore`` times
            ``nprocs``.
        queue_timeout: Seconds that a job can wait for its start. A job that
            waits longer is cancelled, and the call raises
            :class:`~pyvtst.ports.EngineError`. ``None`` waits without limit.
        poll_interval: Seconds between two status queries.
        wait: ``False`` submits the job and raises
            :class:`~pyvtst.ports.JobsPendingError` without a wait.
        partition: The partition (``--partition``), or ``None``.
        account: The account (``--account``), or ``None``.
        qos: The quality of service (``--qos``), or ``None``.

    A Gaussian job asks for one task with ``nprocs`` CPUs. An ORCA job asks
    for ``nprocs`` tasks with one CPU each, so that the ``mpirun`` of ORCA gets
    ``nprocs`` slots. The engine's or optimizer's ``timeout`` becomes
    ``--time`` in whole minutes. The job runs in its job directory, which must
    be on a file system that the login node and the compute nodes share. The
    engine or optimizer needs ``workdir``.
    """

    name = "slurm"
    commands = ("sbatch", "squeue", "sacct", "scancel")

    def __init__(
        self,
        *,
        setup: Sequence[str] = (),
        extra: Sequence[str] = (),
        memory_mb: int | None = None,
        queue_timeout: float | None = None,
        poll_interval: float = 30.0,
        wait: bool = True,
        partition: str | None = None,
        account: str | None = None,
        qos: str | None = None,
    ) -> None:
        self.partition = optional_text(partition, "partition")
        self.account = optional_text(account, "account")
        self.qos = optional_text(qos, "qos")
        super().__init__(
            setup=setup,
            extra=extra,
            memory_mb=memory_mb,
            queue_timeout=queue_timeout,
            poll_interval=poll_interval,
            wait=wait,
        )

    def _prologue(self, job: Job) -> list[str]:
        name = re.sub(r"[^A-Za-z0-9._+-]", "_", job.name)
        cpus = job.resources.cpus
        if job.resources.parallel == "mpi":
            tasks, per_task = cpus, 1
        else:
            tasks, per_task = 1, cpus
        lines = [
            f"#SBATCH --job-name=pyvtst-{name}",
            f"#SBATCH --chdir={job.directory}",
            f"#SBATCH --output={OUT_NAME}",
            f"#SBATCH --error={ERR_NAME}",
            f"#SBATCH --ntasks={tasks}",
            f"#SBATCH --cpus-per-task={per_task}",
        ]
        memory = self._request_mb(job)
        if memory is not None:
            lines.append(f"#SBATCH --mem={memory}M")
        minutes = self._minutes(job)
        if minutes is not None:
            lines.append(f"#SBATCH --time={minutes}")
        for option, value in (
            ("partition", self.partition),
            ("account", self.account),
            ("qos", self.qos),
        ):
            if value is not None:
                lines.append(f"#SBATCH --{option}={value}")
        lines.extend(self.extra)
        return lines

    def _write_submission(self, job: Job, script: str) -> None:
        path = job.directory / SCRIPT_NAME
        path.write_text(script, encoding="utf-8")
        path.chmod(0o755)

    def _submit(self, job: Job) -> str:
        result = self._command(["sbatch", "--parsable", SCRIPT_NAME], job.directory)
        identifier = parse_parsable(result.stdout)
        if result.returncode != 0 or identifier is None:
            text = (result.stderr or result.stdout).strip()
            raise EngineError(f"sbatch failed in {job.directory}: {text}")
        return identifier

    def _query(self, identifiers: Sequence[str]) -> dict[str, State]:
        if not identifiers:
            return {}
        joined = ",".join(identifiers)
        queue = self._command(["squeue", "-h", "-o", "%i|%T|%r", "-j", joined])
        # squeue exits with status 1 when no job is in the queue any more.
        states = parse_squeue(queue.stdout)
        missing = [i for i in identifiers if i not in states]
        if missing:
            accounting = self._command(
                [
                    "sacct",
                    "-n",
                    "-P",
                    "-X",
                    "-j",
                    ",".join(missing),
                    "-o",
                    "JobID,State,ExitCode",
                ]
            )
            if accounting.returncode == 0:
                states.update(parse_sacct(accounting.stdout))
        return states

    def _remove(self, identifiers: Sequence[str]) -> None:
        if identifiers:
            self._command(["scancel", *identifiers])


def parse_parsable(text: str) -> str | None:
    """The job identifier from ``sbatch --parsable`` (``"123"`` or
    ``"123;cluster"``)."""
    for line in text.splitlines():
        head = line.strip().split(";")[0]
        if head.isdigit():
            return head
    return None


def slurm_state(state: str) -> State:
    """The :class:`State` of a Slurm job state such as ``"CANCELLED by 12"``."""
    words = state.split()
    name = words[0].rstrip("+") if words else ""
    if name in _QUEUED:
        return State("queued", name)
    if name in _RUNNING:
        return State("running", name)
    if name == "COMPLETED" or name == "FAILED":
        return State("done", name)
    if name == "TIMEOUT":
        return State("failed", name, timed_out=True)
    if name == "CANCELLED":
        return State("failed", state.strip())
    if name in _STOPPED:
        return State("failed", name)
    return State("running", name)


def parse_squeue(text: str) -> dict[str, State]:
    """States from ``squeue -h -o "%i|%T|%r"``."""
    states = {}
    for line in text.splitlines():
        fields = line.strip().split("|")
        if len(fields) >= 2 and fields[0].isdigit():
            states[fields[0]] = slurm_state(fields[1])
    return states


def parse_sacct(text: str) -> dict[str, State]:
    """States from ``sacct -n -P -X -o JobID,State,ExitCode``."""
    states = {}
    for line in text.splitlines():
        fields = line.strip().split("|")
        if len(fields) >= 2 and fields[0].isdigit():
            states[fields[0]] = slurm_state(fields[1])
    return states


__all__ = ["SlurmRunner"]
