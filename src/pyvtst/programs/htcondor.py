"""Run Gaussian and ORCA jobs on an HTCondor pool.

The runner calls ``condor_submit``, ``condor_q``, ``condor_history`` and
``condor_rm``. It does not use the HTCondor Python bindings.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from pyvtst.ports.errors import EngineError
from pyvtst.programs.runners import Job
from pyvtst.programs.scheduler import (
    SCRIPT_NAME,
    SchedulerRunner,
    State,
    optional_text,
)

SUBMIT_NAME = "job.sub"
LOG_NAME = "condor.log"
OUT_NAME = "condor.out"
ERR_NAME = "condor.err"

# HTCondor JobStatus codes.
_STATES = {
    "1": "queued",
    "2": "running",
    "3": "removed",
    "4": "done",
    "5": "held",
    "6": "running",
    "7": "running",
}


class HTCondorRunner(SchedulerRunner):
    """Submit each job to HTCondor and wait for it.

    Args:
        setup: Shell lines that the job script runs before the programs, for
            example ``"module load gaussian/16"``.
        extra: Lines added to the submit description as they are given, for
            example ``'+ProjectName = "chem"'``.
        memory_mb: The memory request in MB. ``None`` asks for 1.25 times the
            program memory: Gaussian's ``memory``, or ORCA's ``maxcore`` times
            ``nprocs``.
        queue_timeout: Seconds that a job can wait for its start. A job that
            waits longer is removed, and the call raises
            :class:`~pyvtst.ports.EngineError`. ``None`` waits without limit.
        poll_interval: Seconds between two status queries.
        wait: ``False`` submits the job and raises
            :class:`~pyvtst.ports.JobsPendingError` without a wait.
        requirements: An HTCondor ``requirements`` expression, or ``None``.
        transfer_files: ``True`` lets HTCondor copy the job files to the
            execute point and back. ``False`` runs the job in its job
            directory, which must be on a file system that the access point
            and the execute points share.

    The engine's or optimizer's ``timeout`` becomes the time limit of the job,
    in whole minutes. A ``periodic_remove`` expression removes a job that runs
    longer. The engine or optimizer needs ``workdir``.
    """

    name = "htcondor"
    commands = ("condor_submit", "condor_q", "condor_history", "condor_rm")

    def __init__(
        self,
        *,
        setup: Sequence[str] = (),
        extra: Sequence[str] = (),
        memory_mb: int | None = None,
        queue_timeout: float | None = None,
        poll_interval: float = 30.0,
        wait: bool = True,
        requirements: str | None = None,
        transfer_files: bool = True,
    ) -> None:
        self.requirements = optional_text(requirements, "requirements")
        if not isinstance(transfer_files, bool):
            raise ValueError(
                f"transfer_files: must be True or False, got {transfer_files!r}"
            )
        self.transfer_files = transfer_files
        super().__init__(
            setup=setup,
            extra=extra,
            memory_mb=memory_mb,
            queue_timeout=queue_timeout,
            poll_interval=poll_interval,
            wait=wait,
        )

    def _shared_directory(self) -> bool:
        return not self.transfer_files

    def _write_submission(self, job: Job, script: str) -> None:
        path = job.directory / SCRIPT_NAME
        path.write_text(script, encoding="utf-8")
        path.chmod(0o755)
        (job.directory / SUBMIT_NAME).write_text(
            submit_description(self, job), encoding="utf-8"
        )

    def _submit(self, job: Job) -> str:
        result = self._command(["condor_submit", "-terse", SUBMIT_NAME], job.directory)
        identifier = parse_terse(result.stdout)
        if result.returncode != 0 or identifier is None:
            text = (result.stderr or result.stdout).strip()
            raise EngineError(f"condor_submit failed in {job.directory}: {text}")
        return identifier

    def _query(self, identifiers: Sequence[str]) -> dict[str, State]:
        if not identifiers:
            return {}
        queue = self._command(
            ["condor_q", *identifiers, "-af:t", "ClusterId", "JobStatus", "HoldReason"]
        )
        if queue.returncode != 0:
            raise OSError(f"condor_q failed: {queue.stderr.strip()}")
        states = parse_queue(queue.stdout)
        missing = [i for i in identifiers if i not in states]
        if missing:
            history = self._command(
                [
                    "condor_history",
                    *missing,
                    "-af:t",
                    "ClusterId",
                    "JobStatus",
                    "ExitCode",
                    "RemoveReason",
                ]
            )
            if history.returncode == 0:
                states.update(parse_history(history.stdout))
        return states

    def _remove(self, identifiers: Sequence[str]) -> None:
        if identifiers:
            self._command(["condor_rm", *identifiers])


def submit_description(runner: HTCondorRunner, job: Job) -> str:
    """The HTCondor submit description of ``job``."""
    lines = [
        "universe = vanilla",
        f"executable = {SCRIPT_NAME}",
        f"initialdir = {job.directory}",
        f"log = {LOG_NAME}",
        f"output = {OUT_NAME}",
        f"error = {ERR_NAME}",
        f"request_cpus = {job.resources.cpus}",
    ]
    memory = runner._request_mb(job)
    if memory is not None:
        lines.append(f"request_memory = {memory}")
    if runner.transfer_files:
        lines.append("should_transfer_files = YES")
        lines.append("when_to_transfer_output = ON_EXIT")
        if job.inputs:
            lines.append("transfer_input_files = " + ", ".join(job.inputs))
    else:
        lines.append("should_transfer_files = NO")
    minutes = runner._minutes(job)
    if minutes is not None:
        lines.append(
            "periodic_remove = (JobStatus == 2) && "
            f"(time() - JobCurrentStartDate > {60 * minutes})"
        )
    if runner.requirements is not None:
        lines.append(f"requirements = {runner.requirements}")
    lines.extend(runner.extra)
    lines.append("queue")
    return "\n".join(lines) + "\n"


def condor_arguments(args: Sequence[str]) -> str:
    """The value of a submit ``arguments`` line, in the HTCondor syntax.

    The value is in double quotes, each argument is in single quotes, and a
    quote inside an argument is written two times.
    """
    quoted = ("'" + a.replace("'", "''").replace('"', '""') + "'" for a in args)
    return '"' + " ".join(quoted) + '"'


def driver_description(
    executable: Path, arguments: Sequence[str], directory: Path, stem: str
) -> str:
    """The submit description of a pyvtst driver job.

    The job uses the local universe, so it runs on the access point and calls
    the HTCondor commands there. ``getenv`` gives it the environment of the
    user. The output files are ``<stem>-driver.stdout``, ``.stderr`` and
    ``.log`` in ``directory``.
    """
    lines = [
        "universe = local",
        f"executable = {executable}",
        f"arguments = {condor_arguments(arguments)}",
        f"initialdir = {directory}",
        "getenv = true",
        f"output = {stem}-driver.stdout",
        f"error = {stem}-driver.stderr",
        f"log = {stem}-driver.log",
        "queue",
    ]
    return "\n".join(lines) + "\n"


def parse_terse(text: str) -> str | None:
    """The cluster identifier from ``condor_submit -terse`` (``"12.0 - 12.0"``)."""
    for token in text.split():
        head = token.split(".")[0]
        if head.isdigit():
            return head
    return None


def _value(text: str) -> str | None:
    text = text.strip()
    return None if not text or text == "undefined" else text


def parse_queue(text: str) -> dict[str, State]:
    """States from ``condor_q -af:t ClusterId JobStatus HoldReason``.

    A removed job (status 3) is left out, so that the caller reads its reason
    from ``condor_history``.
    """
    states: dict[str, State] = {}
    for line in text.splitlines():
        fields = line.split("\t")
        if len(fields) < 2 or not fields[0].strip().isdigit():
            continue
        identifier, code = fields[0].strip(), fields[1].strip()
        reason = _value(fields[2]) if len(fields) > 2 else None
        kind = _STATES.get(code, "running")
        if kind == "held":
            states[identifier] = State("held", reason)
        elif kind == "removed":
            # The job leaves the queue soon; condor_history then gives the
            # remove reason.
            continue
        elif kind == "done":
            states[identifier] = State("done")
        else:
            states[identifier] = State(kind)  # type: ignore[arg-type]
    return states


def parse_history(text: str) -> dict[str, State]:
    """States from ``condor_history -af:t ClusterId JobStatus ExitCode
    RemoveReason``."""
    states: dict[str, State] = {}
    for line in text.splitlines():
        fields = line.split("\t")
        if len(fields) < 2 or not fields[0].strip().isdigit():
            continue
        identifier, code = fields[0].strip(), fields[1].strip()
        reason = _value(fields[3]) if len(fields) > 3 else None
        if code == "3":
            timed_out = reason is not None and "periodic" in reason.lower()
            states[identifier] = State(
                "failed", f"removed ({reason or 'no reason given'})", timed_out
            )
        else:
            states[identifier] = State("done")
    return states


__all__ = ["HTCondorRunner"]
