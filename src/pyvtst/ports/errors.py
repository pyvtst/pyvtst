"""Exceptions raised by engines and optimizers."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from pyvtst.core.molecule import Molecule


class EngineError(RuntimeError):
    """A calculation could not produce a trustworthy result (e.g. SCF failed)."""


class ConvergenceError(RuntimeError):
    """An optimizer did not converge.

    Attributes:
        last_molecule: The last geometry evaluated, if any. It can be a
            rejected trial step rather than the best point found, so check it
            before restarting from it.
    """

    def __init__(self, message: str, last_molecule: Molecule | None = None) -> None:
        super().__init__(message)
        self.last_molecule = last_molecule


@dataclass(frozen=True)
class PendingJob:
    """A scheduler job that has not finished.

    Attributes:
        scheduler: The scheduler name, for example ``"htcondor"``.
        identifier: The job identifier that the scheduler gave.
        directory: The job directory.
    """

    scheduler: str
    identifier: str
    directory: Path


class JobsPendingError(RuntimeError):
    """Scheduler jobs that this call needs have not finished.

    A runner that does not wait raises it after it submits a job, or after it
    finds a job in the queue. It is not an :class:`EngineError`: nothing failed.

    Attributes:
        jobs: The pending jobs, as a tuple of :class:`PendingJob`.
    """

    def __init__(self, jobs: Iterable[PendingJob]) -> None:
        unique = tuple(dict.fromkeys(jobs))
        self.jobs = unique
        count = len(unique)
        noun = "job is" if count == 1 else "jobs are"
        super().__init__(
            f"{count} scheduler {noun} not finished; run the same command again "
            "later to continue"
        )
