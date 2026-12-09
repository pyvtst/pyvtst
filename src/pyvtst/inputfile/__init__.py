"""TOML input files: describe a calculation in a file and run it.

Example::

    from pyvtst import inputfile

    spec = inputfile.load("h3.toml")        # validate only
    results = inputfile.run("h3.toml", output="h3.out")
    print(results[0].table())

The same files run from the shell with ``pyvtst h3.toml``.
"""

from __future__ import annotations

import os
import warnings

from pyvtst.channels import MultiChannelResult
from pyvtst.inputfile.build import execute
from pyvtst.inputfile.registry import (
    DEFAULT_REGISTRY,
    AdapterEntry,
    Field,
    Registry,
)
from pyvtst.inputfile.report import write_report
from pyvtst.inputfile.schema import InputError, InputSpec, load
from pyvtst.reaction import RateResult, check_jobs

__all__ = [
    "DEFAULT_REGISTRY",
    "AdapterEntry",
    "Field",
    "InputError",
    "InputSpec",
    "Registry",
    "load",
    "run",
]


def run(
    path: str | os.PathLike[str],
    output: str | os.PathLike[str] | None = None,
    registry: Registry | None = None,
    *,
    wait: bool = True,
    jobs: int | None = None,
) -> tuple[RateResult | MultiChannelResult, ...]:
    """Load an input file, run every rate job and return the results in order.

    A file with ``[ts]`` gives a ``RateResult`` for each job, and a file with
    ``[channels]`` a ``MultiChannelResult``.

    Args:
        path: The TOML input file.
        output: Where to write the report, or ``None`` for no report. When a
            calculation fails, the report is written before the error is
            raised, with everything that finished.
        registry: The engines and optimizers ``type`` may select. ``None``
            means :data:`DEFAULT_REGISTRY`.
        wait: ``False`` submits the scheduler jobs that can start and stops
            without a wait; a later run with the same file continues. It has no
            effect without ``[scheduler]``.
        jobs: The largest number of engine and optimizer calls in progress at
            one time, at least 1. It replaces the file's ``jobs`` value. ``None``
            keeps the file's value.

    Warnings issued during the run are listed in the report and issued again
    to the caller as :class:`UserWarning`.

    Raises:
        InputError: The file could not be loaded; nothing was computed.
        ValueError: ``jobs`` is not an integer of at least 1.
        JobsPendingError: Scheduler jobs have not finished. The report lists
            them; run again later.
    """
    if not isinstance(wait, bool):
        raise ValueError(f"wait: must be True or False, got {wait!r}")
    if jobs is not None:
        jobs = check_jobs(jobs)
    reg = DEFAULT_REGISTRY if registry is None else registry
    spec = load(path, reg)
    log = execute(spec, reg, jobs=jobs, wait=wait)
    if output is not None:
        write_report(log, output)
    for message in log.warnings:
        warnings.warn(message, UserWarning, stacklevel=2)
    if log.exception is not None:
        raise log.exception
    return tuple(log.results)
