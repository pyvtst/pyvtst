"""``pyvtst submit``: send the driver of an input file to HTCondor.

The driver job runs ``python -m pyvtst INPUT`` in the HTCondor local universe,
on the access point. Thus no terminal session must stay open. A driver record
next to the input file stops a second driver while the first one is in the
queue.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from pyvtst.inputfile.registry import Registry
from pyvtst.inputfile.schema import InputError, InputSpec, load
from pyvtst.programs.htcondor import driver_description, parse_queue, parse_terse
from pyvtst.programs.scheduler import locate

EXIT_OK = 0
EXIT_HTCONDOR = 1
EXIT_INPUT = 2

SCHEDULER = "htcondor"


def check_input(spec: InputSpec, registry: Registry) -> list[str]:
    """The reasons why a driver job cannot run ``spec``; empty when it can.

    The heavy work must go to HTCondor jobs. A table that runs in the driver
    process (for example PySCF) would run on the access point.
    """
    if spec.scheduler is None:
        return [
            'a driver job needs [scheduler] with type = "htcondor": without it '
            "every calculation runs in the driver on the access point"
        ]
    if spec.scheduler.type != SCHEDULER:
        return [
            f'scheduler.type: a driver job needs "htcondor", got '
            f'"{spec.scheduler.type}"'
        ]
    errors = []
    tables = [("engine", spec.engine)]
    if spec.high_level is not None:
        tables.append(("high_level", spec.high_level))
    for name, adapter in tables:
        if not registry.engines[adapter.type].accepts_runner:
            errors.append(
                f'{name}.type: "{adapter.type}" would run on the access point '
                "in the driver job; use Gaussian or ORCA"
            )
    return errors


def _query(identifier: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # nosec B603
        [
            locate("condor_q"),
            identifier,
            "-af:t",
            "ClusterId",
            "JobStatus",
            "HoldReason",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )


def _active_driver(record: Path) -> str | None:
    """The cluster identifier of the driver in ``record`` when its job is still
    in the queue, else ``None``.

    Raises:
        OSError: The record cannot be read, or ``condor_q`` fails.
    """
    if not record.exists():
        return None
    try:
        identifier = str(json.loads(record.read_text(encoding="utf-8"))["cluster"])
    except (ValueError, KeyError, TypeError) as exc:
        raise OSError(f"cannot read the driver record {record}: {exc}") from exc
    result = _query(identifier)
    if result.returncode != 0:
        raise OSError(f"condor_q failed: {result.stderr.strip()}")
    return identifier if identifier in parse_queue(result.stdout) else None


def submit(
    input_path: str | Path,
    registry: Registry,
    *,
    output: str | None = None,
    jobs: int | None = None,
) -> int:
    """Submit the driver of ``input_path`` and return the exit code.

    Exit codes: 0 after a submission, 2 when the input cannot be loaded or a
    driver job cannot run it, 1 when HTCondor fails or a driver is in the
    queue.
    """
    try:
        spec = load(input_path, registry)
    except InputError as exc:
        for error in exc.errors:
            print(error, file=sys.stderr)
        return EXIT_INPUT
    problems = check_input(spec, registry)
    if problems:
        for problem in problems:
            print(f"pyvtst: error: {problem}", file=sys.stderr)
        return EXIT_INPUT

    path = Path(input_path).absolute()
    directory, stem = path.parent, path.stem
    report = Path(output).absolute() if output else path.with_suffix(".out")
    arguments = ["-m", "pyvtst", str(path)]
    if output:
        arguments += ["-o", str(report)]
    if jobs is not None:
        arguments += ["--jobs", str(jobs)]

    record = directory / f"{stem}-driver.json"
    description = directory / f"{stem}-driver.sub"
    try:
        submit_command = locate("condor_submit")
        active = _active_driver(record)
        if active is not None:
            print(
                f"pyvtst: error: the driver of {path.name} is still in the queue "
                f"as cluster {active}; remove it with condor_rm {active} first",
                file=sys.stderr,
            )
            return EXIT_HTCONDOR
        description.write_text(
            driver_description(
                Path(sys.executable).absolute(), arguments, directory, stem
            ),
            encoding="utf-8",
        )
        result = subprocess.run(  # nosec B603
            [submit_command, "-terse", description.name],
            cwd=directory,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        print(f"pyvtst: error: {exc}", file=sys.stderr)
        return EXIT_HTCONDOR
    identifier = parse_terse(result.stdout)
    if result.returncode != 0 or identifier is None:
        text = (result.stderr or result.stdout).strip()
        print(f"pyvtst: error: condor_submit failed: {text}", file=sys.stderr)
        return EXIT_HTCONDOR
    record.write_text(
        json.dumps(
            {
                "scheduler": SCHEDULER,
                "cluster": identifier,
                "input": str(path),
                "submitted": datetime.now().astimezone().isoformat(),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"driver submitted as cluster {identifier}; report: {report}")
    return EXIT_OK


__all__: Sequence[str] = ["check_input", "submit"]
