"""The ``pyvtst`` command: run an input file and write its report."""

from __future__ import annotations

import argparse
import signal
import sys
import threading
from collections.abc import Callable, Sequence
from pathlib import Path

from pyvtst.inputfile.build import RunLog, Terminated, execute
from pyvtst.inputfile.registry import DEFAULT_REGISTRY, Registry
from pyvtst.inputfile.report import write_report
from pyvtst.inputfile.schema import InputError, load
from pyvtst.inputfile.submit import submit
from pyvtst.ports.errors import ConvergenceError, EngineError, JobsPendingError

EXIT_OK = 0
EXIT_CALCULATION = 1
EXIT_INPUT = 2
EXIT_PENDING = 3
EXIT_INTERRUPTED = 130
EXIT_TERMINATED = 143

# Errors a calculation can stop with that are not bugs in pyvtst: the user
# sees their message, not a traceback.
CALCULATION_ERRORS: tuple[type[BaseException], ...] = (
    ImportError,
    ValueError,
    OSError,
    ConvergenceError,
    EngineError,
)


def _jobs(text: str) -> int:
    """The value of ``--jobs``: an integer of at least 1."""
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(
            f"must be an integer of at least 1, got {text!r}"
        )
    return value


def _execute_with_sigterm(call: Callable[[], RunLog]) -> RunLog:
    """Run ``call`` so that SIGTERM stops it as Ctrl-C does.

    ``condor_rm`` sends SIGTERM to a driver job. The handler raises
    ``KeyboardInterrupt``, which cancels the scheduler jobs. A flag marks the
    cause, because a worker thread can raise a new ``KeyboardInterrupt`` that
    replaces the first one. The old handler comes back before this returns.
    Only the main thread can install a handler.
    """
    sigterm = getattr(signal, "SIGTERM", None)
    if sigterm is None or threading.current_thread() is not threading.main_thread():
        return call()
    received: list[bool] = []

    def handler(signum: int, frame: object) -> None:
        received.append(True)
        raise KeyboardInterrupt

    previous = signal.signal(sigterm, handler)
    try:
        log = call()
    finally:
        signal.signal(sigterm, previous)
    if received and isinstance(log.exception, KeyboardInterrupt):
        log.exception = Terminated()
    return log


def _submit_main(argv: Sequence[str], registry: Registry) -> int:
    """Run ``pyvtst submit INPUT [-o OUTPUT] [--jobs N]``."""
    parser = argparse.ArgumentParser(
        prog="pyvtst submit",
        description=(
            "Submit the pyvtst driver of a TOML input file as an HTCondor job "
            "in the local universe, so that no terminal session must stay open."
        ),
    )
    parser.add_argument("input", metavar="INPUT", help="the TOML input file")
    parser.add_argument(
        "-o", "--output", metavar="PATH", help="the report path of the driver job"
    )
    parser.add_argument(
        "--jobs",
        metavar="N",
        type=_jobs,
        help="run at most N engine and optimizer calls at the same time "
        "(replaces the jobs value of the file)",
    )
    args = parser.parse_args(argv)
    return submit(args.input, registry, output=args.output, jobs=args.jobs)


def main(argv: Sequence[str] | None = None, registry: Registry | None = None) -> int:
    """Run ``pyvtst INPUT [-o OUTPUT]`` and return the exit code.

    ``pyvtst submit INPUT`` submits the driver as an HTCondor job instead. An
    input file with the name ``submit`` is run as ``pyvtst ./submit``.

    Exit codes: 0 when every rate job finished, 2 when the input could not be
    loaded (nothing is computed and no report is written), 1 when a
    calculation failed (the report ends with the error), 3 when scheduler
    jobs are pending after ``--no-wait`` (the report lists them), 130 on
    Ctrl-C and 143 on SIGTERM (both after the cancellation of the scheduler
    jobs).
    """
    from pyvtst import __version__  # noqa: PLC0415

    arguments = sys.argv[1:] if argv is None else list(argv)
    if arguments[:1] == ["submit"]:
        return _submit_main(
            arguments[1:], DEFAULT_REGISTRY if registry is None else registry
        )

    parser = argparse.ArgumentParser(
        prog="pyvtst",
        epilog="pyvtst submit INPUT sends the driver to HTCondor. Run an input "
        "file with the name submit as pyvtst ./submit.",
        description=(
            "Compute rate constants from a pyvtst TOML input file and write a "
            "report (by default INPUT with the suffix .out)."
        ),
    )
    parser.add_argument("input", metavar="INPUT", help="the TOML input file")
    parser.add_argument(
        "-o", "--output", metavar="PATH", help="write the report to PATH"
    )
    parser.add_argument(
        "--jobs",
        metavar="N",
        type=_jobs,
        help="run at most N engine and optimizer calls at the same time "
        "(replaces the jobs value of the file)",
    )
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="submit the scheduler jobs that can start and stop without a wait "
        "(exit code 3); run the same command again later to continue",
    )
    parser.add_argument("--version", action="version", version=f"pyvtst {__version__}")
    args = parser.parse_args(arguments)
    reg = DEFAULT_REGISTRY if registry is None else registry

    try:
        spec = load(args.input, reg)
    except InputError as exc:
        for error in exc.errors:
            print(error, file=sys.stderr)
        return EXIT_INPUT

    output = Path(args.output) if args.output else Path(args.input).with_suffix(".out")
    log = _execute_with_sigterm(
        lambda: execute(spec, reg, jobs=args.jobs, wait=not args.no_wait)
    )
    for warning in log.warnings:
        print(f"pyvtst: warning: {warning}", file=sys.stderr)
    write_report(log, output)

    failure = log.exception
    if failure is None:
        print(output)
        return EXIT_OK
    if isinstance(failure, JobsPendingError):
        print(
            f"pyvtst: {len(failure.jobs)} scheduler job(s) not finished; run the "
            f"same command again later. Report: {output}",
            file=sys.stderr,
        )
        return EXIT_PENDING
    if isinstance(failure, Terminated):
        print(
            f"pyvtst: terminated by SIGTERM; partial report in {output}",
            file=sys.stderr,
        )
        return EXIT_TERMINATED
    if isinstance(failure, KeyboardInterrupt):
        print(f"pyvtst: interrupted; partial report in {output}", file=sys.stderr)
        return EXIT_INTERRUPTED
    if isinstance(failure, CALCULATION_ERRORS):
        print(f"pyvtst: error: {failure}", file=sys.stderr)
        print(f"pyvtst: partial report in {output}", file=sys.stderr)
        return EXIT_CALCULATION
    raise failure
