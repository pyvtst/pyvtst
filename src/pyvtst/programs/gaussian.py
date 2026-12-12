"""Gaussian 16: executable lookup, input decks, running jobs and ``.fchk`` files.

Shared by :class:`pyvtst.engines.GaussianEngine` and
:class:`pyvtst.optimizers.GaussianOptimizer`. Gaussian behaviours relied on:

- ``g16 job.gjf`` run in a directory writes ``job.log`` there, and the
  checkpoint named by ``%Chk``.
- A successful run ends its log with ``Normal termination``; a failed one
  prints ``Error termination``.
- ``formchk job.chk job.fchk`` writes the formatted checkpoint, whose layout
  is a header line ``<name, 40 columns> <type> [N=] <value or count>``
  followed, for arrays, by the values in rows (5 reals or 6 integers per row,
  5 strings of 12 characters, 72 logicals).
- ``NoSymm`` keeps the input orientation, so ``.fchk`` arrays are in the
  input's atom order and frame; ``Units=Ang`` reads coordinates in
  angstrom. The ``.fchk`` arrays are always in atomic units.
- ``Opt`` logs ``Step number <n>`` for each geometry and ``Stationary point
  found`` on convergence, and ``Number of steps exceeded`` or ``Optimization
  stopped`` when it gives up.

``subprocess`` only ever runs the user's own Gaussian and formchk, from a list
of arguments and without a shell.
"""

from __future__ import annotations

import math
import os
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from pyvtst.core.elements import element, formula
from pyvtst.core.molecule import Molecule
from pyvtst.ports.engine import Derivatives
from pyvtst.programs import process
from pyvtst.programs.process import find_executable as find_executable
from pyvtst.programs.process import job_name as job_name
from pyvtst.programs.process import label as label
from pyvtst.programs.runners import (
    Command,
    Job,
    JobOutcome,
    LocalRunner,
    Resources,
    Runner,
    note_job,
)

FloatArray = npt.NDArray[np.float64]

REFERENCES = ("auto", "restricted", "unrestricted")

# Job types and keywords the decks set themselves; user keywords may not name
# them, since they would conflict with the deck.
RESERVED_KEYWORDS = (
    "Opt",
    "Freq",
    "Force",
    "SP",
    "IRC",
    "Scan",
    "Geom",
    "Guess",
    "Units",
    "NoSymm",
    "Symmetry",
)

SP_JOB = "SP"
FORCE_JOB = "Force"
FREQ_JOB = "Freq=NoRaman"

# Coordinates in the formatted checkpoint must match the input this closely
# (bohr); anything else means Gaussian moved the molecule.
COORDINATE_TOLERANCE = 1e-6

# Lines of the Gaussian log quoted in error messages.
LOG_TAIL_LINES = 20

# Gaussian's scratch files, removed at the end of a scheduler job.
SCRATCH_PATTERNS = ("Gau-*",)

INPUT_NAME = "job.gjf"
LOG_NAME = "job.log"
CHK_NAME = "job.chk"
FCHK_NAME = "job.fchk"


# --- Executable lookup -------------------------------------------------------


def find_programs(
    executable: str | os.PathLike[str] | None,
    formchk: str | os.PathLike[str] | None,
    *,
    check: bool = True,
) -> tuple[str, str]:
    """Locate Gaussian and formchk; see :func:`find_executable`.

    With ``check=False`` (a scheduler runner) nothing is checked on this
    computer: a given path is used as it is, and without one the job calls
    ``g16`` and ``formchk`` by name.
    """
    return (
        find_executable("g16", "PYVTST_G16", "executable", executable, check=check),
        find_executable("formchk", "PYVTST_FORMCHK", "formchk", formchk, check=check),
    )


_MEMORY = re.compile(r"(\d+(?:\.\d*)?|\.\d+)([KMGT][BW])?", re.IGNORECASE)
_MEMORY_BYTES = {"B": 1, "W": 8}
_MEMORY_PREFIX = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}


def memory_mb(memory: str) -> int:
    """The Gaussian ``%Mem`` size in MB, rounded up to a whole MB.

    Gaussian units are ``KB``, ``MB``, ``GB`` and ``TB`` in bytes, and ``KW``,
    ``MW``, ``GW`` and ``TW`` in 8-byte words, in any case. A plain number is
    a number of words. 1 KB is 1024 bytes, so ``4GB`` is 4096 MB and ``1MW`` is
    8 MB.

    Raises:
        ValueError: ``memory`` has no size that can be converted.
    """
    match = _MEMORY.fullmatch(memory.strip())
    if match is None:
        raise ValueError(f"memory: cannot convert {memory!r} to MB")
    unit = (match.group(2) or "").upper()
    prefix, kind = unit[:1], unit[1:] or "W"
    size = float(match.group(1)) * _MEMORY_PREFIX[prefix] * _MEMORY_BYTES[kind]
    return max(1, math.ceil(size / 1024**2))


def check_memory(runner: Runner | None, memory: str) -> None:
    """Check that a scheduler can get a memory request from ``memory``.

    A runner with its own ``memory_mb`` does not need the conversion.

    Raises:
        ValueError: The runner is a scheduler runner without ``memory_mb`` and
            ``memory`` cannot be converted.
    """
    if runner is None or not runner.needs_workdir:
        return
    if getattr(runner, "memory_mb", None) is not None:
        return
    try:
        memory_mb(memory)
    except ValueError as exc:
        raise ValueError(
            f"{exc}; use a size such as '4GB', or set memory_mb on the runner"
        ) from None


def _program_memory(memory: str) -> int | None:
    """The memory in MB, or ``None`` when it cannot be converted."""
    try:
        return memory_mb(memory)
    except ValueError:
        return None


def check_run_settings(nprocs: object, memory: object, timeout: object) -> None:
    """Validate the run settings shared by the Gaussian engine and optimizer."""
    process.check_run_settings(nprocs, timeout)
    if not isinstance(memory, str) or not memory.strip() or " " in memory.strip():
        raise ValueError(f"memory: expected a size such as '4GB', got {memory!r}")


# --- Route and deck ----------------------------------------------------------


def normalize_keywords(keywords: str) -> str:
    """Fold case and collapse whitespace; reject reserved keywords.

    Gaussian keywords are case-insensitive and whitespace-separated, so
    equivalent spellings normalize to the same string.

    Raises:
        ValueError: ``keywords`` names a job type or a keyword the deck sets
            (:data:`RESERVED_KEYWORDS`), alone, as ``key=value`` or as
            ``key(...)``.
    """
    if not isinstance(keywords, str):
        raise ValueError(f"keywords: expected a string, got {keywords!r}")
    collapsed = " ".join(keywords.split())
    reserved = {k.lower(): k for k in RESERVED_KEYWORDS}
    for token in _route_tokens(collapsed):
        name = re.split(r"[=(]", token, maxsplit=1)[0]
        if name.lower() in reserved:
            raise ValueError(
                f"keywords: {name!r} is set by pyvtst and cannot be given "
                f"(reserved: {', '.join(RESERVED_KEYWORDS)})"
            )
    return collapsed.lower()


def _route_tokens(text: str) -> list[str]:
    """Split a route string into keywords at spaces, commas and slashes that
    are outside parentheses."""
    tokens: list[str] = []
    current: list[str] = []
    depth = 0
    for char in text:
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(depth - 1, 0)
        if depth == 0 and char in " ,/":
            if current:
                tokens.append("".join(current))
            current = []
        else:
            current.append(char)
    if current:
        tokens.append("".join(current))
    return tokens


def reference_prefix(reference: str, mult: int) -> str:
    """The method prefix for ``reference``: ``""``, ``"R"`` or ``"U"``.

    Raises:
        ValueError: ``reference`` is ``"restricted"`` and ``mult`` is above 1.
    """
    if reference == "auto":
        return ""
    if reference == "unrestricted":
        return "U"
    if mult != 1:
        raise ValueError(
            f"reference: a restricted reference needs multiplicity 1, got {mult}"
        )
    return "R"


def opt_job(*, saddle: bool, max_cycles: int, convergence: str) -> str:
    """The ``Opt`` job keyword for a minimum or a saddle point.

    ``convergence`` is ``"default"``, ``"tight"`` or ``"verytight"``.
    """
    options = ["TS", "CalcFC", "NoEigenTest"] if saddle else []
    options.append(f"MaxCycles={max_cycles}")
    if convergence == "tight":
        options.append("Tight")
    elif convergence == "verytight":
        options.append("VeryTight")
    return "Opt=(" + ",".join(options) + ")"


def build_deck(
    mol: Molecule,
    *,
    method: str,
    basis: str,
    reference: str,
    keywords: str,
    job: str,
    title: str,
    nprocs: int,
    memory: str,
) -> str:
    """The Gaussian input for one job on ``mol``, coordinates in angstrom.

    Raises:
        ValueError: see :func:`reference_prefix`.
    """
    prefix = reference_prefix(reference, mol.mult)
    route = " ".join(
        part
        for part in (f"#P {prefix}{method}/{basis}", job, "NoSymm Units=Ang", keywords)
        if part
    )
    atoms = "".join(
        f"{symbol} {x:.12f} {y:.12f} {z:.12f}\n"
        for symbol, (x, y, z) in zip(
            mol.symbols, mol.coords_angstrom.tolist(), strict=True
        )
    )
    return (
        f"%NProcShared={nprocs}\n"
        f"%Mem={memory}\n"
        f"%Chk={CHK_NAME}\n"
        f"{route}\n"
        "\n"
        f"pyvtst {title} {formula(mol.symbols)}\n"
        "\n"
        f"{mol.charge} {mol.mult}\n"
        f"{atoms}"
        "\n"
    )


# --- Formatted checkpoint ----------------------------------------------------

# Values per row of each array type in a formatted checkpoint.
_PER_ROW = {"I": 6, "R": 5, "C": 5, "H": 5, "L": 72}


@dataclass(frozen=True)
class Fchk:
    """The integer and real entries of a formatted checkpoint, by name.

    String and logical entries are skipped.
    """

    scalars: Mapping[str, int | float]
    arrays: Mapping[str, npt.NDArray[np.float64] | npt.NDArray[np.int64]]

    def scalar(self, name: str) -> float:
        if name not in self.scalars:
            raise ValueError(f"no {name!r} entry")
        return float(self.scalars[name])

    def array(self, name: str) -> npt.NDArray[np.float64]:
        if name not in self.arrays:
            raise ValueError(f"no {name!r} entry")
        return np.asarray(self.arrays[name], dtype=np.float64)


def parse_fchk(text: str) -> Fchk:
    """Read a formatted checkpoint.

    Raises:
        ValueError: The text is not in the formatted-checkpoint layout.
    """
    lines = text.splitlines()
    scalars: dict[str, int | float] = {}
    arrays: dict[str, npt.NDArray[np.float64] | npt.NDArray[np.int64]] = {}
    i = 2  # title and job-type lines
    while i < len(lines):
        line = lines[i]
        i += 1
        if not line.strip():
            continue
        name = line[:40].strip()
        fields = line[40:].split()
        if not fields or fields[0] not in _PER_ROW:
            raise ValueError(f"line {i}: not an entry header: {line!r}")
        kind = fields[0]
        if len(fields) >= 3 and fields[1] == "N=":
            count = _int(fields[2], i)
            if kind in "IR":
                values, i = _read_values(lines, i, count, kind, name)
                arrays[name] = values
            else:
                i += math.ceil(count / _PER_ROW[kind])
        elif len(fields) >= 2 and kind == "I":
            scalars[name] = _int(fields[1], i)
        elif len(fields) >= 2 and kind == "R":
            scalars[name] = _float(fields[1], i)
    return Fchk(scalars, arrays)


def _read_values(
    lines: list[str], i: int, count: int, kind: str, name: str
) -> tuple[npt.NDArray[np.float64] | npt.NDArray[np.int64], int]:
    tokens: list[str] = []
    while len(tokens) < count:
        if i >= len(lines):
            raise ValueError(f"{name!r}: expected {count} values, file ends")
        tokens.extend(lines[i].split())
        i += 1
    if len(tokens) != count:
        raise ValueError(f"{name!r}: expected {count} values, got {len(tokens)}")
    if kind == "I":
        return np.array([_int(t, i) for t in tokens], dtype=np.int64), i
    return np.array([_float(t, i) for t in tokens], dtype=np.float64), i


def _int(token: str, line: int) -> int:
    try:
        return int(token)
    except ValueError:
        raise ValueError(f"line {line}: expected an integer, got {token!r}") from None


def _float(token: str, line: int) -> float:
    try:
        return float(token.replace("D", "E"))
    except ValueError:
        raise ValueError(f"line {line}: expected a number, got {token!r}") from None


def fchk_coordinates(fchk: Fchk, mol: Molecule) -> FloatArray:
    """The current geometry (bohr, shape (N, 3)), after checking the atoms.

    Raises:
        ValueError: An entry is missing or the atoms differ from ``mol``'s.
    """
    numbers = fchk.array("Atomic numbers")
    expected = [element(s).atomic_number for s in mol.symbols]
    if numbers.tolist() != expected:
        raise ValueError(
            f"atomic numbers {[int(z) for z in numbers]} differ from the "
            f"input's {expected}"
        )
    return _shaped(fchk.array("Current cartesian coordinates"), (mol.n_atoms, 3))


def fchk_energy(fchk: Fchk, mol: Molecule) -> float:
    """The total energy of a run at ``mol``'s geometry, from any job type.

    ``Total Energy`` is the energy of the highest method of the route, so it is
    also the energy of a single-point job, which writes no gradient. The
    geometry must match ``mol``'s to :data:`COORDINATE_TOLERANCE`.

    Raises:
        ValueError: An entry is missing, or the atoms or the geometry differ
            from ``mol``'s.
    """
    coords = fchk_coordinates(fchk, mol)
    deviation = float(np.max(np.abs(coords - mol.coords)))
    if deviation > COORDINATE_TOLERANCE:
        raise ValueError(
            f"the geometry differs from the input by up to {deviation:.3g} bohr "
            "(was the molecule reoriented?)"
        )
    return fchk.scalar("Total Energy")


def fchk_results(
    fchk: Fchk, mol: Molecule, derivatives: Derivatives
) -> tuple[float, FloatArray | None, FloatArray | None]:
    """Energy, and the gradient and full Cartesian Hessian up to ``derivatives``.

    Parts above ``derivatives`` are ``None``. The geometry must match
    ``mol``'s to :data:`COORDINATE_TOLERANCE`.

    Raises:
        ValueError: An entry is missing or has the wrong size, or the atoms or
            the geometry differ from ``mol``'s.
    """
    energy = fchk_energy(fchk, mol)
    if derivatives == "energy":
        return energy, None, None
    gradient = _shaped(fchk.array("Cartesian Gradient"), (mol.n_atoms, 3))
    if derivatives == "gradient":
        return energy, gradient, None
    n = 3 * mol.n_atoms
    lower = _shaped(fchk.array("Cartesian Force Constants"), (n * (n + 1) // 2,))
    full = np.zeros((n, n))
    rows, cols = np.tril_indices(n)
    full[rows, cols] = lower
    full[cols, rows] = lower
    return energy, gradient, full


def _shaped(values: FloatArray, shape: tuple[int, ...]) -> FloatArray:
    if values.size != math.prod(shape):
        raise ValueError(f"expected {math.prod(shape)} values, got {values.size}")
    return values.reshape(shape)


# --- Running jobs ------------------------------------------------------------


@dataclass(frozen=True)
class RunSettings:
    """How to run Gaussian; none of it changes a result."""

    g16: str
    formchk: str
    nprocs: int = 1
    memory: str = "2GB"
    workdir: str | os.PathLike[str] | None = None
    timeout: float | None = None
    verbose: bool = False
    runner: Runner | None = None


@dataclass(frozen=True)
class JobResult:
    """The outcome of one Gaussian run.

    Attributes:
        log: The Gaussian log, or ``""`` when none was written.
        output: What Gaussian printed to stdout and stderr (not captured when
            verbose).
        failure: Why the run failed, or ``None`` after a normal termination.
        fchk: The formatted checkpoint, when ``formchk`` succeeded.
        fchk_failure: Why there is no ``fchk``, or ``None``.
    """

    log: str
    output: str
    failure: str | None
    fchk: Fchk | None
    fchk_failure: str | None

    def describe(self, reason: str) -> str:
        """``reason`` followed by the end of the Gaussian log (or output)."""
        text = self.log or self.output
        if not text.strip():
            return reason
        tail = "\n".join(text.rstrip().splitlines()[-LOG_TAIL_LINES:])
        return f"{reason}\n--- end of the Gaussian log ---\n{tail}"


def run_job(
    settings: RunSettings,
    deck: str,
    name: str,
    *,
    formchk_on_failure: bool = False,
) -> JobResult:
    """Run Gaussian on ``deck`` in a new job directory, then ``formchk``.

    Without ``settings.workdir`` the directory is temporary and removed
    afterwards; with it, a new subdirectory ``<number>-<name>`` keeps the
    input, the log and the formatted checkpoint (the binary checkpoint is
    removed once converted). Numbers count up from ``0001`` in run order.
    One job holds both programs, so a scheduler job keeps the checkpoint on its
    compute node. ``formchk`` runs when the checkpoint exists. The result uses
    the formatted checkpoint after a normal termination, or after any failure
    but a timeout when ``formchk_on_failure`` is set. A run that takes longer
    than ``settings.timeout`` is stopped and reported as a failure.
    """
    runner = settings.runner or LocalRunner()
    with process.job_directory(
        settings.workdir, name, prefix="pyvtst-gaussian-"
    ) as jobdir:
        (jobdir / INPUT_NAME).write_text(deck, encoding="utf-8")
        if settings.verbose:
            print(f"pyvtst: running Gaussian ({name}) in {jobdir}", file=sys.stderr)
        job = Job(
            jobdir,
            name,
            (
                Command((settings.g16, INPUT_NAME)),
                Command((settings.formchk, CHK_NAME, FCHK_NAME), requires=CHK_NAME),
            ),
            Resources(
                cpus=settings.nprocs,
                memory_mb=_program_memory(settings.memory),
                wall_time=settings.timeout,
                parallel="threads",
            ),
            settings.verbose,
            inputs=(INPUT_NAME,),
            scratch=SCRATCH_PATTERNS,
        )
        outcome = runner.run(job)
        outdir = outcome.directory or jobdir
        note_job(runner, outdir)
        statuses, outputs = outcome.statuses, outcome.outputs
        status = statuses[0] if statuses else None
        output = outputs[0] if outputs else ""
        log_path = outdir / LOG_NAME
        log = (
            log_path.read_text(encoding="utf-8", errors="replace")
            if log_path.is_file()
            else ""
        )
        if outcome.reason is not None:
            failure: str | None = outcome.reason
        elif outcome.timed_out:
            failure = (
                f"Gaussian did not finish within {settings.timeout:g} s and was stopped"
            )
        else:
            failure = _failure(status, log)
        fchk: Fchk | None = None
        fchk_failure: str | None = "Gaussian failed"
        if failure is None or (formchk_on_failure and not outcome.timed_out):
            fchk, fchk_failure = _read_fchk(settings, outdir, outcome)
        return JobResult(log, output, failure, fchk, fchk_failure)


def _failure(status: int | None, log: str) -> str | None:
    if status is None:
        return "Gaussian could not be started"
    if "Error termination" in log:
        return "Gaussian reported an error termination"
    if status != 0:
        return f"Gaussian exited with status {status}"
    if not log:
        return f"Gaussian wrote no {LOG_NAME}"
    if "Normal termination" not in log:
        return "the Gaussian log does not report a normal termination"
    return None


def _read_fchk(
    settings: RunSettings, jobdir: Path, outcome: JobOutcome
) -> tuple[Fchk | None, str | None]:
    chk = jobdir / CHK_NAME
    if len(outcome.statuses) < 2:
        return None, f"Gaussian wrote no {CHK_NAME}"
    status = outcome.statuses[1]
    fchk_path = jobdir / FCHK_NAME
    if status != 0 or not fchk_path.is_file():
        text = outcome.outputs[1].strip()
        detail = text.splitlines()[-1:] if text else []
        return None, "formchk failed" + (f": {detail[0]}" if detail else "")
    if settings.workdir is not None:
        chk.unlink(missing_ok=True)
    try:
        return parse_fchk(fchk_path.read_text(encoding="utf-8", errors="replace")), None
    except ValueError as exc:
        return None, f"cannot read {FCHK_NAME}: {exc}"
