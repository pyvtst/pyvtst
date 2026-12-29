"""Z-matrix text reader.

A Z-matrix is a list of center lines, and then an optional variable block
after a blank line::

    O
    H 1 roh
    H 1 roh 2 ahoh

    roh = 0.96
    ahoh = 104.5

Center n has the fields ``symbol a r b theta c phi``. Here ``a``, ``b`` and
``c`` are one-based numbers of earlier centers. ``r`` is a distance, in the unit
that the caller gives. ``theta`` and ``phi`` are angles in degrees. The symbol
``X`` is a dummy atom: it helps to place other centers, and the molecule does
not keep it. The geometry math is in :mod:`pyvtst.core.zmatrix`.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from typing import Any

import numpy.typing as npt

from pyvtst.core.elements import canonical_symbol, element
from pyvtst.core.molecule import LengthUnit, Molecule
from pyvtst.core.units import ANGSTROM_TO_BOHR
from pyvtst.core.zmatrix import ZMatrixError, ZMatrixRow, zmatrix_coordinates

_NAME = r"[A-Za-z][A-Za-z0-9_]*"
_VALUE = re.compile(rf"-?{_NAME}")
_VARIABLE_LINE = re.compile(rf"({_NAME})\s*(?:=\s*|\s+)(\S+)")
_LABEL = re.compile(r"[A-Za-z]+[0-9]+")
_HEADERS = ("variables:", "constants:")
_FORMS = {
    1: "symbol",
    2: "symbol a r",
    3: "symbol a r b theta",
    4: "symbol a r b theta c phi",
}
_DUMMY = "X"

LineInfo = tuple[int, str]


def parse_zmatrix(
    text: str, units: LengthUnit = "angstrom"
) -> tuple[list[ZMatrixRow], list[LineInfo]]:
    """Read a Z-matrix text.

    Returns the rows, with distances in bohr and angles in radians, and for each
    row the line number (from 1) and the stripped text of its line. Raises
    ``ValueError`` for a bad Z-matrix. A message about one line starts with
    ``line N:`` and gives the text of the line.
    """
    if units not in ("angstrom", "bohr"):
        raise ValueError(f"units: expected 'angstrom' or 'bohr', got {units!r}")
    center_lines, variable_lines = _split(text)
    centers = [
        _read_center(n, no, line) for n, (no, line) in enumerate(center_lines, 1)
    ]
    variables = _read_variables(variable_lines)
    scale = ANGSTROM_TO_BOHR if units == "angstrom" else 1.0

    used: set[str] = set()
    rows = []
    for (symbol, refs, tokens), (no, line) in zip(centers, center_lines, strict=True):
        values = []
        for k, token in enumerate(tokens):
            value = _resolve(token, variables, used, no, line)
            if k == 0:
                _check(value > 0, "the distance must be greater than 0", no, line)
                value *= scale
            elif k == 1:
                _check(
                    0 < value <= 180, "the angle must be in (0, 180] degrees", no, line
                )
                value = math.radians(value)
            else:
                value = math.radians(value)
            values.append(value)
        rows.append(ZMatrixRow(symbol, refs, tuple(values)))

    for name, (no, line, _) in variables.items():
        _check(name in used, f"variable {name!r} is not used", no, line)
    if all(row.symbol == _DUMMY for row in rows):
        raise ValueError("the Z-matrix has no real atoms")
    return rows, [(no, line.strip()) for no, line in center_lines]


def from_zmatrix(
    text: str,
    charge: int = 0,
    mult: int = 1,
    masses: npt.ArrayLike | None = None,
    symmetry_number: int = 1,
    optical_isomers: int = 1,
    name: str = "",
    units: LengthUnit = "angstrom",
    electronic_levels: Iterable[Sequence[Any]] | None = None,
) -> Molecule:
    """Build a molecule from a Z-matrix text.

    ``units`` is the unit of the distances, ``"angstrom"`` or ``"bohr"``. The
    angles are in degrees. The dummy atoms are removed, so ``masses`` has one
    value for each real atom. Raises ``ValueError`` for a bad Z-matrix.
    """
    rows, lines = parse_zmatrix(text, units)
    try:
        coords = zmatrix_coordinates(rows)
    except ZMatrixError as exc:
        no, line = lines[exc.center]
        raise ValueError(f"line {no}: {exc} (got {line!r})") from None
    real = [i for i, row in enumerate(rows) if row.symbol != _DUMMY]
    return Molecule(
        [rows[i].symbol for i in real],
        coords[real],
        charge=charge,
        mult=mult,
        masses=masses,
        symmetry_number=symmetry_number,
        optical_isomers=optical_isomers,
        name=name,
        units="bohr",
        electronic_levels=electronic_levels,
    )


def _split(text: str) -> tuple[list[LineInfo], list[LineInfo]]:
    """Split the lines into center lines and variable lines."""
    center: list[LineInfo] = []
    variable: list[LineInfo] = []
    for no, line in enumerate(text.splitlines(), 1):
        if variable or (center and not line.strip()):
            variable.append((no, line))
        elif line.strip():
            center.append((no, line))
    if not center:
        raise ValueError("the Z-matrix has no center lines")
    return center, variable


def _read_center(n: int, no: int, line: str) -> tuple[str, tuple[int, ...], list[str]]:
    fields = line.split()
    size = min(n, 4)
    if len(fields) != 2 * size - 1:
        raise _error(no, line, f"center {n} needs {_FORMS[size]!r}")
    symbol = _symbol(fields[0], no, line)
    refs = tuple(_reference(f, n, no, line) for f in fields[1::2][: size - 1])
    if len(set(refs)) != len(refs):
        raise _error(no, line, "a center is used twice as a reference")
    return symbol, refs, fields[2::2]


def _symbol(field: str, no: int, line: str) -> str:
    if field.upper() == _DUMMY:
        return _DUMMY
    try:
        symbol = canonical_symbol(field)
        element(symbol)
    except ValueError as exc:
        hint = " (atom labels are not supported)" if _LABEL.fullmatch(field) else ""
        raise _error(no, line, f"{exc}{hint}") from None
    return symbol


def _reference(field: str, n: int, no: int, line: str) -> int:
    if not re.fullmatch(r"[0-9]+", field):
        raise _error(no, line, f"reference {field!r} is not a center number")
    ref = int(field)
    if not 1 <= ref < n:
        raise _error(no, line, f"reference {ref} is not an earlier center")
    return ref - 1


def _read_variables(
    lines: Iterable[LineInfo],
) -> dict[str, tuple[int, str, float]]:
    variables: dict[str, tuple[int, str, float]] = {}
    for no, line in lines:
        stripped = line.strip()
        if not stripped or stripped.lower() in _HEADERS:
            continue
        match = _VARIABLE_LINE.fullmatch(stripped)
        if match is None:
            raise _error(no, line, "expected 'name = value' or 'name value'")
        name, token = match.groups()
        if name in variables:
            raise _error(no, line, f"variable {name!r} has two values")
        variables[name] = (no, line, _number(token, no, line))
    return variables


def _number(token: str, no: int, line: str) -> float:
    try:
        value = float(token)
    except ValueError:
        raise _error(no, line, f"{token!r} is not a number") from None
    if not math.isfinite(value):
        raise _error(no, line, f"{token!r} is not a finite number")
    return value


def _resolve(
    token: str,
    variables: dict[str, tuple[int, str, float]],
    used: set[str],
    no: int,
    line: str,
) -> float:
    try:
        float(token)
    except ValueError:
        if _VALUE.fullmatch(token) is None:
            raise _error(no, line, f"{token!r} is not a number or variable") from None
        name = token.removeprefix("-")
        if name not in variables:
            raise _error(no, line, f"variable {name!r} has no value") from None
        used.add(name)
        value = variables[name][2]
        return -value if token.startswith("-") else value
    return _number(token, no, line)


def _check(ok: bool, message: str, no: int, line: str) -> None:
    if not ok:
        raise _error(no, line, message)


def _error(no: int, line: str, message: str) -> ValueError:
    return ValueError(f"line {no}: {message} (got {line.strip()!r})")
