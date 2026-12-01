"""Conversion of a Z-matrix to Cartesian coordinates.

A Z-matrix is a list of rows. Row n places center n with respect to earlier
centers: a distance to center ``a``, an angle with ``a`` as apex and ``b``, and
a dihedral angle about the ``a``-``b`` bond with ``c``. This module holds only
the geometry. The text format is read by :mod:`pyvtst.io.zmatrix`.

The frame is fixed. Center 1 is at the origin, center 2 is on the +z axis and
center 3 is in the xz plane with x >= 0. The dihedral sign is the sign of the
``torsion`` coordinate of :mod:`pyvtst.core.internals`. A center is placed by
the natural extension reference frame method (Parsons et al., J. Comput. Chem.
26, 1063 (2005)).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

# Two references closer than this (bohr) have no direction between them.
MIN_DISTANCE = 1e-6
# Three references with an angle this close (rad) to 0 or pi are collinear.
COLLINEAR_ANGLE = 1e-6


class ZMatrixError(ValueError):
    """A row of a Z-matrix cannot be placed.

    Attributes:
        center: Zero-based index of the center that cannot be placed.
    """

    def __init__(self, center: int, message: str) -> None:
        super().__init__(message)
        self.center = center


@dataclass(frozen=True)
class ZMatrixRow:
    """One center of a Z-matrix.

    Attributes:
        symbol: Element symbol, or ``"X"`` for a dummy atom.
        refs: Zero-based indices ``(a, b, c)`` of earlier centers. It has
            0 entries for center 1, 1 for center 2, 2 for center 3 and 3 for
            the later centers.
        values: Distance in bohr, angle in radians and dihedral angle in
            radians. It has as many entries as ``refs``.
    """

    symbol: str
    refs: tuple[int, ...] = ()
    values: tuple[float, ...] = ()


def zmatrix_coordinates(rows: Sequence[ZMatrixRow]) -> FloatArray:
    """Return the coordinates in bohr of all centers, shape (n, 3).

    Dummy atoms are included. Raises :class:`ZMatrixError` when two references
    are at the same position, or when the references of a dihedral angle are
    collinear and the angle is not 180 degrees.
    """
    x = np.zeros((len(rows), 3))
    for n, row in enumerate(rows):
        _check_row(n, row)
        if n == 0:
            continue
        r = row.values[0]
        a = row.refs[0]
        if n == 1:
            x[n] = x[a] + (0.0, 0.0, r)
            continue
        theta = row.values[1]
        b = row.refs[1]
        u = _unit(x[a] - x[b])
        if u is None:
            raise ZMatrixError(
                n, f"references {a + 1} and {b + 1} are at the same position"
            )
        if n == 2:
            x[n] = x[a] + r * (-math.cos(theta) * u + math.sin(theta) * _E_X)
            continue
        c = row.refs[2]
        phi = row.values[2]
        x[n] = x[a] + r * _direction(n, x, (a, b, c), theta, phi, u)
    return x


_E_X = np.array([1.0, 0.0, 0.0])


def _check_row(n: int, row: ZMatrixRow) -> None:
    size = min(n, 3)
    if len(row.refs) != size or len(row.values) != size:
        raise ZMatrixError(
            n, f"center {n + 1} needs {size} references and {size} values"
        )
    for ref in row.refs:
        if not 0 <= ref < n:
            raise ZMatrixError(n, f"reference {ref + 1} is not an earlier center")


def _direction(
    n: int,
    x: FloatArray,
    refs: tuple[int, int, int],
    theta: float,
    phi: float,
    u: FloatArray,
) -> FloatArray:
    a, b, c = refs
    cross = np.cross(x[b] - x[c], u)
    if np.linalg.norm(x[b] - x[c]) < MIN_DISTANCE:
        raise ZMatrixError(
            n, f"references {b + 1} and {c + 1} are at the same position"
        )
    if np.linalg.norm(cross) < math.sin(COLLINEAR_ANGLE) * np.linalg.norm(x[b] - x[c]):
        if abs(theta - math.pi) <= COLLINEAR_ANGLE:
            return u
        raise ZMatrixError(
            n,
            f"the references {a + 1}, {b + 1} and {c + 1} are collinear, "
            "so the dihedral angle has no plane",
        )
    normal = cross / np.linalg.norm(cross)
    m = np.cross(normal, u)
    return np.asarray(
        -math.cos(theta) * u
        + math.sin(theta) * math.cos(phi) * m
        + math.sin(theta) * math.sin(phi) * normal,
        dtype=np.float64,
    )


def _unit(v: FloatArray) -> FloatArray | None:
    norm = float(np.linalg.norm(v))
    return None if norm < MIN_DISTANCE else v / norm
