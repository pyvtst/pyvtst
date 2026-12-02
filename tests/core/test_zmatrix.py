import math

import numpy as np
import pytest

from pyvtst.core.internals import Internal, values
from pyvtst.core.molecule import Molecule
from pyvtst.core.zmatrix import ZMatrixError, ZMatrixRow, zmatrix_coordinates

R90 = math.pi / 2
R180 = math.pi


def row(symbol, *pairs):
    refs = tuple(p[0] for p in pairs)
    vals = tuple(p[1] for p in pairs)
    return ZMatrixRow(symbol, refs, vals)


def test_orientation_and_dihedral_sign():
    rows = [
        row("C"),
        row("C", (0, 1.0)),
        row("H", (1, 1.0), (0, R90)),
        row("H", (0, 1.0), (1, R90), (2, R90)),
    ]
    expected = [[0, 0, 0], [0, 0, 1], [1, 0, 1], [0, -1, 0]]
    np.testing.assert_allclose(zmatrix_coordinates(rows), expected, atol=1e-12)


def test_dihedral_outside_the_range():
    def build(phi):
        return zmatrix_coordinates(
            [
                row("C"),
                row("C", (0, 1.0)),
                row("H", (1, 1.0), (0, R90)),
                row("H", (0, 1.0), (1, R90), (2, phi)),
            ]
        )

    np.testing.assert_allclose(
        build(math.radians(270)), build(math.radians(-90)), atol=1e-12
    )


def test_angle_of_180_with_collinear_references():
    rows = [
        row("H"),
        row("H", (0, 0.9)),
        row("H", (1, 0.9), (0, R180)),
        row("H", (2, 0.9), (1, R180), (0, 0.0)),
    ]
    x = zmatrix_coordinates(rows)
    np.testing.assert_allclose(x[:, :2], 0.0, atol=1e-12)
    np.testing.assert_allclose(x[:, 2], [0.0, 0.9, 1.8, 2.7], atol=1e-12)


def test_collinear_references():
    rows = [
        row("H"),
        row("H", (0, 0.9)),
        row("H", (1, 0.9), (0, R180)),
        row("H", (2, 0.9), (1, R90), (0, 0.0)),
    ]
    with pytest.raises(ZMatrixError, match="3, 2 and 1 are collinear") as exc:
        zmatrix_coordinates(rows)
    assert exc.value.center == 3


def test_references_at_the_same_position():
    rows = [
        row("H"),
        row("H", (0, 0.9)),
        row("H", (1, 0.9), (0, R90)),
        row("H", (1, 0.0), (0, R90), (2, R90)),
        row("H", (3, 0.9), (1, R90), (0, R90)),
    ]
    with pytest.raises(ZMatrixError, match="same position") as exc:
        zmatrix_coordinates(rows)
    assert exc.value.center == 4


def test_dihedral_references_at_the_same_position():
    # Center 3 is at the position of center 1, so the dihedral of center 4 has
    # its second and third references at the same position.
    rows = [
        row("H"),
        row("H", (0, 0.9)),
        row("H", (0, 0.0), (1, R90)),
        row("H", (1, 0.9), (2, R90), (0, R90)),
    ]
    with pytest.raises(ZMatrixError, match="references 3 and 1 are at the same") as exc:
        zmatrix_coordinates(rows)
    assert exc.value.center == 3


def test_row_with_the_wrong_size_is_rejected():
    with pytest.raises(ZMatrixError, match="needs 1 references") as exc:
        zmatrix_coordinates([row("H"), row("H")])
    assert exc.value.center == 1


def test_reference_to_a_later_center_is_rejected():
    with pytest.raises(ZMatrixError, match="reference 3"):
        zmatrix_coordinates([row("H"), row("H", (2, 1.0))])


def test_round_trip_with_internal_coordinates():
    rng = np.random.default_rng(7)
    for _ in range(20):
        rows = [row("C"), row("C", (0, rng.uniform(1, 3)))]
        rows.append(
            row("C", (1, rng.uniform(1, 3)), (0, math.radians(rng.uniform(30, 150))))
        )
        for n in range(3, 6):
            a, b, c = rng.permutation(n)[:3]
            phi = math.radians(rng.uniform(20, 160)) * rng.choice([-1, 1])
            theta = math.radians(rng.uniform(30, 150))
            rows.append(
                row(
                    "C",
                    (int(a), rng.uniform(1, 3)),
                    (int(b), theta),
                    (int(c), phi),
                )
            )
        x = zmatrix_coordinates(rows)
        mol = Molecule(["C"] * 6, x, units="bohr")
        for n, r in enumerate(rows):
            if n == 0:
                continue
            coords: list[Internal] = [("bond", n, r.refs[0])]
            if n >= 2:
                coords.append(("angle", n, r.refs[0], r.refs[1]))
            if n >= 3:
                coords.append(("torsion", n, *r.refs))
            np.testing.assert_allclose(values(mol, coords), r.values, atol=1e-10)
