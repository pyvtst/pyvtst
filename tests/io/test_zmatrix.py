import math

import numpy as np
import pytest

from pyvtst.core.internals import values
from pyvtst.core.units import ANGSTROM_TO_BOHR
from pyvtst.io import from_zmatrix
from pyvtst.io.zmatrix import parse_zmatrix

WATER = "O\nH 1 0.96\nH 1 0.96 2 104.5"
ACETYLENE = "C\nC 1 1.20\nX 2 1.0 1 90\nH 2 1.06 3 90 1 180\nH 1 1.06 2 180 3 0"


def check_water(mol, bond=0.96 * ANGSTROM_TO_BOHR):
    assert mol.symbols == ("O", "H", "H")
    got = values(mol, [("bond", 0, 1), ("bond", 0, 2), ("angle", 1, 0, 2)])
    np.testing.assert_allclose(got[:2], bond, atol=1e-10)
    np.testing.assert_allclose(got[2], math.radians(104.5), atol=1e-10)


def test_water():
    mol = from_zmatrix(WATER, name="water")
    check_water(mol)
    assert (mol.charge, mol.mult, mol.name) == (0, 1, "water")


def test_parse_gives_rows_and_lines():
    rows, lines = parse_zmatrix("\n\nO\nH 1 0.96\n")
    assert [r.symbol for r in rows] == ["O", "H"]
    assert rows[1].refs == (0,)
    assert rows[1].values[0] == pytest.approx(0.96 * ANGSTROM_TO_BOHR)
    assert lines == [(3, "O"), (4, "H 1 0.96")]


def test_leading_blank_lines():
    assert from_zmatrix("\n\n" + WATER) == from_zmatrix(WATER)


def test_arguments_are_passed_through():
    mol = from_zmatrix("H", mult=2, symmetry_number=1)
    assert mol.mult == 2
    np.testing.assert_array_equal(mol.coords, [[0, 0, 0]])


def test_distances_in_bohr():
    mol = from_zmatrix("H\nH 1 1.4", units="bohr")
    np.testing.assert_allclose(mol.coords[1], [0, 0, 1.4], atol=1e-12)


def test_angles_stay_in_degrees():
    check_water(from_zmatrix("O\nH 1 1.81\nH 1 1.81 2 104.5", units="bohr"), bond=1.81)


def test_variables():
    text = "O\nH 1 roh\nH 1 roh 2 ahoh\n\nroh = 0.96\nahoh 104.5"
    assert from_zmatrix(text) == from_zmatrix(WATER)


def test_header_line_in_the_variable_block():
    text = "O\nH 1 roh\nH 1 roh 2 ahoh\n\nVariables:\n\nroh = 0.96\nahoh 104.5"
    assert from_zmatrix(text) == from_zmatrix(WATER)
    assert from_zmatrix(text.replace("Variables:", "CONSTANTS:")) == from_zmatrix(WATER)


def test_negative_variable():
    base = "H\nO 1 1.0\nO 2 1.4 1 100\nH 3 1.0 2 100 1 {}"
    a = from_zmatrix(base.format("-d") + "\n\nd = 120.0")
    b = from_zmatrix(base.format("-120.0"))
    np.testing.assert_allclose(a.coords, b.coords, atol=1e-12)


def test_dummy_atoms_are_removed_and_masses_count_real_atoms():
    mol = from_zmatrix(ACETYLENE, masses=[12.0, 12.0, 1.0, 1.0])
    assert mol.symbols == ("C", "C", "H", "H")
    np.testing.assert_array_equal(mol.masses, [12.0, 12.0, 1.0, 1.0])
    axis = mol.coords - mol.coords[0]
    assert np.linalg.matrix_rank(axis, tol=1e-10) == 1
    assert values(mol, [("bond", 0, 1)])[0] == pytest.approx(1.20 * ANGSTROM_TO_BOHR)


def test_wrong_mass_count():
    with pytest.raises(ValueError, match="masses"):
        from_zmatrix(ACETYLENE, masses=[12.0, 12.0, 1.0, 1.0, 1.0])


def test_unknown_unit():
    with pytest.raises(ValueError, match=r"units.*'nm'"):
        from_zmatrix("H", units="nm")  # type: ignore[arg-type]


def test_collinear_references_report_the_line():
    text = "H\nH 1 0.9\nH 2 0.9 1 180\nH 3 0.9 2 90 1 0"
    with pytest.raises(ValueError, match=r"line 4: .*3, 2 and 1 are collinear"):
        from_zmatrix(text)


def test_references_at_the_same_position_report_the_line():
    text = "H\nH 1 0.9\nH 2 0.9 1 90\nH 2 1e-9 1 90 3 90\nH 4 0.9 2 90 1 90"
    with pytest.raises(ValueError, match=r"line 5: .*same position"):
        from_zmatrix(text)


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("O\nH 1", r"line 2: center 2 needs 'symbol a r'.*'H 1'"),
        ("O\nH 1 0.9 2", r"line 2: center 2 needs"),
        ("O\nH 1 0.9\nH 1 0.9 2", r"line 3: center 3 needs"),
        ("H\nH 1 0.9\nH 4 0.96 1 104.5", r"line 3: .*reference 4"),
        ("H\nH 1 0.9\nH 1 0.96 1 104.5", r"line 3: .*twice"),
        ("H\nH 0 0.9", r"line 2: .*reference 0"),
        ("H\nH C1 0.9", r"line 2: .*not a center number"),
        ("H\nQ 1 1.0", r"line 2: .*'Q'"),
        ("H\nC1 1 1.0", r"line 2: .*'C1'.*labels"),
        ("H\nH 1 0", r"line 2"),
        ("H\nH 1 -0.5", r"line 2"),
        ("H\nH 1 1.0.0", r"line 2: .*not a number or variable"),
        ("H\nH 1 nan", r"line 2: .*finite"),
        ("H\nH 1 inf", r"line 2: .*finite"),
        ("H\nH 1 1.0\nH 1 1.0 2 0", r"line 3"),
        ("H\nH 1 1.0\nH 1 1.0 2 190", r"line 3"),
        ("H\nH 1 1.0\nH 1 1.0 2 inf", r"line 3"),
        ("H\nH 1 roh", r"line 2: .*'roh'"),
        ("H\nH 1 roh\n\nroh = 1\nroh = 2", r"line 5: .*'roh'"),
        ("H\nH 1 1.0\n\nrch = 1.0", r"line 4: .*'rch'"),
        ("H\nH 1 roh\n\nroh = abc", r"line 4: .*not a number"),
        ("H\nH 1 roh\n\nroh = nan", r"line 4: .*finite"),
        ("H\nH 1 roh\n\nroh", r"line 4: .*name = value"),
        ("H\nH 1 roh\n\nroh = 1 2", r"line 4: .*name = value"),
        ("X\nX 1 1.0", "no real atoms"),
        ("", "no center lines"),
        ("\n  \n", "no center lines"),
    ],
)
def test_errors(text, match):
    with pytest.raises(ValueError, match=match):
        from_zmatrix(text)


def test_electronic_levels_passed_through():
    mol = from_zmatrix("O\nH 1 0.97", mult=2, electronic_levels=[(2, -70.0), (2, 70.0)])
    assert mol.electronic_levels == ((2, -70.0), (2, 70.0))
