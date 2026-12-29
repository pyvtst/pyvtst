from pathlib import Path

import numpy as np
import pytest

from pyvtst import Molecule
from pyvtst.core.units import BOHR_TO_ANGSTROM
from pyvtst.io import read_xyz, write_xyz

DATA = Path(__file__).parent / "data"

WATER_ANGSTROM = np.array(
    [[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]]
)


def test_read_water():
    mol = read_xyz(DATA / "water.xyz")
    assert mol.symbols == ("O", "H", "H")
    np.testing.assert_allclose(
        mol.coords, WATER_ANGSTROM / BOHR_TO_ANGSTROM, rtol=0, atol=1e-12
    )
    assert mol.name == "water"


def test_accepts_str_path_and_name_override():
    mol = read_xyz(str(DATA / "water.xyz"), name="H2O")
    assert mol.name == "H2O"


def test_charge_and_multiplicity_passed_through():
    mol = read_xyz(DATA / "h.xyz", mult=2)
    assert mol.mult == 2
    assert mol.symbols == ("H",)


def test_optical_isomers_passed_through():
    assert read_xyz(DATA / "water.xyz", optical_isomers=2).optical_isomers == 2


def test_atom_count_mismatch():
    with pytest.raises(ValueError, match=r"declared 3 atoms, found 2"):
        read_xyz(DATA / "count_mismatch.xyz")


def test_malformed_atom_line():
    with pytest.raises(ValueError, match=r"line 4"):
        read_xyz(DATA / "bad_coordinate.xyz")


def test_multi_frame_reads_first():
    mol = read_xyz(DATA / "multi_frame.xyz")
    assert mol.name == "frame 1"
    assert mol.coords[1, 2] * BOHR_TO_ANGSTROM == pytest.approx(0.74, abs=1e-12)


def test_round_trip(tmp_path):
    masses = [15.99491461957, 2.01410178, 1.00782503223]
    original = Molecule(
        ("O", "H", "H"),
        WATER_ANGSTROM / BOHR_TO_ANGSTROM,
        charge=1,
        mult=2,
        masses=masses,
        symmetry_number=1,
        name="HDO+",
        units="bohr",
    )
    path = tmp_path / "out.xyz"
    write_xyz(original, path)
    back = read_xyz(path, charge=1, mult=2, masses=masses, symmetry_number=1)
    np.testing.assert_allclose(back.coords, original.coords, rtol=0, atol=1e-8)
    assert back.replace(coords=original.coords) == original


def test_electronic_levels_passed_through(tmp_path):
    path = tmp_path / "oh.xyz"
    path.write_text("2\nOH\nO 0 0 0\nH 0 0 0.97\n")
    mol = read_xyz(path, mult=2, electronic_levels=[(2, -70.0), (2, 70.0)])
    assert mol.electronic_levels == ((2, -70.0), (2, 70.0))
