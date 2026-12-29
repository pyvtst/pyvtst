import copy
import dataclasses

import numpy as np
import pytest

from pyvtst import Molecule
from pyvtst.core.elements import element
from pyvtst.core.units import BOHR_TO_ANGSTROM, CM1_TO_HARTREE

WATER_COORDS = np.array(
    [[0.0, 0.0, 0.2217], [0.0, 1.4309, -0.8867], [0.0, -1.4309, -0.8867]]
)
CH4_COORDS = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.19, 1.19, 1.19],
        [-1.19, -1.19, 1.19],
        [-1.19, 1.19, -1.19],
        [1.19, -1.19, -1.19],
    ]
)
CH3_COORDS = np.array(
    [[0.0, 0.0, 0.0], [2.04, 0.0, 0.0], [-1.02, 1.77, 0.0], [-1.02, -1.77, 0.0]]
)


def water(units="bohr", **kwargs):
    return Molecule(("O", "H", "H"), WATER_COORDS, units=units, **kwargs)


# Molecule fields and unit convention


def test_explicit_construction():
    mol = Molecule(("O", "H", "H"), WATER_COORDS, charge=0, mult=1, units="bohr")
    assert mol.symbols == ("O", "H", "H")
    assert mol.coords.shape == (3, 3)
    np.testing.assert_array_equal(mol.coords, WATER_COORDS)
    assert mol.coords.dtype == np.float64
    assert mol.charge == 0
    assert mol.mult == 1
    assert mol.symmetry_number == 1
    assert mol.optical_isomers == 1
    assert mol.name == ""


def test_symbols_canonicalized():
    mol = Molecule(
        ["c", "CL", "h"], np.zeros((3, 3)) + np.arange(3)[:, None], units="bohr"
    )
    assert mol.symbols == ("C", "Cl", "H")


def test_coordinates_default_to_angstrom():
    mol = Molecule(["H", "H"], [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    np.testing.assert_allclose(mol.coords[1, 0], 0.74 / BOHR_TO_ANGSTROM, atol=1e-12)
    np.testing.assert_allclose(mol.coords_angstrom[1, 0], 0.74, atol=1e-12)


def test_charge_and_mult_stay_positional():
    mol = Molecule(("H",), [[0.0, 0.0, 0.0]], 0, 2)
    assert mol.mult == 2


def test_units_angstrom_converts_to_bohr():
    mol = Molecule(["H", "H"], [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]], units="angstrom")
    np.testing.assert_allclose(mol.coords[1, 0], 0.74 / BOHR_TO_ANGSTROM, atol=1e-12)
    np.testing.assert_allclose(mol.coords_angstrom[1, 0], 0.74, atol=1e-12)


def test_units_bohr_stores_unchanged():
    mol = Molecule(["H", "H"], [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]], units="bohr")
    assert mol.coords[1, 0] == 1.4


def test_angstrom_and_bohr_input_agree():
    angstrom = Molecule(("O", "H", "H"), WATER_COORDS, units="angstrom")
    bohr = Molecule(("O", "H", "H"), WATER_COORDS / BOHR_TO_ANGSTROM, units="bohr")
    np.testing.assert_allclose(angstrom.coords, bohr.coords, atol=1e-12)


def test_unknown_units_rejected():
    with pytest.raises(ValueError, match=r"units.*'nm'"):
        Molecule(("O", "H", "H"), WATER_COORDS, units="nm")  # type: ignore[arg-type]


# Default masses


def test_default_masses_most_abundant_isotope():
    mol = Molecule(("C", "H", "H", "H", "H"), CH4_COORDS, units="bohr")
    assert mol.masses.shape == (5,)
    assert mol.masses[0] == 12.0
    np.testing.assert_allclose(mol.masses[1:], 1.00782503, atol=1e-6)


def test_explicit_masses_isotopologue():
    masses = [12.0, 1.00782503, 1.00782503, 1.00782503, 2.01410178]
    mol = Molecule(("C", "H", "H", "H", "H"), CH4_COORDS, masses=masses, units="bohr")
    assert mol.masses[4] == 2.01410178
    np.testing.assert_array_equal(mol.masses, masses)


# Immutability


def test_field_assignment_fails():
    mol = water()
    with pytest.raises(dataclasses.FrozenInstanceError):
        mol.charge = 1
    assert mol.charge == 0


def test_array_write_fails():
    mol = water()
    with pytest.raises(ValueError, match="read-only"):
        mol.coords[0, 0] = 1.0
    with pytest.raises(ValueError, match="read-only"):
        mol.masses[0] = 1.0
    np.testing.assert_array_equal(mol.coords, WATER_COORDS)


def test_caller_array_decoupled():
    coords = WATER_COORDS.copy()
    masses = np.array([15.99491461957, 1.00782503223, 1.00782503223])
    mol = Molecule(("O", "H", "H"), coords, masses=masses, units="bohr")
    coords[0, 0] = 99.0
    masses[0] = 99.0
    np.testing.assert_array_equal(mol.coords, WATER_COORDS)
    assert mol.masses[0] == 15.99491461957


# Basic derived properties


def test_derived_properties_water():
    mol = water()
    assert mol.n_atoms == 3
    assert mol.atomic_numbers == (8, 1, 1)
    assert mol.total_mass == float(np.sum(mol.masses))
    np.testing.assert_array_equal(mol.coords_angstrom, mol.coords * BOHR_TO_ANGSTROM)


# Input validation


def test_empty_symbols_rejected():
    with pytest.raises(ValueError, match="symbols"):
        Molecule((), np.zeros((0, 3)), units="bohr")


def test_unknown_element_rejected():
    with pytest.raises(ValueError, match="Xx"):
        Molecule(("Xx",), np.zeros((1, 3)), units="bohr")


def test_coordinate_shape_mismatch_rejected():
    with pytest.raises(ValueError, match="coords"):
        Molecule(("O", "H", "H"), np.zeros((2, 3)), units="bohr")


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_coordinate_rejected(bad):
    coords = WATER_COORDS.copy()
    coords[1, 2] = bad
    with pytest.raises(ValueError, match="coords"):
        Molecule(("O", "H", "H"), coords, units="bohr")


@pytest.mark.parametrize("masses", [[16.0, 1.0], [16.0, 1.0, 0.0], [16.0, -1.0, 1.0]])
def test_bad_masses_rejected(masses):
    with pytest.raises(ValueError, match="masses"):
        water(masses=masses)


def test_multiplicity_below_one_rejected():
    with pytest.raises(ValueError, match="mult"):
        water(mult=0)


def test_chiral_species():
    assert water(optical_isomers=2).optical_isomers == 2


@pytest.mark.parametrize("value", [0, 3])
def test_optical_isomers_must_be_one_or_two(value):
    with pytest.raises(ValueError, match="optical_isomers"):
        water(optical_isomers=value)


def test_optical_isomers_in_equality_and_replace():
    assert water() != water(optical_isomers=2)
    assert water().replace(optical_isomers=2) == water(optical_isomers=2)


def test_symmetry_number_below_one_rejected():
    with pytest.raises(ValueError, match="symmetry_number"):
        water(symmetry_number=0)


def test_neutral_h_singlet_rejected():
    with pytest.raises(ValueError, match="multiplicity") as excinfo:
        Molecule(("H",), np.zeros((1, 3)), mult=1, units="bohr")
    assert "electron" in str(excinfo.value)


def test_too_many_unpaired_rejected():
    with pytest.raises(ValueError, match="multiplicity"):
        Molecule(("H",), np.zeros((1, 3)), mult=4, units="bohr")


def test_ch3_doublet_accepted():
    mol = Molecule(("C", "H", "H", "H"), CH3_COORDS, mult=2, units="bohr")
    assert mol.mult == 2


def test_charged_species_parity():
    Molecule(("H",), np.zeros((1, 3)), charge=1, mult=1, units="bohr")  # bare proton
    with pytest.raises(ValueError, match="multiplicity"):
        Molecule(("H",), np.zeros((1, 3)), charge=1, mult=2, units="bohr")


# Value equality


def test_equal_molecules():
    assert water() == water()


def test_different_coordinates_not_equal():
    coords = WATER_COORDS.copy()
    coords[2, 1] += 1e-9
    assert water() != Molecule(("O", "H", "H"), coords, units="bohr")


def test_other_fields_affect_equality():
    assert water() != water(name="w")
    assert water() != water(symmetry_number=2)


def test_unhashable():
    with pytest.raises(TypeError):
        hash(water())


# Derived modification


def test_replace_coordinates():
    mol = water(name="w")
    new_coords = WATER_COORDS * 1.01
    moved = mol.replace(coords=new_coords)
    np.testing.assert_array_equal(moved.coords, new_coords)
    assert moved.replace(coords=WATER_COORDS) == mol
    assert moved.symbols == mol.symbols
    assert moved.name == "w"
    np.testing.assert_array_equal(mol.coords, WATER_COORDS)


def test_replace_other_field_keeps_coordinates_exactly():
    mol = water(name="w", units="angstrom")
    renamed = mol.replace(name="x")
    assert renamed.name == "x"
    np.testing.assert_array_equal(renamed.coords, mol.coords)


def test_replace_stored_coordinates_round_trip():
    mol = water(units="angstrom")
    assert mol.replace(coords=mol.coords) == mol


def test_replace_coordinates_in_angstrom():
    mol = water(units="bohr")
    moved = mol.replace(coords=WATER_COORDS, units="angstrom")
    np.testing.assert_allclose(
        moved.coords, WATER_COORDS / BOHR_TO_ANGSTROM, atol=1e-12
    )


def test_replace_units_without_coords_rejected():
    with pytest.raises(ValueError, match="units"):
        water(units="bohr").replace(units="angstrom")


@pytest.mark.skipif(
    not hasattr(copy, "replace"), reason="copy.replace needs Python 3.13"
)
def test_copy_replace_keeps_coordinates_exactly():
    mol = water(units="angstrom")
    renamed = copy.replace(mol, name="x")  # type: ignore[attr-defined]
    np.testing.assert_array_equal(renamed.coords, mol.coords)


def test_replace_symbols_resets_default_masses():
    co = Molecule(["C", "O"], [[0.0, 0.0, 0.0], [0.0, 0.0, 2.13]], units="bohr")
    no = co.replace(symbols=("N", "O"), mult=2)
    np.testing.assert_array_equal(no.masses, [element("N").mass, element("O").mass])


def test_replace_keeps_explicit_masses_when_symbols_unchanged():
    masses = [15.99491461957, 2.01410178, 1.00782503223]
    hdo = water(masses=masses)
    np.testing.assert_array_equal(
        hdo.replace(coords=WATER_COORDS * 1.01).masses, masses
    )
    np.testing.assert_array_equal(hdo.replace(symbols=["o", "h", "h"]).masses, masses)


def test_replace_symbols_with_explicit_masses():
    co = Molecule(["C", "O"], [[0.0, 0.0, 0.0], [0.0, 0.0, 2.13]], units="bohr")
    c13o = co.replace(symbols=("C", "O"), masses=[13.00335484, 15.99491462])
    assert c13o.masses[0] == 13.00335484


def test_replace_invalid_rejected():
    with pytest.raises(ValueError, match="coords"):
        water().replace(coords=np.zeros((2, 3)))


# Electronic levels


def hydroxyl(**kwargs):
    return Molecule(("O", "H"), [[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]], mult=2, **kwargs)


def test_levels_are_stored_in_order():
    mol = hydroxyl(electronic_levels=[(2, 70.0), (2, -70.0)])
    assert mol.electronic_levels == ((2, -70.0), (2, 70.0))
    tied = hydroxyl(electronic_levels=[(4, 0), (2, 0)])
    assert tied.electronic_levels == ((2, 0.0), (4, 0.0))


def test_no_levels_by_default():
    mol = hydroxyl()
    assert mol.electronic_levels is None
    assert mol.effective_levels == ((2, 0.0),)
    assert mol.ground_level == 0.0


def test_ground_level_is_the_lowest_in_hartree():
    mol = hydroxyl(electronic_levels=[(2, 70.0), (2, -70.0)])
    assert mol.ground_level == -70.0 * CM1_TO_HARTREE


def test_default_levels_follow_a_new_multiplicity():
    assert hydroxyl().replace(mult=4).effective_levels == ((4, 0.0),)


def test_levels_in_equality_and_replacement():
    levels = [(2, -70.0), (2, 70.0)]
    first, second = hydroxyl(electronic_levels=levels), hydroxyl()
    assert first != second
    replaced = second.replace(electronic_levels=first.electronic_levels)
    assert first == replaced
    assert first.replace(name="x").electronic_levels == first.electronic_levels


def test_empty_levels():
    with pytest.raises(ValueError, match="electronic_levels"):
        hydroxyl(electronic_levels=[])


@pytest.mark.parametrize("levels", [[2], [(2, 0.0, 1.0)], 2])
def test_levels_must_be_pairs(levels):
    with pytest.raises(ValueError, match="electronic_levels"):
        hydroxyl(electronic_levels=levels)


@pytest.mark.parametrize("degeneracy", [0, 1.5, True])
def test_invalid_degeneracy(degeneracy):
    with pytest.raises(ValueError, match=f"electronic_levels.*{degeneracy!r}"):
        hydroxyl(electronic_levels=[(degeneracy, 0.0)])


@pytest.mark.parametrize("energy", [float("nan"), float("inf"), "0", 10**400])
def test_invalid_energy(energy):
    with pytest.raises(ValueError, match=f"electronic_levels.*{energy!r}"):
        hydroxyl(electronic_levels=[(2, energy)])


def test_species_name_as_levels_gives_a_hint():
    with pytest.raises(ValueError, match=r"ELECTRONIC_LEVELS\['OH'\]"):
        hydroxyl(electronic_levels="OH")
