import re
from pathlib import Path

import numpy as np
import pytest

from pyvtst import ELECTRONIC_LEVELS, Molecule, center_levels
from pyvtst.core.electronic import PUBLISHED_LEVELS
from pyvtst.core.partition import q_elec
from pyvtst.core.units import (
    BOLTZMANN_AU,
    CM1_TO_HARTREE,
    HARTREE_TO_KCAL_PER_MOL,
)

GUIDE = Path(__file__).parents[2] / "docs" / "user" / "molecules.md"

GROUND_TERM_STATES = {
    "F": 6,
    "Cl": 6,
    "Br": 6,
    "I": 6,
    "O": 9,
    "S": 9,
    "C": 9,
    "Si": 9,
    "B": 6,
    "Al": 6,
    "OH": 4,
    "SH": 4,
    "NO": 4,
    "CH": 4,
    "ClO": 4,
}


def weighted_mean(levels):
    return sum(g * e for g, e in levels) / sum(g for g, _ in levels)


def assert_levels(levels, expected, tolerance):
    assert [g for g, _ in levels] == [g for g, _ in expected]
    np.testing.assert_allclose(
        [e for _, e in levels], [e for _, e in expected], rtol=0, atol=tolerance
    )


def test_levels_of_oh():
    assert_levels(ELECTRONIC_LEVELS["OH"], ((2, -69.605), (2, 69.605)), 1e-9)


def test_use_in_a_molecule():
    mol = Molecule(
        ("O", "H"),
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]],
        mult=2,
        electronic_levels=ELECTRONIC_LEVELS["OH"],
    )
    assert mol.electronic_levels == ELECTRONIC_LEVELS["OH"]


def test_every_entry_is_centered():
    assert set(ELECTRONIC_LEVELS) == set(GROUND_TERM_STATES)
    for name, levels in ELECTRONIC_LEVELS.items():
        assert abs(weighted_mean(levels)) < 1e-9, name
        assert sum(g for g, _ in levels) == GROUND_TERM_STATES[name], name
        assert levels == center_levels(PUBLISHED_LEVELS[name]), name


def test_mapping_is_read_only():
    with pytest.raises(TypeError):
        ELECTRONIC_LEVELS["OH"] = ((2, 0.0),)  # type: ignore[index]


def test_nothing_is_automatic(recwarn):
    mol = Molecule(("O", "H"), [[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]], mult=2)
    assert mol.electronic_levels is None
    assert not recwarn.list


def test_chlorine_atom():
    levels = center_levels([(4, 0.0), (2, 882.3515)])
    assert_levels(levels, ((4, -294.1172), (2, 588.2343)), 1e-3)


def test_three_levels():
    given = [(5, 0.0), (3, 158.265), (1, 226.977)]
    levels = center_levels(given)
    assert abs(weighted_mean(levels)) < 1e-9
    np.testing.assert_allclose(
        np.diff([e for _, e in levels]), np.diff([e for _, e in given]), rtol=1e-12
    )


def test_zero_of_the_energies_does_not_matter():
    given = [(5, 0.0), (3, 158.265), (1, 226.977)]
    shifted = [(g, e + 100.0) for g, e in given]
    assert_levels(center_levels(shifted), center_levels(given), 1e-9)


def test_one_level_is_rejected():
    with pytest.raises(ValueError, match="at least two levels"):
        center_levels([(4, 0.0)])


@pytest.mark.parametrize("levels", [[], [(0, 0.0), (2, 1.0)], [(2, np.nan), (2, 1.0)]])
def test_invalid_values_are_rejected(levels):
    with pytest.raises(ValueError, match="electronic_levels"):
        center_levels(levels)


def test_guide_lists_the_published_values():
    rows = {}
    for line in GUIDE.read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.split("|")[1:-1]]
        if len(cells) == 4 and "](https://" in cells[3]:
            pairs = re.findall(r"\((\d+), ([\d.]+)\)", cells[2])
            rows[cells[0]] = tuple((int(g), float(e)) for g, e in pairs)
    assert rows == dict(PUBLISHED_LEVELS)


def test_numbers_of_the_guide_example():
    oh = Molecule(
        ("O", "H"),
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]],
        mult=2,
        electronic_levels=ELECTRONIC_LEVELS["OH"],
    )
    q = q_elec(oh, 300.0)[0]
    shift = -oh.ground_level
    ratio = 2.0 / (q * np.exp(shift / (BOLTZMANN_AU * 300.0)))
    assert f"{q:.2f}" == "3.03"
    assert f"{shift * HARTREE_TO_KCAL_PER_MOL:.2f}" == "0.20"
    assert f"{ratio:.2f}" == "0.47"
    for name, kcal in (("Br", "3.5"), ("I", "7.2")):
        lowest = -ELECTRONIC_LEVELS[name][0][1] * CM1_TO_HARTREE
        assert f"{lowest * HARTREE_TO_KCAL_PER_MOL:.1f}" == kcal
