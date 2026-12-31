"""Dual-level ISPE: point selection, mapped coordinate, correction, builders."""

import math
import warnings

import numpy as np
import pytest

from pyvtst import Molecule
from pyvtst.core.dual_level import (
    DualLevelResult,
    check_points,
    check_range,
    corrected_maximum,
    dual_level_path,
    dual_level_point,
    ispe_correction,
    ispe_range,
    mapped_coordinate,
    select_points,
    unscaled_imaginary_frequency,
)
from pyvtst.core.stationary import StationaryPoint
from pyvtst.core.units import AMU_TO_ME, CM1_TO_HARTREE
from tests.core.paths import make_path
from tests.core.test_rates import h2, h3_ts

GRID = np.round(np.arange(-50, 51) * 0.01, 10)  # -0.5 ... 0.5 bohr, every 0.01


def grid_path(s=GRID, energies=None):
    s = np.asarray(s, dtype=float)
    if energies is None:
        energies = -1.16 - 0.02 * s**2
    return make_path(s, energies, [None] * s.size)


def selected_s(path, points):
    return [round(float(path.s[i]), 10) for i in select_points(path, points)]


# --- High-level path points ---------------------------------------------------


def test_count_per_side():
    assert selected_s(grid_path(), 3) == [-0.5, -0.33, -0.17, 0.17, 0.33, 0.5]


def test_no_extra_points():
    assert select_points(grid_path(), 0) == ()


def test_given_s_values_snap():
    assert selected_s(grid_path(), [-0.304, 0.2]) == [-0.3, 0.2]


def test_duplicate_targets_merge():
    assert selected_s(grid_path(), [0.201, 0.199]) == [0.2]


def test_target_at_the_ts_snaps_to_a_neighbour():
    # The TS is never selected; a tie goes to the smaller |s|.
    path = grid_path(s=[-0.2, -0.1, 0.0, 0.1, 0.2])
    assert selected_s(path, [0.0001]) == [0.1]
    assert selected_s(path, [-0.0001]) == [-0.1]


def test_tie_goes_to_the_smaller_abs_s():
    path = grid_path(s=[-0.4, -0.2, 0.0, 0.2, 0.4])
    assert selected_s(path, [0.3]) == [0.2]
    assert selected_s(path, [-0.3]) == [-0.2]


def test_short_side():
    path = grid_path(s=GRID[GRID <= 0.0])
    assert selected_s(path, 2) == [-0.5, -0.25]


def test_ts_only_path():
    assert select_points(grid_path(s=[0.0]), 3) == ()


def test_s_value_outside_the_path():
    with pytest.raises(ValueError, match="outside the path") as info:
        select_points(grid_path(), [0.8])
    message = str(info.value)
    for text in ("0.8", "-0.5", "0.5"):
        assert text in message


@pytest.mark.parametrize(
    ("points", "error"),
    [
        (-1, ValueError),
        (True, TypeError),
        ("3", TypeError),
        (2.5, TypeError),
        ([], ValueError),
        ([0.1, 0.0], ValueError),
        ([0.1, math.nan], ValueError),
        ([0.1, "x"], TypeError),
        ([0.1, False], TypeError),
    ],
)
def test_invalid_points(points, error):
    with pytest.raises(error, match="high_level_points"):
        check_points(points)


def test_points_accept_numpy_values():
    assert check_points(np.int64(2)) == 2
    assert check_points(np.array([0.1, -0.2])) == (0.1, -0.2)


# --- Mapped coordinate --------------------------------------------------------


def frequency_for(curvature):
    """The imaginary frequency (cm⁻¹) with μω² = curvature (hartree/bohr²)."""
    return math.sqrt(curvature / AMU_TO_ME) / CM1_TO_HARTREE


def test_symmetric_barrier():
    s0, length = ispe_range(-1.0, -0.99, -1.0, frequency_for(0.04))
    assert s0 == pytest.approx(0.0, abs=1e-12)
    assert length == pytest.approx(0.5, rel=1e-12)


def test_strongly_asymmetric_barrier():
    nu = frequency_for(0.04)
    s0, length = ispe_range(-1.0, -0.99, -0.99 - 0.16, nu)
    a = 0.5  # |s_A0| = sqrt(0.01 / 0.04)
    assert s0 == pytest.approx(a / 2, rel=1e-12)
    assert length == pytest.approx(1.5 * a, rel=1e-12)


def test_user_given_range():
    s0, length = ispe_range(-1.0, -0.99, -1.0, frequency_for(0.04), length=0.8)
    assert s0 == pytest.approx(0.0, abs=1e-12)
    assert length == 0.8


@pytest.mark.parametrize("value", [0, -1.0, math.nan, math.inf, True, "0.8"])
def test_invalid_user_given_range(value):
    with pytest.raises(ValueError, match="ispe_range") as info:
        check_range(value)
    assert repr(value) in str(info.value) or str(float(value)) in str(info.value)


def test_freq_scale_does_not_change_z():
    unscaled = h3_ts()
    scaled = StationaryPoint.from_frequencies(
        unscaled.molecule, unscaled.energy, [-1500.0, 900.0, 900.0, 2000.0], 0.0, 0.95
    )
    nu1 = unscaled_imaginary_frequency(unscaled)
    nu2 = unscaled_imaginary_frequency(scaled)
    assert nu1 == pytest.approx(1500.0)
    assert nu2 == pytest.approx(1500.0)
    assert ispe_range(-1.17, -1.16, -1.17, nu1) == pytest.approx(
        ispe_range(-1.17, -1.16, -1.17, nu2)
    )


def test_minimum_has_no_imaginary_frequency():
    with pytest.raises(ValueError, match="saddle"):
        unscaled_imaginary_frequency(h2())


@pytest.mark.parametrize("v_r", [-0.98, -0.99])
def test_no_ll_barrier(v_r):
    with pytest.raises(ValueError, match="LL barrier above both"):
        ispe_range(v_r, -0.99, -1.0, 1500.0)


def test_no_ll_barrier_with_a_user_given_range():
    with pytest.raises(ValueError, match="LL barrier above both"):
        ispe_range(-0.98, -0.99, -1.0, 1500.0, length=0.8)


@pytest.mark.parametrize("nu", [0.0, -100.0, math.nan])
def test_invalid_frequency(nu):
    with pytest.raises(ValueError, match="imaginary_frequency"):
        ispe_range(-1.0, -0.99, -1.0, nu)


def test_mapped_coordinate():
    z = mapped_coordinate([-np.inf, 0.1, 0.3, np.inf], 0.1, 0.2)
    assert z[0] == -1.0
    assert z[1] == 0.0
    assert z[2] == pytest.approx(0.5)
    assert z[3] == 1.0


# --- Interpolated energy correction -------------------------------------------


def test_nodes_are_exact():
    path_s = [-0.5, -0.3, -0.1, 0.0, 0.1, 0.3, 0.5]
    path_dv = [0.004, 0.006, 0.0071, 0.0075, 0.0068, 0.005, 0.003]
    corr = ispe_correction(0.05, 0.4, 0.002, 0.001, path_s, path_dv)
    np.testing.assert_allclose(corr(path_s), path_dv, rtol=0, atol=1e-12)
    np.testing.assert_allclose(corr(np.array([-1e12, 1e12])), [0.002, 0.001], atol=1e-9)
    assert corr.nodes_z[0] == -1.0
    assert corr.nodes_z[-1] == 1.0
    assert np.all(np.diff(corr.nodes_z) > 0)


def test_three_nodes():
    corr = ispe_correction(0.0, 0.5, 0.001, 0.002, [0.0], [0.003])
    assert corr.nodes_z.tolist() == [-1.0, 0.0, 1.0]
    np.testing.assert_array_equal(corr.nodes_s, [-np.inf, 0.0, np.inf])
    np.testing.assert_array_equal(corr.nodes_dv, [0.001, 0.003, 0.002])


def test_linear_data_gives_a_straight_line():
    s0, length = 0.1, 0.3
    path_s = np.array([-0.4, -0.2, 0.0, 0.2, 0.5])
    a, b = 0.003, -0.002

    def line(z):
        return a + b * z

    path_dv = line(mapped_coordinate(path_s, s0, length))
    corr = ispe_correction(s0, length, line(-1.0), line(1.0), path_s, path_dv)
    s = np.linspace(-3.0, 3.0, 301)
    np.testing.assert_allclose(corr(s), line(corr.z(s)), rtol=0, atol=1e-12)


def test_monotonic_quadratic_in_z_is_reproduced():
    def quadratic(z):
        return 0.001 * (z + 2.0) ** 2

    z = np.array([-1.0, -0.5, 0.2, 1.0])
    # s0 = 0 and L = 1 give z(s) = (2/π) arctan(s).
    s_nodes = np.tan(z[1:3] * np.pi / 2)
    corr = ispe_correction(
        0.0, 1.0, quadratic(-1.0), quadratic(1.0), s_nodes, quadratic(z[1:3])
    )
    assert float(corr(np.array([0.0]))[0]) == pytest.approx(0.004, abs=1e-12)


def test_correction_input_checks():
    with pytest.raises(ValueError, match="path_dv"):
        ispe_correction(0.0, 1.0, 0.0, 0.0, [0.0, 0.1], [0.0])
    with pytest.raises(ValueError, match="own s value"):
        ispe_correction(0.0, 1.0, 0.0, 0.0, [0.1, 0.1], [0.0, 0.0])


# --- Dual-level stationary points and path ------------------------------------

S = np.round(np.arange(-5, 6) * 0.1, 10)
FREQS = [[-800.0 + 40 * k, 900.0, 900.0, 2000.0 - 10 * k] for k in range(S.size)]
FREQS[5] = [-1500.0, 900.0, 900.0, 2000.0]


def ll_path():
    return make_path(S, -1.16 - 0.03 * S**2, FREQS, curvature=[None] * S.size)


def test_hl_equals_ll():
    path = ll_path()
    idx = select_points(path, 2)
    s = path.s[sorted(set(idx) | {path.ts_index})]
    s0, length = ispe_range(-1.67, -1.16, -1.67, 1500.0)
    corr = ispe_correction(s0, length, 0.0, 0.0, s, np.zeros(s.size))
    new = dual_level_path(path, corr, path.reference_energy)
    assert new == path
    point = h3_ts()
    assert dual_level_point(point, point.energy) == point


def test_size_consistent_constant_shift():
    path = ll_path()
    c = 0.0123
    n_atoms = 3
    idx = sorted(set(select_points(path, 2)) | {path.ts_index})
    dv = np.full(len(idx), c * n_atoms)
    s0, length = ispe_range(-1.67, -1.16, -1.67, 1500.0)
    corr = ispe_correction(s0, length, c * n_atoms, c * n_atoms, path.s[idx], dv)
    new = dual_level_path(path, corr, path.reference_energy + c * n_atoms)
    np.testing.assert_allclose(new.v_mep, path.v_mep, rtol=0, atol=1e-12)
    np.testing.assert_allclose(new.v_ag, path.v_ag, rtol=0, atol=1e-12)
    np.testing.assert_allclose(new.energies - path.energies, c * n_atoms, atol=1e-12)


def test_hl_points_carry_hl_energies():
    path = ll_path()
    idx = sorted(set(select_points(path, 3)) | {path.ts_index})
    hl = path.energies[idx] + 0.01 + 0.004 * path.s[idx] - 0.02 * path.s[idx] ** 2
    s0, length = ispe_range(-1.67, -1.16, -1.66, 1500.0)
    corr = ispe_correction(
        s0, length, 0.012, 0.007, path.s[idx], hl - path.energies[idx]
    )
    new = dual_level_path(path, corr, path.reference_energy + 0.012)
    np.testing.assert_allclose(new.energies[idx], hl, rtol=0, atol=1e-12)
    assert new.energies[path.ts_index] == pytest.approx(
        hl[idx.index(path.ts_index)], abs=1e-12
    )
    assert new.reference_energy == path.reference_energy + 0.012
    reactant_zpe = path.reference_zpe_energy - path.reference_energy
    assert new.reference_zpe_energy == pytest.approx(
        new.reference_energy + reactant_zpe
    )


def test_frequencies_stay_low_level():
    path = ll_path()
    corr = ispe_correction(0.0, 0.4, 0.01, 0.02, [0.0], [0.015])
    new = dual_level_path(path, corr, path.reference_energy + 0.01)
    for a, b in zip(new.frequencies, path.frequencies, strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(new.zpe, path.zpe)
    assert new.curvature == path.curvature
    np.testing.assert_array_equal(new.s, path.s)
    np.testing.assert_array_equal(new.gradients, path.gradients)
    assert new.molecules == path.molecules
    assert new.ts_index == path.ts_index
    assert new.freq_scale == path.freq_scale


def test_dual_level_point_keeps_everything_but_the_energy():
    mol = Molecule(["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], units="bohr")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        point = StationaryPoint.from_frequencies(mol, -1.17, [4400.0], 0.0, 0.97)
        new = dual_level_point(point, -1.1734)
    assert caught == []
    assert new.energy == -1.1734
    assert point.energy == -1.17
    assert new.molecule == point.molecule
    np.testing.assert_array_equal(new.frequencies, point.frequencies)
    assert new.freq_scale == point.freq_scale
    with pytest.raises(ValueError, match="hl_energy"):
        dual_level_point(point, math.nan)


def test_no_new_warning_for_a_noisy_point():
    with pytest.warns(UserWarning, match="numerical noise"):
        noisy = StationaryPoint.from_frequencies(
            h3_ts().molecule, -1.16, [-1500.0, -5.0, 900.0, 2000.0], 10.0
        )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        new = dual_level_point(noisy, -1.15)
    assert new.energy == -1.15


def test_result_without_a_path():
    result = DualLevelResult(
        "leps/none",
        "leps/none?k=f:0.2",
        (-1.17, -0.5),
        (-1.18, -0.5),
        -1.16,
        -1.165,
        None,
        None,
        5.0,
        6.0,
    )
    assert result.nodes_s is None
    assert result.nodes_z is None
    assert result.nodes_dv is None
    assert result.s0 is None
    assert result.L is None


def test_result_with_a_path():
    corr = ispe_correction(0.1, 0.4, 0.01, 0.02, [0.0], [0.015])
    result = DualLevelResult(
        "a", "b", (-1.0,), (-1.01,), -0.9, -0.91, (-1.0,), (-1.02,), 5.0, 6.0, corr
    )
    assert result.nodes_dv is not None
    assert result.nodes_dv.tolist() == [0.01, 0.015, 0.02]
    assert result.s0 == 0.1
    assert result.L == 0.4


# --- Maximum of the corrected energy profile ----------------------------------


def quiet_maximum(path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return corrected_maximum(path)


def test_maximum_at_the_transition_state_is_exactly_zero():
    path = grid_path()
    s_max, v_max = quiet_maximum(path)
    assert s_max == 0.0
    assert v_max == path.v_mep[path.ts_index]


@pytest.mark.parametrize("expected", [-0.2, -0.2037, -0.1111])
def test_maximum_moves_to_the_reactant_side(expected):
    # V_LL = -0.02 s^2 and a correction that falls linearly, -b s.
    b = -2 * 0.02 * expected
    path = grid_path(energies=-1.16 - 0.02 * GRID**2 - b * GRID)
    s_max, v_max = quiet_maximum(path)
    assert s_max == pytest.approx(expected, abs=1e-4)
    top = -1.16 - 0.02 * expected**2 - b * expected - path.reference_energy
    assert v_max == pytest.approx(top, abs=1e-12)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_maximum_at_an_end_of_the_path(sign):
    path = grid_path(energies=-1.16 + sign * 0.1 * GRID)
    with pytest.warns(UserWarning, match="not inside the path") as caught:
        s_max, _ = corrected_maximum(path)
    assert len(caught) == 1
    assert s_max == sign * 0.5
