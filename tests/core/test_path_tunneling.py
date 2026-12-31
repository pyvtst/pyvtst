import warnings

import numpy as np
import pytest
import scipy.integrate

from pyvtst.core.path_tunneling import (
    _Profile,
    _ThetaTable,
    _ZeroCurvature,
    path_tunneling,
    sct_effective_mass,
)
from pyvtst.core.rates import cvt_rate, point_zpe, zpe_energy
from pyvtst.core.stationary import StationaryPoint
from pyvtst.core.units import (
    AMU_TO_ME,
    BOLTZMANN_AU,
    CM1_TO_HARTREE,
    KCAL_PER_MOL_TO_HARTREE,
)
from tests.core.paths import (
    make_path,
    path_with_levels,
    reactants,
    with_levels,
)

KCAL = KCAL_PER_MOL_TO_HARTREE
MU = AMU_TO_ME
GENERALIZED = [900.0, 900.0, 2000.0]
T_GRID = np.array([200.0, 300.0, 1000.0])
REFERENCE = sum(zpe_energy(r) for r in reactants())


def profile_path(s, v_ag, frequencies=None, curvature=None, oriented=True):
    """A hand-made path whose V_a^G, from the test reactants, is ``v_ag``."""
    s = np.asarray(s, dtype=np.float64)
    freqs = [GENERALIZED] * s.size if frequencies is None else frequencies
    zpe = np.array([point_zpe(np.asarray(f, float)) for f in freqs])
    energies = REFERENCE + np.asarray(v_ag) - zpe
    return make_path(s, energies, freqs, curvature=curvature, oriented=oriented)


def parabola(s, v_top=10.0 * KCAL, nu=1500.0):
    omega = nu * CM1_TO_HARTREE
    return v_top - 0.5 * MU * omega**2 * np.asarray(s) ** 2


def products_at(kcal):
    """H2 + H products whose zero-point level lies ``kcal`` from the reactants'."""
    h2, h = reactants()
    shifted = StationaryPoint.from_frequencies(
        h2.molecule, h2.energy + kcal * KCAL, h2.frequencies
    )
    return [shifted, h]


S_LONG = np.linspace(-1.0, 1.0, 41)


def exact_parabolic_kappa(v_top, omega, kt, e0=0.0):
    """β exp(βV‡) ∫ P(E) exp(-βE) dE from E0 with the parabolic θ(E)."""

    def ln_p(e):
        below = e <= v_top
        theta = np.pi * np.abs(v_top - e) / omega
        return np.where(
            below, -np.logaddexp(0, 2 * theta), -np.logaddexp(0, -2 * theta)
        )

    def f(e):
        return ln_p(e) - (e - v_top) / kt

    hi = 2 * v_top - e0
    grid = np.linspace(e0, hi, 20001)
    c = float(np.max(f(grid)))
    value, _ = scipy.integrate.quad(
        lambda e: float(np.exp(f(e) - c)), e0, hi, epsabs=0, epsrel=1e-12, limit=500
    )
    return float(np.exp(c) * value / kt + np.exp((e0 - v_top) / kt))


# Action integral


def test_parabolic_theta():
    v = parabola(S_LONG)
    omega = 1500.0 * CM1_TO_HARTREE
    table = _ThetaTable(_Profile(S_LONG, v), _ZeroCurvature(), 0.0)
    v_top = 10.0 * KCAL
    for e in np.linspace(0.0, v_top, 13)[:-1]:
        expected = np.pi * (v_top - e) / omega
        assert table._theta(float(e)) == pytest.approx(expected, rel=1e-6)
        assert float(table.theta(np.array(e))) == pytest.approx(expected, rel=1e-6)


def test_wells_contribute_nothing():
    # A barrier with a well on the product side, deeper than E.
    s = np.linspace(-1.0, 1.5, 51)
    v = parabola(s) + np.where(s > 0.9, 8.0 * KCAL * np.sin(np.pi * (s - 0.9)), 0.0)
    profile = _Profile(s, v)
    e = 0.5 * KCAL
    intervals = profile.above(e)
    assert len(intervals) >= 1
    for a, b in intervals:
        assert profile.spline(0.5 * (a + b)) > e


# ZCT


def test_parabolic_barrier_kappa():
    path = profile_path(S_LONG, parabola(S_LONG))
    result = path_tunneling(reactants(), path, T_GRID)
    omega = 1500.0 * CM1_TO_HARTREE
    for t, kappa in zip(T_GRID, result.kappa, strict=True):
        expected = exact_parabolic_kappa(10.0 * KCAL, omega, BOLTZMANN_AU * t)
        assert kappa == pytest.approx(expected, rel=1e-6)
    assert result.method == "zct"
    assert result.e0 == 0.0
    assert result.v_max == pytest.approx(10.0 * KCAL, rel=1e-12)


def test_reference_at_the_saddle_point():
    path = profile_path(S_LONG, parabola(S_LONG))
    result = path_tunneling(reactants(), path, T_GRID)
    np.testing.assert_allclose(result.kappa_cag, 1.0, rtol=0, atol=1e-12)
    assert result.s_max == pytest.approx(0.0, abs=1e-10)


def test_reference_at_the_variational_transition_state():
    path = profile_path(S_LONG, parabola(S_LONG))
    s_star = np.array([0.0, 0.1, -0.25])
    result = path_tunneling(reactants(), path, T_GRID, s_ref=s_star)
    v = parabola(s_star)
    expected = np.exp(-(10.0 * KCAL - v) / (BOLTZMANN_AU * T_GRID))
    np.testing.assert_allclose(result.kappa_cag, expected, rtol=1e-10)
    assert np.all(result.kappa_cag[1:] < 1.0)
    base = path_tunneling(reactants(), path, T_GRID)
    np.testing.assert_allclose(result.kappa, base.kappa * expected, rtol=1e-10)


@pytest.mark.parametrize("method", ["zct", "sct"])
def test_no_reference_for_icvt_and_muvt(method):
    # The V_a^G maximum lies between the points at 0 and 0.05 bohr.
    curvature = [np.array([0.2, 0.1, 0.0])] * S_LONG.size
    path = profile_path(S_LONG, parabola(S_LONG - S_OFF), curvature=curvature)
    result = path_tunneling(reactants(), path, T_GRID, method, s_ref=None)
    np.testing.assert_array_equal(result.kappa_cag, 1.0)
    at_top = path_tunneling(reactants(), path, T_GRID, method, s_ref=result.s_max)
    np.testing.assert_allclose(result.kappa, at_top.kappa, rtol=1e-12)


def test_high_temperature_limit():
    path = profile_path(S_LONG, parabola(S_LONG))
    result = path_tunneling(reactants(), path, 1e5)
    assert result.kappa[0] == pytest.approx(1.0, abs=1e-2)


def test_reported_profile():
    curvature = [[0.0, 0.0, 0.5]] * S_LONG.size
    path = profile_path(S_LONG, parabola(S_LONG), curvature=curvature)
    result = path_tunneling(reactants(), path, T_GRID, "sct")
    np.testing.assert_array_equal(result.s, path.s)
    np.testing.assert_allclose(result.v_ag, path.v_ag, rtol=0, atol=1e-14)
    assert np.all(result.mu_eff > 0)
    assert np.all(result.mu_eff <= 1)
    assert np.all(np.diff(result.energies) > 0)
    assert np.all((result.probability >= 0) & (result.probability <= 1))
    for name in ("T", "kappa", "kappa_cag", "s", "v_ag", "mu_eff", "probability"):
        with pytest.raises(ValueError, match="read-only"):
            getattr(result, name)[0] = 0.0


def test_low_temperature_high_barrier():
    v_top = 50.0 * KCAL
    s = np.linspace(-2.0, 2.0, 81)
    path = profile_path(s, parabola(s, v_top=v_top, nu=3000.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = path_tunneling(reactants(), path, 100.0)
    assert np.isfinite(result.kappa[0])
    assert result.kappa[0] > 0


def test_unknown_method():
    path = profile_path(S_LONG, parabola(S_LONG))
    with pytest.raises(ValueError, match="'zct' or 'sct'"):
        path_tunneling(reactants(), path, 300.0, "lct")


def test_reference_outside_the_path():
    path = profile_path(S_LONG, parabola(S_LONG))
    with pytest.raises(ValueError, match="s_ref"):
        path_tunneling(reactants(), path, 300.0, s_ref=1.5)


# E0 and the path ends


def short_path():
    s = np.linspace(-1.0, 0.5, 31)
    v = 10.0 * KCAL - 28.0 * KCAL * s**2  # 3 kcal/mol at s = +0.5
    return profile_path(s, v)


def test_path_too_short():
    with pytest.warns(UserWarning, match="tunneling: the path ends") as record:
        result = path_tunneling(
            reactants(), short_path(), 300.0, products=products_at(-5.0)
        )
    assert result.e0 == pytest.approx(3.0 * KCAL, rel=1e-12)
    messages = [str(w.message) for w in record if "path ends" in str(w.message)]
    assert len(messages) == 1
    assert "product side" in messages[0]
    assert "s = +0.5000" in messages[0]
    assert "3.00 kcal/mol above" in messages[0]


def test_unoriented_end_is_named_by_sign():
    s = np.linspace(-1.0, 0.5, 31)
    path = profile_path(s, 10.0 * KCAL - 28.0 * KCAL * s**2, oriented=False)
    with pytest.warns(UserWarning, match="s > 0 end"):
        path_tunneling(reactants(), path, 300.0)


def test_long_enough_path():
    path = profile_path(S_LONG, parabola(S_LONG))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = path_tunneling(reactants(), path, 300.0, products=products_at(-2.0))
    assert result.e0 == 0.0


def test_products_above_reactants_set_e0():
    path = profile_path(S_LONG, parabola(S_LONG))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = path_tunneling(reactants(), path, 300.0, products=products_at(2.0))
    assert result.e0 == pytest.approx(2.0 * KCAL, rel=1e-12)


@pytest.mark.filterwarnings("ignore:tunneling. the path ends")
def test_barrier_top_outside_the_path():
    s = np.linspace(-1.0, 0.0, 21)
    path = profile_path(s, 10.0 * KCAL + 5.0 * KCAL * s)
    # E0 is raised to the path end, which is the maximum itself, so the
    # warning comes with the error.
    with (
        pytest.warns(UserWarning, match="barrier top is not inside the path"),
        pytest.raises(ValueError, match="not above"),
    ):
        path_tunneling(reactants(), path, 300.0)


def test_no_barrier_above_e0():
    path = profile_path(S_LONG, parabola(S_LONG))
    with pytest.raises(ValueError, match=r"V\^AG = 10\.000 kcal/mol.*E0 = 12\.000"):
        path_tunneling(reactants(), path, 300.0, products=products_at(12.0))


def test_too_few_usable_points():
    path = profile_path([-0.1, 0.0], parabola(np.array([-0.1, 0.0])))
    with pytest.raises(ValueError, match="at least 3"):
        path_tunneling(reactants(), path, 300.0)


# Detailed balance


def soft_path(curvature=None):
    freqs = [[500.0 + 200.0 * x, 900.0, 2000.0] for x in S_LONG]
    return profile_path(S_LONG, parabola(S_LONG), freqs, curvature=curvature)


@pytest.mark.parametrize("method", ["zct", "sct"])
@pytest.mark.parametrize("theory", ["tst", "cvt"])
def test_forward_and_reverse(method, theory):
    curvature = [[0.1 * x, 0.2, 0.4 + 0.3 * x] for x in S_LONG]
    path = soft_path(curvature)
    products = products_at(-3.0)
    s_fwd = s_rev = np.zeros_like(T_GRID)
    if theory == "cvt":
        s_fwd = cvt_rate(reactants(), path, T_GRID).s_star
        s_rev = cvt_rate(products, path, T_GRID).s_star
        assert np.any(s_fwd != 0.0)
    forward = path_tunneling(
        reactants(), path, T_GRID, method, products=products, s_ref=s_fwd
    )
    reverse = path_tunneling(
        products, path, T_GRID, method, products=reactants(), s_ref=s_rev
    )
    np.testing.assert_allclose(forward.kappa, reverse.kappa, rtol=1e-10)


# SCT


def test_zero_curvature():
    zeros = [[0.0, 0.0, 0.0]] * S_LONG.size
    path = soft_path(zeros)
    zct = path_tunneling(reactants(), path, T_GRID, "zct")
    sct = path_tunneling(reactants(), path, T_GRID, "sct")
    np.testing.assert_array_equal(sct.mu_eff, 1.0)
    np.testing.assert_allclose(sct.kappa, zct.kappa, rtol=1e-12)


def test_constant_curvature():
    freqs = np.array(GENERALIZED)
    kappa_m = np.array([0.1, -0.2, 0.6])
    s = np.linspace(-0.5, 0.5, 11)
    mu_eff = sct_effective_mass(s, [freqs] * s.size, [kappa_m] * s.size, s)
    kappa = np.linalg.norm(kappa_m)
    inv_t4 = np.sum((kappa_m / kappa) ** 2 * (MU * freqs * CM1_TO_HARTREE) ** 2)
    a = kappa * inv_t4**-0.25
    np.testing.assert_allclose(mu_eff, np.exp(-2 * a - a * a), rtol=1e-10)
    assert np.all(mu_eff < 1)


def test_corner_cutting_raises_tunneling():
    curvature = [[0.3 * np.cos(x), 0.5, 1.5 * np.exp(-4.0 * x * x)] for x in S_LONG]
    path = soft_path(curvature)
    zct = path_tunneling(reactants(), path, T_GRID, "zct")
    sct = path_tunneling(reactants(), path, T_GRID, "sct")
    assert np.all(sct.mu_eff <= 1)
    assert np.any(sct.mu_eff < 0.9)
    assert np.all(sct.kappa >= zct.kappa)
    assert np.all(sct.kappa > 1.01 * zct.kappa)


def test_sct_bridges_points_without_curvature():
    curvature = [None if abs(x) < 1e-12 else [0.0, 0.2, 0.5] for x in S_LONG]
    path = soft_path(curvature)
    result = path_tunneling(reactants(), path, T_GRID, "sct")
    assert np.all(np.isfinite(result.mu_eff))
    i = int(np.argmin(np.abs(result.s)))
    assert result.mu_eff[i] == pytest.approx(result.mu_eff[i + 1], rel=0.05)


def test_path_without_curvature():
    path = soft_path()
    with pytest.raises(ValueError, match=r"curvature, which this path does not have"):
        path_tunneling(reactants(), path, 300.0, "sct")


def test_effective_mass_needs_two_points():
    with pytest.raises(ValueError, match="two or more"):
        sct_effective_mass([0.0], [GENERALIZED], [[0.1, 0.2, 0.3]], 0.0)


def test_effective_mass_checks_its_inputs():
    with pytest.raises(ValueError, match="one entry per point"):
        sct_effective_mass([0.0, 0.1], [GENERALIZED], [[0.1, 0.2, 0.3]] * 2, 0.0)
    with pytest.raises(ValueError, match="point 1 has 2 components for 3"):
        sct_effective_mass(
            [0.0, 0.1], [GENERALIZED] * 2, [[0.1, 0.2, 0.3], [0.1, 0.2]], 0.0
        )


# A barrier top between path points


S_OFF = 0.013  # bohr, between the points at 0 and 0.05


def test_barrier_top_between_path_points():
    v = parabola(S_LONG - S_OFF)
    profile = _Profile(S_LONG, v)
    assert profile.s_max == pytest.approx(S_OFF, abs=1e-10)
    assert profile.v_max == pytest.approx(10.0 * KCAL, rel=1e-12)
    assert profile.v_max > v.max()


def test_turning_points_between_the_same_path_points():
    # Just below the top both turning points lie between s = 0 and 0.05.
    v_top = 10.0 * KCAL
    omega = 1500.0 * CM1_TO_HARTREE
    table = _ThetaTable(
        _Profile(S_LONG, parabola(S_LONG - S_OFF)), _ZeroCurvature(), 0.0
    )
    e = v_top - 1e-6
    roots = table.profile.spline.solve(e, extrapolate=False)
    assert np.all((roots > 0.0) & (roots < 0.05))
    assert table._theta(e) == pytest.approx(np.pi * (v_top - e) / omega, rel=1e-6)


# Electronic levels


def test_detailed_balance_with_levels():
    curvature = [[0.1 * x, 0.2, 0.4 + 0.3 * x] for x in S_LONG]
    path = soft_path(curvature)
    h2, h = reactants()
    reacts = [h2, with_levels(h, [(2, -70.0), (2, 70.0)])]
    other, atom = products_at(-3.0)
    prods = [other, with_levels(atom, [(2, -200.0), (4, 100.0)])]
    forward = path_tunneling(reacts, path, T_GRID, "sct", products=prods, s_ref=0.0)
    reverse = path_tunneling(prods, path, T_GRID, "sct", products=reacts, s_ref=0.0)
    np.testing.assert_allclose(forward.kappa, reverse.kappa, rtol=1e-10)


def test_path_and_tunneling_profiles_agree_with_levels():
    h2, h = reactants()
    reacts = [h2, with_levels(h, [(2, -70.0), (2, 70.0)])]
    path = path_with_levels(soft_path(), reacts, [(2, -100.0)])
    result = path_tunneling(reacts, path, T_GRID, "zct")
    np.testing.assert_allclose(path.v_ag, result.v_ag, rtol=0.0, atol=1e-12)


def test_same_shift_keeps_kappa():
    level = [(2, -100.0)]
    curvature = [[0.1 * x, 0.2, 0.4 + 0.3 * x] for x in S_LONG]
    plain = soft_path(curvature)
    h2, h = reactants()
    reacts = [h2, with_levels(h, level)]
    path = path_with_levels(plain, reacts, level)
    a = path_tunneling(reactants(), plain, T_GRID, "sct", s_ref=0.0)
    b = path_tunneling(reacts, path, T_GRID, "sct", s_ref=0.0)
    np.testing.assert_allclose(b.kappa, a.kappa, rtol=1e-10)
    np.testing.assert_allclose(b.v_max, a.v_max, rtol=1e-10)


# Imaginary modes on the tunneling path

IMAGINARY = [-200.0, 1000.0, 2000.0]


def imaginary_path(indices, s=S_LONG, v=None, curvature=None):
    """A path with the frequencies ``IMAGINARY`` at the points ``indices``."""
    freqs = [IMAGINARY if i in indices else GENERALIZED for i in range(s.size)]
    v = parabola(s) if v is None else v
    return profile_path(s, v, freqs, curvature=curvature)


def test_zero_point_energy_of_zero_for_the_mode():
    i = int(np.argmin(np.abs(S_LONG + 0.3)))
    path = imaginary_path({i})
    with pytest.warns(UserWarning, match="not reliable"):
        result = path_tunneling(reactants(), path, 300.0, imaginary_modes="zero")
    (j,) = np.flatnonzero(result.s == path.s[i])
    expected = path.energies[i] + 0.5 * 3000.0 * CM1_TO_HARTREE - REFERENCE
    assert result.v_ag[j] == pytest.approx(expected, abs=1e-12)
    assert result.s.size == S_LONG.size


def test_the_default_rule_is_zero():
    path = imaginary_path({14})
    with pytest.warns(UserWarning, match="not reliable"):
        default = path_tunneling(reactants(), path, T_GRID)
    with pytest.warns(UserWarning, match="not reliable"):
        zero = path_tunneling(reactants(), path, T_GRID, imaginary_modes="zero")
    np.testing.assert_allclose(default.kappa, zero.kappa, rtol=1e-12)
    np.testing.assert_array_equal(default.v_ag, zero.v_ag)


def test_rule_exclude_leaves_the_point_out():
    i = int(np.argmin(np.abs(S_LONG + 0.3)))
    path = imaginary_path({i})
    with pytest.warns(UserWarning, match="left out of the adiabatic profile") as record:
        result = path_tunneling(reactants(), path, 300.0, imaginary_modes="exclude")
    assert path.s[i] not in result.s
    assert result.s.size == S_LONG.size - 1
    (message,) = [str(w.message) for w in record]
    assert "s = -0.3000 ([-200.0] cm^-1)" in message


def test_warning_inside_the_tunneling_region():
    path = imaginary_path({18, 19, 20, 21})
    with pytest.warns(UserWarning, match="4 path points above E0") as record:
        path_tunneling(reactants(), path, 300.0)
    (message,) = [str(w.message) for w in record]
    assert "from s = -0.1000 to +0.0500 bohr" in message
    assert "-200.0 cm^-1" in message
    assert "kappa is not reliable" in message
    assert "internal coordinates" in message


def test_warning_for_one_point():
    with pytest.warns(UserWarning, match="1 path point above E0.* has an imaginary"):
        path_tunneling(reactants(), imaginary_path({20}), 300.0)


def test_no_warning_outside_the_tunneling_region():
    # V_a^G is below the reactants' zero-point level beyond |s| = 0.62 bohr.
    path = imaginary_path({0, 1, 2, 40})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = path_tunneling(reactants(), path, 300.0)
    assert result.s.size == S_LONG.size
    assert np.all(result.v_ag[[0, 1, 2, 40]] < result.e0)


@pytest.mark.parametrize("method", ["zct", "sct"])
def test_rules_agree_on_a_path_without_such_modes(method):
    curvature = [[0.1 * x, 0.2, 0.4 + 0.3 * x] for x in S_LONG]
    # 30i cm⁻¹ is within the threshold, so it counts with its magnitude.
    freqs = [[-30.0, 900.0, 2000.0 + 100.0 * x] for x in S_LONG]
    path = profile_path(S_LONG, parabola(S_LONG), freqs, curvature=curvature)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        zero = path_tunneling(reactants(), path, T_GRID, method)
        exclude = path_tunneling(
            reactants(), path, T_GRID, method, imaginary_modes="exclude"
        )
    np.testing.assert_allclose(zero.kappa, exclude.kappa, rtol=1e-12)
    np.testing.assert_array_equal(zero.v_ag, exclude.v_ag)


def test_unknown_rule():
    path = profile_path(S_LONG, parabola(S_LONG))
    with pytest.raises(ValueError, match=r"imaginary_modes.*'zero' or 'exclude'.*keep"):
        path_tunneling(reactants(), path, 300.0, imaginary_modes="keep")


@pytest.mark.filterwarnings("ignore:tunneling. 3 path points above E0")
def test_mode_beyond_the_threshold_has_no_curvature_term():
    inside = {19, 20, 21}
    curvature = [
        [0.5, 0.0, 0.0] if i in inside else [0.0, 0.2, 0.5] for i in range(S_LONG.size)
    ]
    result = path_tunneling(
        reactants(), imaginary_path(inside, curvature=curvature), T_GRID, "sct"
    )
    np.testing.assert_array_equal(result.mu_eff[[19, 20, 21]], 1.0)
    assert np.all(result.mu_eff[:15] < 1.0)


@pytest.mark.filterwarnings("ignore:tunneling. path points with imaginary")
def test_end_points_left_out_by_the_rule_exclude():
    s = np.linspace(-1.0, 0.75, 36)
    v = 10.0 * KCAL - 28.0 * KCAL * s**2  # 3 kcal/mol at s = +0.5
    path = imaginary_path(set(range(31, 36)), s, v)
    with pytest.warns(UserWarning, match="tunneling: the path ends") as record:
        result = path_tunneling(
            reactants(),
            path,
            300.0,
            products=products_at(-5.0),
            imaginary_modes="exclude",
        )
    assert result.e0 == pytest.approx(3.0 * KCAL, rel=1e-9)
    (message,) = [str(w.message) for w in record if "path ends" in str(w.message)]
    assert "s = +0.5000" in message
    assert 'imaginary_modes "exclude"' in message
    assert "internal coordinates" in message
    assert "widen" not in message


@pytest.mark.filterwarnings("ignore:tunneling. path points with imaginary")
def test_rule_exclude_on_a_short_path_gives_the_usual_advice():
    # The point that is left out is inside the path, so the path is too short.
    s = np.linspace(-1.0, 0.5, 31)
    path = imaginary_path({25}, s, 10.0 * KCAL - 28.0 * KCAL * s**2)
    with pytest.warns(UserWarning, match=r"widen the path's s range \(s_max\)"):
        path_tunneling(reactants(), path, 300.0, imaginary_modes="exclude")


@pytest.mark.filterwarnings("ignore:tunneling. .* above E0")
@pytest.mark.parametrize("method", ["zct", "sct"])
def test_mode_that_crosses_the_threshold(method):
    # The lowest mode goes from 800 to 800i cm⁻¹ along the path, so its
    # zero-point energy drops to zero in one step.
    freqs = [[-800.0 * x, 900.0, 2000.0] for x in S_LONG]
    curvature = [[0.3, 0.2, 0.5]] * S_LONG.size
    path = profile_path(S_LONG, parabola(S_LONG), freqs, curvature=curvature)
    result = path_tunneling(reactants(), path, T_GRID, method)
    assert result.s.size == S_LONG.size
    assert np.all(np.isfinite(result.kappa))
    assert np.all(result.kappa > 0)
    assert np.all((result.probability >= 0) & (result.probability <= 1))
    assert np.all((result.mu_eff > 0) & (result.mu_eff <= 1))
