"""Dual-level (ISPE) rate calculations through Reaction, on two LEPS surfaces."""

import itertools
import warnings
from dataclasses import replace

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from pyvtst import Molecule, Reaction
from pyvtst.core.dual_level import (
    corrected_maximum,
    dual_level_point,
    mapped_coordinate,
)
from pyvtst.core.rates import cvt_rate, generalized_rate_at, tst_rate
from pyvtst.core.tension_spline import TensionSpline
from pyvtst.core.units import (
    BOLTZMANN_AU,
    CM1_TO_HARTREE,
    HARTREE_TO_KCAL_PER_MOL,
)
from pyvtst.engines import CachedEngine
from pyvtst.reaction import THEORIES, TUNNELING
from pyvtst.stores import MemoryStore
from tests.fakes.counting import CallCounter
from tests.fakes.leps import LEPSEngine, collinear_h3
from tests.test_reaction import exact_optimizer

T = np.array([300.0, 1000.0])
HL_K = 0.2  # Sato parameter of the high-level surface


def species():
    h2 = Molecule(
        ["H", "H"], [[0.0, 0.0, 0.0], [1.8, 0.0, 0.0]], name="H2", units="bohr"
    )
    h = Molecule(["H"], [[0.0, 0.0, 0.0]], mult=2, name="H", units="bohr")
    return h2, h, collinear_h3(1.6, 1.9)


def reaction(engine=None, high_level=None, *, products=True, store=None, **kw):
    """H2 + H -> H + H2 on LEPS with exact stationary points."""
    h2, h, ts = species()
    return Reaction(
        [h2, h],
        ts,
        LEPSEngine() if engine is None else engine,
        products=[h, h2] if products else None,
        optimizer=exact_optimizer(),
        store=MemoryStore() if store is None else store,
        high_level=high_level,
        **kw,
    )


def hl_engine(**kw):
    return CallCounter(LEPSEngine(k=HL_K, **kw))


def thinned(path, keep):
    """``path`` without the frequencies and curvature of the points not kept."""
    frequencies = tuple(
        f if k else None for f, k in zip(path.frequencies, keep, strict=True)
    )
    curvature = tuple(
        c if k else None for c, k in zip(path.curvature, keep, strict=True)
    )
    return replace(path, frequencies=frequencies, curvature=curvature)


def quiet_rates(rxn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rxn.rates(*args, **kwargs)


# --- High-level engine --------------------------------------------------------


def test_single_level_has_no_dual_level_details():
    result = quiet_rates(reaction(), T, theory="cvt", tunneling="sct")
    assert result.dual_level is None


def test_high_level_must_be_an_engine():
    with pytest.raises(TypeError, match="high_level"):
        reaction(high_level="ccsd(t)")


def test_no_calls_at_construction():
    ll, hl = CallCounter(LEPSEngine()), hl_engine()
    reaction(ll, hl)
    assert ll.calls == {}
    assert hl.calls == {}


def test_high_level_is_wrapped_in_a_cached_engine():
    rxn = reaction(high_level=LEPSEngine(k=HL_K))
    assert isinstance(rxn.high_level, CachedEngine)
    own = CachedEngine(LEPSEngine(k=HL_K), MemoryStore())
    assert reaction(high_level=own).high_level is own


# --- Validation before any call -----------------------------------------------


def assert_no_calls(*engines):
    for engine in engines:
        assert engine.calls == {}


def test_points_without_a_high_level():
    ll = CallCounter(LEPSEngine())
    with pytest.raises(ValueError, match="high-level engine"):
        reaction(ll).rates(300, theory="cvt", high_level_points=2)
    assert_no_calls(ll)


@pytest.mark.parametrize("kwargs", [{"high_level_points": 2}, {"ispe_range": 0.8}])
def test_points_or_range_without_a_path(kwargs):
    ll, hl = CallCounter(LEPSEngine()), hl_engine()
    with pytest.raises(ValueError, match="needs a path"):
        reaction(ll, hl).rates(300, tunneling="eckart", **kwargs)
    assert_no_calls(ll, hl)


def test_path_calculation_without_products():
    ll, hl = CallCounter(LEPSEngine()), hl_engine()
    with pytest.raises(ValueError, match="dual-level path calculations need products"):
        reaction(ll, hl, products=False).rates(300, theory="cvt")
    assert_no_calls(ll, hl)


@pytest.mark.parametrize(
    ("kwargs", "error", "needle"),
    [
        ({"high_level_points": -1}, ValueError, "-1"),
        ({"high_level_points": True}, TypeError, "True"),
        ({"high_level_points": [0.2, 0.0]}, ValueError, "non-zero"),
        ({"ispe_range": -1.0}, ValueError, "-1.0"),
    ],
)
def test_invalid_values_before_any_call(kwargs, error, needle):
    ll, hl = CallCounter(LEPSEngine()), hl_engine()
    with pytest.raises(error, match=needle):
        reaction(ll, hl).rates(300, theory="cvt", **kwargs)
    assert_no_calls(ll, hl)


def test_s_value_outside_the_path_before_any_hl_path_call():
    hl = hl_engine()
    with pytest.raises(ValueError, match="outside the path"):
        quiet_rates(reaction(high_level=hl), 300, theory="cvt", high_level_points=[0.9])
    # Only the stationary points: H2, H and the transition state.
    assert hl.calls == {"energy": 3}


# --- Dual-level rate calculation ----------------------------------------------


def hl_points(rxn):
    hl = LEPSEngine(k=HL_K)
    ll = rxn.optimize()
    return [
        dual_level_point(sp, hl.energy(sp.molecule))
        for sp in (*ll.reactants, ll.ts, *ll.products)
    ]


def test_dual_level_tst():
    rxn = reaction(high_level=hl_engine())
    result = rxn.rates(T)
    h2, h, ts, *_ = hl_points(rxn)
    expected = tst_rate([h2, h], ts, T)
    np.testing.assert_allclose(result.k_tst, expected.k, rtol=1e-12)
    assert result.barrier_kcal == pytest.approx(
        expected.barrier_zpe * HARTREE_TO_KCAL_PER_MOL, rel=1e-12
    )
    single = reaction().rates(T)
    assert result.barrier_kcal != pytest.approx(single.barrier_kcal, abs=1e-3)


def test_dual_level_cvt_and_sct():
    rxn = reaction(high_level=hl_engine())
    result = quiet_rates(rxn, T, theory="cvt", tunneling="sct")
    path = rxn.dual_level_path()
    h2, h, ts, *_ = hl_points(rxn)
    expected = cvt_rate([h2, h], path, T, ts.imag_threshold)
    np.testing.assert_allclose(result.cvt.k, expected.k, rtol=1e-12)
    assert result.dual_level.nodes_s.size == 9
    pt = result.path_tunneling
    assert pt is not None
    on_path = np.searchsorted(path.s, pt.s)
    np.testing.assert_allclose(pt.v_ag, path.v_ag[on_path], rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    ("theory", "tunneling"), list(itertools.product(THEORIES, TUNNELING))
)
def test_equal_levels_give_single_level_rates(theory, tunneling):
    store = MemoryStore()
    single = quiet_rates(reaction(store=store), T, theory, tunneling)
    dual = quiet_rates(
        reaction(high_level=LEPSEngine(), store=store), T, theory, tunneling
    )
    np.testing.assert_allclose(dual.k, single.k, rtol=1e-12)
    assert dual.dual_level is not None


@pytest.mark.parametrize(
    ("theory", "tunneling"), list(itertools.product(THEORIES, TUNNELING))
)
def test_size_consistent_shift_gives_single_level_rates(theory, tunneling):
    store = MemoryStore()
    single = quiet_rates(reaction(store=store), T, theory, tunneling)
    shifted = LEPSEngine(offset=0.0123)
    dual = quiet_rates(reaction(high_level=shifted, store=store), T, theory, tunneling)
    np.testing.assert_allclose(dual.k, single.k, rtol=1e-10)
    assert dual.dual_level.hl_ts == pytest.approx(dual.dual_level.ll_ts + 3 * 0.0123)


def test_wigner_stays_low_level():
    single = reaction().rates(300, tunneling="wigner")
    dual = reaction(high_level=hl_engine()).rates(300, tunneling="wigner")
    np.testing.assert_array_equal(dual.kappa, single.kappa)


def test_tst_without_products():
    rxn = reaction(high_level=hl_engine(), products=False)
    result = rxn.rates(300, tunneling="eckart")
    assert result.dual_level.hl_products is None
    assert result.dual_level.correction is None
    assert np.all(result.kappa > 1.0)


def test_user_given_range():
    result = quiet_rates(
        reaction(high_level=hl_engine()), 300, theory="cvt", ispe_range=0.8
    )
    default = quiet_rates(reaction(high_level=hl_engine()), 300, theory="cvt")
    assert result.dual_level.L == 0.8
    assert result.dual_level.s0 == pytest.approx(default.dual_level.s0)
    assert abs(default.dual_level.L - 0.8) > 1e-3


def test_count_of_points():
    result = quiet_rates(
        reaction(high_level=hl_engine()), 300, theory="cvt", high_level_points=2
    )
    assert result.dual_level.nodes_s.size == 2 + 2 + 3


# --- Dual-level path ----------------------------------------------------------


def test_dual_level_path_is_the_rates_path():
    ll, hl = CallCounter(LEPSEngine()), hl_engine()
    rxn = reaction(ll, hl)
    path = rxn.dual_level_path()
    ll.calls.clear()
    hl.calls.clear()
    result = quiet_rates(rxn, T, theory="cvt")
    assert ll.calls == {}
    assert hl.calls == {}
    h2, h, ts, *_ = hl_points(rxn)
    expected = cvt_rate([h2, h], path, T, ts.imag_threshold)
    np.testing.assert_allclose(result.cvt.k, expected.k, rtol=1e-12)
    np.testing.assert_array_equal(path.energies, rxn.dual_level_path().energies)


def test_dual_level_path_without_a_high_level():
    with pytest.raises(ValueError, match="high-level engine"):
        reaction().dual_level_path()


def test_dual_level_path_without_products():
    with pytest.raises(ValueError, match="need products"):
        reaction(high_level=hl_engine(), products=False).dual_level_path()


def test_dual_level_path_must_be_a_reaction_path():
    with pytest.raises(TypeError, match="ReactionPath"):
        reaction(high_level=hl_engine()).dual_level_path([0.0, 0.1])


def test_dual_level_path_of_a_given_path():
    rxn = reaction(high_level=hl_engine())
    wide = rxn.compute_mep(s_min=-0.8, s_max=0.8)
    path = rxn.dual_level_path(wide, high_level_points=[-0.6, 0.6])
    np.testing.assert_array_equal(path.s, wide.s)
    hl = LEPSEngine(k=HL_K)
    for s in (-0.6, 0.6):
        i = int(np.argmin(np.abs(wide.s - s)))
        assert path.energies[i] == pytest.approx(
            hl.energy(wide.molecules[i]), abs=1e-12
        )


# --- High-level calls and caching ---------------------------------------------


def test_count_of_hl_calls():
    hl = hl_engine()
    rxn = reaction(high_level=hl)
    quiet_rates(rxn, 300, theory="cvt")
    ll = rxn.optimize()
    path = rxn.compute_mep()
    stationary = [sp.molecule for sp in (*ll.reactants, ll.ts, *ll.products)]
    chosen = [path.molecules[i] for i in (0, 17, 33, 67, 83, 100)]
    distinct = {(m.symbols, m.coords.tobytes()) for m in (*stationary, *chosen)}
    assert hl.calls == {"energy": len(distinct)}


def test_repeated_calculation_makes_no_calls():
    store = MemoryStore()
    # The same engine classes, so the same engine identities in the keys.
    first = reaction(CallCounter(LEPSEngine()), hl_engine(), store=store)
    quiet_rates(first, 300, theory="cvt")
    ll, hl = CallCounter(LEPSEngine()), hl_engine()
    quiet_rates(reaction(ll, hl, store=store), 300, theory="cvt")
    assert ll.calls == {}
    assert hl.calls == {}


def test_the_curve_is_calculated_from_stored_energies():
    store = MemoryStore()
    first = reaction(CallCounter(LEPSEngine()), hl_engine(), store=store)
    quiet_rates(first, 300, theory="cvt")
    ll, hl = CallCounter(LEPSEngine()), hl_engine()
    rxn = reaction(ll, hl, store=store)
    dual = quiet_rates(rxn, 300, theory="cvt").dual_level
    path = rxn.dual_level_path()
    assert ll.calls == {}
    assert hl.calls == {}
    spline = TensionSpline(dual.nodes_z, dual.nodes_dv)
    z = mapped_coordinate(path.s, dual.s0, dual.L)
    np.testing.assert_allclose(
        path.energies - rxn.compute_mep().energies, spline(z), rtol=0, atol=1e-12
    )


def test_reuse_of_a_single_level_store():
    store = MemoryStore()
    quiet_rates(reaction(CallCounter(LEPSEngine()), store=store), 300, theory="cvt")
    ll = CallCounter(LEPSEngine())
    quiet_rates(reaction(ll, hl_engine(), store=store), 300, theory="cvt")
    assert ll.calls == {}


# --- Dual-level details in RateResult -----------------------------------------


def test_both_barriers():
    result = reaction(high_level=hl_engine()).rates(300)
    dual = result.dual_level
    assert result.barrier_kcal == dual.barrier_hl_kcal
    assert dual.barrier_ll_kcal == pytest.approx(reaction().rates(300).barrier_kcal)
    assert dual.ll_level == LEPSEngine().level.key()
    assert dual.hl_level == LEPSEngine(k=HL_K).level.key()
    assert len(dual.ll_reactants) == len(dual.hl_reactants) == 2
    assert dual.nodes_s is None


def test_ispe_nodes():
    result = quiet_rates(reaction(high_level=hl_engine()), 300, theory="cvt")
    dual = result.dual_level
    assert dual.nodes_z.size == 9
    assert dual.nodes_z[0] == -1.0
    assert dual.nodes_z[-1] == 1.0
    assert np.all(np.diff(dual.nodes_z) > 0)
    assert dual.s0 is not None
    assert dual.L > 0
    single = quiet_rates(reaction(), 300, theory="cvt")
    assert result.table().splitlines()[0] == single.table().splitlines()[0]


# --- Conventional TST at the corrected maximum --------------------------------

SHIFTED = "maximum of the corrected V_MEP"


class TiltedLEPS(LEPSEngine):
    """LEPS plus ``tilt * tanh(r12 - r23)`` for three atoms in a line.

    With a negative tilt the correction falls from the reactant side to the
    product side. Atoms and diatomics keep their LEPS energies.
    """

    def __init__(self, tilt):
        super().__init__()
        self._tilt = tilt
        self._level = replace(self.level, options=(("tilt", tilt),))

    def _surface(self, mol):
        energy, gradient = super()._surface(mol)
        if mol.n_atoms == 3:
            x = mol.coords
            d = np.linalg.norm(x[0] - x[1]) - np.linalg.norm(x[1] - x[2])
            energy += self._tilt * np.tanh(d)
        return energy, gradient


def caught_rates(rxn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = rxn.rates(*args, **kwargs)
    return result, [str(w.message) for w in caught if SHIFTED in str(w.message)]


def expected_k_tst(rxn, path, s):
    """k^GT(T, s) from a cubic spline of ln k^GT through the path points."""
    h2, h, ts, *_ = hl_points(rxn)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cvt = cvt_rate([h2, h], path, T, ts.imag_threshold)
    return np.exp(CubicSpline(cvt.s, cvt.ln_k_gt, axis=1)(s))


def test_tst_at_the_corrected_maximum():
    rxn = reaction(high_level=TiltedLEPS(-0.004))
    result, shifted = caught_rates(rxn, T, tunneling="zct")
    path = rxn.dual_level_path()
    s_max, v_max = corrected_maximum(path)
    assert s_max < -0.05
    dual = result.dual_level
    assert dual.s_tst == s_max
    assert dual.v_max_kcal == v_max * HARTREE_TO_KCAL_PER_MOL
    np.testing.assert_allclose(
        result.k_tst, expected_k_tst(rxn, path, s_max), rtol=1e-8
    )
    np.testing.assert_allclose(result.k, result.k_tst * result.kappa, rtol=1e-14)
    pt = result.path_tunneling
    v_at = CubicSpline(pt.s, pt.v_ag)(s_max)
    cag = np.exp(-(pt.v_max - v_at) / (BOLTZMANN_AU * T))
    np.testing.assert_allclose(pt.kappa_cag, cag, rtol=1e-10)
    assert len(shifted) == 1
    assert f"{s_max:+.4f}" in shifted[0]
    assert "variational theory" in shifted[0]


def test_interpolated_tst_rate_equals_the_rate_at_a_path_point():
    rxn = reaction(high_level=TiltedLEPS(-0.004))
    path = rxn.dual_level_path()
    s_max, _ = corrected_maximum(path)
    points = rxn._dual_level_points()
    reactants, threshold = points.reactants, points.ts.imag_threshold
    # Take the point next to s_max out, then interpolate to where it was.
    i = int(np.argmin(np.abs(path.s - s_max)))
    at = float(path.s[i])
    keep = np.arange(path.s.size) != i
    between = generalized_rate_at(reactants, thinned(path, keep), T, at, threshold)
    on_point = generalized_rate_at(reactants, path, T, at, threshold)
    assert between is not None
    assert on_point is not None
    np.testing.assert_allclose(between, on_point, rtol=1e-4)


def test_variational_theory_reports_the_shifted_tst_rate():
    rxn = reaction(high_level=TiltedLEPS(-0.004))
    result, shifted = caught_rates(rxn, T, theory="cvt", tunneling="sct")
    path = rxn.dual_level_path()
    s_max = result.dual_level.s_tst
    assert s_max < -0.05
    np.testing.assert_allclose(
        result.k_tst, expected_k_tst(rxn, path, s_max), rtol=1e-8
    )
    assert np.all(result.cvt.k <= result.k_tst * (1 + 1e-6))
    assert len(shifted) == 1


def test_maximum_at_the_saddle_point_keeps_conventional_tst():
    rxn = reaction(high_level=hl_engine())
    result, shifted = caught_rates(rxn, T, tunneling="zct")
    h2, h, ts, *_ = hl_points(rxn)
    np.testing.assert_array_equal(result.k_tst, tst_rate([h2, h], ts, T).k)
    assert result.dual_level.s_tst == 0.0
    assert result.dual_level.v_max_kcal is not None
    assert shifted == []


def test_no_path_has_no_corrected_maximum():
    result, shifted = caught_rates(
        reaction(high_level=TiltedLEPS(-0.004)), T, tunneling="eckart"
    )
    assert result.dual_level.s_tst == 0.0
    assert result.dual_level.v_max_kcal is None
    assert shifted == []


def test_maximum_outside_the_usable_points_stays_at_the_saddle_point(monkeypatch):
    monkeypatch.setattr(
        "pyvtst.reaction.generalized_rate_at", lambda *args, **kwargs: None
    )
    rxn = reaction(high_level=TiltedLEPS(-0.004))
    result, shifted = caught_rates(rxn, T, tunneling="zct")
    points = rxn._dual_level_points()
    expected = tst_rate(points.reactants, points.ts, T).k
    np.testing.assert_array_equal(result.k_tst, expected)
    assert result.dual_level.s_tst == 0.0
    assert "stays at the transition state" in shifted[0]


def test_rate_outside_the_path_is_none():
    rxn = reaction(high_level=hl_engine())
    path = rxn.dual_level_path()
    h2, h, ts, *_ = hl_points(rxn)
    assert generalized_rate_at([h2, h], path, T, 9.0, ts.imag_threshold) is None


# --- Electronic levels --------------------------------------------------------


@pytest.mark.parametrize("theory", ["tst", "cvt"])
def test_high_level_with_levels(theory):
    levels = [(2, -70.0), (2, 70.0)]
    plain = reaction(high_level=hl_engine())
    h2, h, ts = species()
    split = Reaction(
        [h2, h.replace(electronic_levels=levels)],
        ts,
        LEPSEngine(),
        products=[h, h2],
        optimizer=exact_optimizer(),
        store=MemoryStore(),
        high_level=hl_engine(),
    )
    a = quiet_rates(plain, T, theory=theory).dual_level
    b = quiet_rates(split, T, theory=theory).dual_level
    shift = 70.0 * CM1_TO_HARTREE * HARTREE_TO_KCAL_PER_MOL
    assert b.barrier_ll_kcal - a.barrier_ll_kcal == pytest.approx(shift, rel=1e-9)
    assert b.barrier_hl_kcal - a.barrier_hl_kcal == pytest.approx(shift, rel=1e-9)
    if theory == "cvt":
        for name in ("nodes_s", "nodes_dv"):
            np.testing.assert_array_equal(
                getattr(b.correction, name), getattr(a.correction, name)
            )
        assert b.correction.s0 == a.correction.s0
        assert b.correction.length == a.correction.length
