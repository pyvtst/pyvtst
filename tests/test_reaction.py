import warnings
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from pyvtst import (
    ArrheniusFit,
    Molecule,
    RateResult,
    Reaction,
    ReactionPath,
    fit_arrhenius,
)
from pyvtst.core.mep import generalized_zpe
from pyvtst.core.partition import thermo
from pyvtst.core.rates import tst_rate, zpe_energy
from pyvtst.core.stationary import StationaryPointError
from pyvtst.core.tunneling import eckart, wigner
from pyvtst.core.units import BOLTZMANN_AU, HARTREE_TO_KCAL_PER_MOL
from pyvtst.core.vib import curvilinear_generalized_modes, generalized_normal_modes
from pyvtst.engines import CachedEngine
from pyvtst.optimizers import GeometricOptimizer
from pyvtst.ports import ConvergenceError, Engine, OptimizationResult
from pyvtst.reaction import THEORIES, TUNNELING
from pyvtst.stores import MemoryStore
from tests.fakes.leps import R0, LEPSEngine, collinear_h3, saddle_distance


class CountingEngine(Engine):
    """The LEPS engine, counting its runs.

    Runs are counted under ``"compute"``, and those with a Hessian also under
    ``"hessian"``. With ``fail_after``, runs beyond that many raise, like a
    crash.
    """

    def __init__(self, fail_after=None):
        self.inner = LEPSEngine()
        self.calls: Counter[str] = Counter()
        self.computed_coords: list[np.ndarray] = []
        self.fail_after = fail_after

    @property
    def level(self):
        return self.inner.level

    def compute(self, mol, *, derivatives):
        if self.fail_after is not None and self.calls["compute"] >= self.fail_after:
            raise RuntimeError("engine crashed")
        self.calls["compute"] += 1
        self.calls["hessian"] += derivatives == "hessian"
        self.computed_coords.append(np.array(mol.coords))
        return self.inner.compute(mol, derivatives=derivatives)


class CountingOptimizer:
    """Wraps another optimizer and records the molecules it was asked to optimize."""

    def __init__(self, inner):
        self.inner = inner
        self.calls: list[tuple[str, Molecule]] = []

    def key(self):
        return self.inner.key()

    def minimize(self, mol, engine):
        self.calls.append(("minimize", mol))
        return self.inner.minimize(mol, engine)

    def saddle(self, mol, engine):
        self.calls.append(("saddle", mol))
        return self.inner.saddle(mol, engine)


class FixedOptimizer:
    """Returns fixed coordinates (or the input, for None) without optimizing."""

    def __init__(self, saddle=None, minimum=None, error=None):
        self.coords = {"saddle": saddle, "minimum": minimum}
        self.error = error

    def key(self):
        return "fixed"

    def minimize(self, mol, engine):
        return self._result(mol, engine, "minimum")

    def saddle(self, mol, engine):
        return self._result(mol, engine, "saddle")

    def _result(self, mol, engine, kind):
        if self.error is not None:
            raise self.error
        coords = self.coords[kind]
        out = mol if coords is None else mol.replace(coords=coords)
        return OptimizationResult(out, engine.energy(out), 0)


@pytest.fixture
def geometric_optimizer():
    pytest.importorskip("geometric")
    return CountingOptimizer(GeometricOptimizer())


@pytest.fixture
def engine():
    return CountingEngine()


@pytest.fixture
def rxn(engine, h2_stretched, h_atom, h3_ts_guess, geometric_optimizer):
    return Reaction(
        [h2_stretched, h_atom], h3_ts_guess, engine, optimizer=geometric_optimizer
    )


def ch4():
    c = 1.19
    return Molecule(
        ["C", "H", "H", "H", "H"],
        [[0.0, 0.0, 0.0], [c, c, c], [-c, -c, c], [-c, c, -c], [c, -c, -c]],
        units="bohr",
    )


# Construction


def test_valid_reaction_makes_no_engine_calls(
    engine, h2_stretched, h_atom, h3_ts_guess
):
    rxn = Reaction([h2_stretched, h_atom], h3_ts_guess, engine)
    assert sum(engine.calls.values()) == 0
    assert isinstance(rxn.engine, CachedEngine)
    assert isinstance(rxn.store, MemoryStore)


def test_single_reactant_molecule_is_accepted(engine, h2_stretched):
    rxn = Reaction(h2_stretched, h2_stretched, engine, optimizer=FixedOptimizer())
    assert rxn.reactants == (h2_stretched,)


def test_element_mismatch(engine, h_atom, h3_ts_guess):
    with pytest.raises(ValueError, match=r"reactants CH5, transition state H3"):
        Reaction([ch4(), h_atom], h3_ts_guess, engine)


def test_product_element_mismatch(engine, h2_stretched, h_atom, h3_ts_guess):
    with pytest.raises(ValueError, match="products H2"):
        Reaction([h2_stretched, h_atom], h3_ts_guess, engine, products=[h2_stretched])


def test_charge_mismatch(engine, h2_stretched, h_atom, h3_ts_guess):
    anion = h3_ts_guess.replace(charge=-1, mult=1)
    with pytest.raises(
        ValueError, match=r"charge differs: reactants 0, transition state -1"
    ):
        Reaction([h2_stretched, h_atom], anion, engine)


@pytest.mark.parametrize("n", [0, 3])
def test_reactant_count(engine, h_atom, h3_ts_guess, n):
    with pytest.raises(ValueError, match="one or two"):
        Reaction([h_atom] * n, h3_ts_guess, engine)


def test_empty_products_are_rejected(engine, h2_stretched, h_atom, h3_ts_guess):
    with pytest.raises(ValueError, match="products"):
        Reaction([h2_stretched, h_atom], h3_ts_guess, engine, products=[])


def test_spin_mismatch_warns(engine, h2_stretched, h_atom, h3_ts_guess):
    quartet = h3_ts_guess.replace(mult=4)
    with pytest.warns(
        UserWarning, match="multiplicities 2, but the transition state has 4"
    ):
        Reaction([h2_stretched, h_atom], quartet, engine)


def test_matching_spin_does_not_warn(engine, h2_stretched, h_atom, h3_ts_guess):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Reaction(
            [h2_stretched, h_atom], h3_ts_guess, engine, products=[h_atom, h2_stretched]
        )


def test_already_cached_engine_is_not_wrapped_again(
    engine, h2_stretched, h_atom, h3_ts_guess, geometric_optimizer
):
    store = MemoryStore()
    cached = CachedEngine(engine, store)
    rxn = Reaction(
        [h2_stretched, h_atom],
        h3_ts_guess,
        cached,
        optimizer=geometric_optimizer,
        store=store,
    )
    assert rxn.engine is cached
    rxn.optimize()

    engine_keys = [
        k
        for k in list(store.keys())
        if k.split("/")[0] in ("energy", "gradient", "hessian")
    ]
    assert engine_keys
    records = [store.get(k) for k in engine_keys]
    ids = {r["engine"] for r in records if r is not None}
    assert ids == {"tests.test_reaction.CountingEngine"}
    assert list(store.keys("opt/"))


# Optimization


def test_h_plus_h2_on_the_analytic_surface(rxn):
    points = rxn.optimize()
    ts = points.ts
    assert ts.is_linear
    assert ts.n_imaginary == 1
    assert ts.kind == "saddle"
    h2 = points.reactants[0]
    assert h2.frequencies.shape == (1,)
    assert h2.frequencies[0] > 0
    assert np.linalg.norm(
        h2.molecule.coords[0] - h2.molecule.coords[1]
    ) == pytest.approx(R0, abs=1e-3)
    assert points.products is None


def test_single_atoms_are_not_optimized(rxn, geometric_optimizer, h_atom):
    points = rxn.optimize()
    assert all(mol.n_atoms > 1 for _, mol in geometric_optimizer.calls)
    atom = points.reactants[1]
    assert atom.molecule == h_atom
    assert atom.energy == 0.0
    assert atom.frequencies.shape == (0,)


def test_guess_converges_to_a_minimum(engine, h2_stretched, h_atom, h3_ts_guess):
    separated = [[0.0, 0.0, 0.0], [R0, 0.0, 0.0], [R0 + 9.0, 0.0, 0.0]]
    rxn = Reaction(
        [h2_stretched, h_atom],
        h3_ts_guess,
        engine,
        optimizer=FixedOptimizer(saddle=separated),
    )
    with (
        warnings.catch_warnings(action="ignore"),  # near-zero modes of the far H
        pytest.raises(
            StationaryPointError,
            match="transition state 'H3' has 0 imaginary frequencies, expected 1",
        ),
    ):
        rxn.optimize()


def test_saddle_as_reactant_is_rejected(engine, h3_ts_guess, rxn):
    ts = rxn.optimize().ts
    saddle_opt = FixedOptimizer(minimum=ts.molecule.coords)
    bad = Reaction(h3_ts_guess, h3_ts_guess, engine, optimizer=saddle_opt)
    with pytest.raises(StationaryPointError, match=r"reactant 1 'H3' has 1 imaginary"):
        bad.optimize()


def test_convergence_error_names_the_species(engine, h2_stretched, h_atom, h3_ts_guess):
    last = h3_ts_guess.replace(coords=h3_ts_guess.coords * 1.01)
    rxn = Reaction(
        [h2_stretched, h_atom],
        h3_ts_guess,
        engine,
        optimizer=FixedOptimizer(error=ConvergenceError("no luck", last)),
    )
    with pytest.raises(ConvergenceError, match="reactant 1 'H2': no luck") as info:
        rxn.optimize()
    assert info.value.last_molecule is last


def test_second_call_is_free(rxn, engine, geometric_optimizer):
    first = rxn.optimize()
    calls, n_opt = sum(engine.calls.values()), len(geometric_optimizer.calls)
    second = rxn.optimize()
    assert sum(engine.calls.values()) == calls
    assert len(geometric_optimizer.calls) == n_opt
    assert second == first


def test_new_reaction_on_same_store_reuses_optimizations(
    engine, h2_stretched, h_atom, h3_ts_guess, geometric_optimizer
):
    store = MemoryStore()
    first = Reaction(
        [h2_stretched, h_atom],
        h3_ts_guess,
        engine,
        optimizer=geometric_optimizer,
        store=store,
    ).optimize()
    fresh = CountingEngine()
    opt = CountingOptimizer(geometric_optimizer.inner)
    second = Reaction(
        [h2_stretched, h_atom], h3_ts_guess, fresh, optimizer=opt, store=store
    ).optimize()
    assert sum(fresh.calls.values()) == 0
    assert opt.calls == []
    assert second == first


def test_damaged_optimization_record_is_recomputed(
    engine, h2_stretched, h_atom, h3_ts_guess, geometric_optimizer
):
    store = MemoryStore()
    rxn = Reaction(
        [h2_stretched, h_atom],
        h3_ts_guess,
        engine,
        optimizer=geometric_optimizer,
        store=store,
    )
    first = rxn.optimize()
    for key in store.keys("opt/"):
        store.put(key, {"coords": np.zeros((7, 3)), "energy": 0.0})
    opt = CountingOptimizer(geometric_optimizer.inner)
    again = Reaction(
        [h2_stretched, h_atom], h3_ts_guess, engine, optimizer=opt, store=store
    ).optimize()
    assert len(opt.calls) == 2
    np.testing.assert_allclose(again.ts.frequencies, first.ts.frequencies)


# Rates


def test_auto_run_prerequisites(rxn):
    result = rxn.rates([300, 1000])
    assert isinstance(result, RateResult)
    assert result.T.shape == (2,)
    assert result.units == "cm^3 molecule^-1 s^-1"
    assert np.all(np.isfinite(result.k) & (result.k > 0))
    np.testing.assert_array_equal(result.kappa, 1.0)
    assert result.theory == "tst"
    assert result.tunneling is None
    assert 0 < result.barrier_kcal < 10


def test_scalar_temperature(rxn):
    result = rxn.rates(500)
    for a in (result.T, result.k, result.kappa, result.k_tst):
        assert a.shape == (1,)


def test_rates_over_a_wide_range_and_second_call_is_free(rxn, engine):
    t = np.linspace(200.0, 2000.0, 10)
    first = rxn.rates(t, tunneling="eckart")
    calls = sum(engine.calls.values())
    second = rxn.rates(t, tunneling="eckart")
    assert sum(engine.calls.values()) == calls
    np.testing.assert_array_equal(second.k, first.k)
    assert np.all(np.isfinite(first.k) & (first.k > 0))


def test_unknown_theory(engine, h2_stretched, h_atom, h3_ts_guess):
    rxn = Reaction([h2_stretched, h_atom], h3_ts_guess, engine)
    with pytest.raises(ValueError, match="'tst', 'cvt', 'icvt' or 'muvt'"):
        rxn.rates(300, theory="us")


def test_unknown_tunneling_method(engine, h2_stretched, h_atom, h3_ts_guess):
    rxn = Reaction([h2_stretched, h_atom], h3_ts_guess, engine)
    with pytest.raises(ValueError, match="None, 'wigner', 'eckart', 'zct' or 'sct'"):
        rxn.rates(300, tunneling="lct")
    assert sum(engine.calls.values()) == 0


def test_invalid_temperature(engine, h2_stretched, h_atom, h3_ts_guess):
    rxn = Reaction([h2_stretched, h_atom], h3_ts_guess, engine)
    with pytest.raises(ValueError, match="-5"):
        rxn.rates([300, -5])
    assert sum(engine.calls.values()) == 0


def test_eckart_is_symmetric_without_products(rxn):
    t = np.array([300.0, 600.0])
    result = rxn.rates(t, tunneling="eckart")
    points = rxn.optimize()
    nu = points.ts.imaginary_frequency
    assert nu is not None
    v1 = result.barrier_kcal
    assert v1 > 0
    barrier = zpe_energy(points.ts) - sum(zpe_energy(r) for r in points.reactants)
    np.testing.assert_array_equal(result.kappa, eckart(barrier, barrier, nu, t))


def test_eckart_uses_products(
    engine, h2_stretched, h_atom, h3_ts_guess, geometric_optimizer
):
    h2_product = h2_stretched.replace(coords=h2_stretched.coords * 0.9)
    rxn = Reaction(
        [h2_stretched, h_atom],
        h3_ts_guess,
        engine,
        products=[h_atom, h2_product],
        optimizer=geometric_optimizer,
    )
    t = np.array([300.0, 600.0])
    result = rxn.rates(t, tunneling="eckart")
    points = rxn.optimize()
    assert points.products is not None
    ts_level = zpe_energy(points.ts)
    v1 = ts_level - sum(zpe_energy(r) for r in points.reactants)
    v2 = ts_level - sum(zpe_energy(p) for p in points.products)
    nu = points.ts.imaginary_frequency
    assert nu is not None
    np.testing.assert_array_equal(result.kappa, eckart(v1, v2, nu, t))


# RateResult


def test_arrays_are_consistent(rxn):
    result = rxn.rates([300.0, 500.0, 1000.0], tunneling="wigner")
    np.testing.assert_array_equal(result.k, result.k_tst * result.kappa)
    assert np.all(result.kappa > 1)
    assert result.tunneling == "wigner"
    with pytest.raises(ValueError, match="read-only"):
        result.k[0] = 1.0


def test_table_output(rxn):
    result = rxn.rates([300.0, 500.0, 1000.0])
    lines = result.table().splitlines()
    assert len(lines) == 4
    assert "cm^3 molecule^-1 s^-1" in lines[0]
    assert lines[1].split()[0] == "300.00"


def test_fit_arrhenius_carries_units(rxn):
    result = rxn.rates([300.0, 500.0, 700.0, 1000.0, 1500.0])
    fit = result.fit_arrhenius()
    assert isinstance(fit, ArrheniusFit)
    assert fit.model == "modified"
    assert fit.units == "cm^3 molecule^-1 s^-1"
    assert fit.units in str(fit)


def test_fit_arrhenius_matches_direct_fit(rxn):
    result = rxn.rates([300.0, 400.0, 500.0, 700.0, 1000.0, 1500.0], tunneling="eckart")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = result.fit_arrhenius("modified")
        direct = fit_arrhenius(result.T, result.k, "modified")
    assert (fit.A, fit.n, fit.Ea_kcal) == (direct.A, direct.n, direct.Ea_kcal)


def test_fit_arrhenius_warning_points_at_the_caller():
    result = RateResult(
        T=np.array([200.0, 400.0, 600.0, 800.0]),
        k=np.array([1.0, 50.0, 2.0, 70.0]),
        k_tst=np.ones(4),
        kappa=np.ones(4),
        theory="tst",
        tunneling=None,
        units="s^-1",
        barrier_kcal=0.0,
    )
    with pytest.warns(UserWarning, match="'arrhenius'") as record:
        result.fit_arrhenius("arrhenius")
    assert record[0].filename == __file__


def test_fit_arrhenius_too_few_temperatures(rxn):
    with pytest.raises(ValueError, match="at least 3 distinct temperatures, got 2"):
        rxn.rates([300.0, 500.0]).fit_arrhenius()


def test_result_is_immutable(rxn):
    result = rxn.rates(300.0)
    with pytest.raises(AttributeError):
        result.theory = "cvt"


# Persistent store


@pytest.fixture
def hdf5_path(tmp_path):
    pytest.importorskip("h5py")
    return tmp_path / "rxn.h5"


def test_path_creates_a_persistent_store(
    hdf5_path, engine, h2_stretched, h_atom, h3_ts_guess, geometric_optimizer
):
    rxn = Reaction(
        [h2_stretched, h_atom],
        h3_ts_guess,
        engine,
        optimizer=geometric_optimizer,
        store=hdf5_path,
    )
    rxn.rates([300.0, 1000.0])
    assert hdf5_path.exists()


def test_persistent_store_makes_reruns_free(
    hdf5_path, h2_stretched, h_atom, h3_ts_guess, geometric_optimizer
):
    def run():
        engine = CountingEngine()
        opt = CountingOptimizer(geometric_optimizer.inner)
        rxn = Reaction(
            [h2_stretched, h_atom],
            h3_ts_guess,
            engine,
            optimizer=opt,
            store=str(hdf5_path),
        )
        return rxn.rates([300.0, 1000.0], tunneling="eckart"), engine, opt

    first, engine1, _ = run()
    assert sum(engine1.calls.values()) > 0
    second, engine2, opt2 = run()
    assert sum(engine2.calls.values()) == 0
    assert opt2.calls == []
    np.testing.assert_array_equal(second.k, first.k)


# Minimum-energy path

D_MASS = 2.014101778  # amu


def exact_optimizer():
    """Returns the exact LEPS saddle point and H2 minimum without optimizing."""
    r = saddle_distance()
    return CountingOptimizer(
        FixedOptimizer(
            saddle=[[-r, 0.0, 0.0], [0.0, 0.0, 0.0], [r, 0.0, 0.0]],
            minimum=[[0.0, 0.0, 0.0], [R0, 0.0, 0.0]],
        )
    )


# Engine runs before mep_reaction's path starts: the energy and Hessian of H2,
# the energy of H, and the energy and Hessian of the transition state.
PRE_PATH_RUNS = 5
# A new path first computes the Hessians on the two sides of the saddle point.
SIDE_RUNS = 2


def mep_reaction(
    engine,
    store=None,
    masses=(None, None, None),
    freq_scale=1.0,
    isomers=(1, 1, 1),
    **kwargs,
):
    """H2 + H on LEPS with exact stationary points; masses and isomers per role.

    Other keyword arguments go to :class:`Reaction`."""
    h2_masses, h_masses, ts_masses = masses
    h2_isomers, h_isomers, ts_isomers = isomers
    h2 = Molecule(
        ["H", "H"],
        [[0.0, 0.0, 0.0], [1.8, 0.0, 0.0]],
        masses=h2_masses,
        optical_isomers=h2_isomers,
        units="bohr",
    )
    h = Molecule(
        ["H"],
        [[0.0, 0.0, 0.0]],
        mult=2,
        masses=h_masses,
        optical_isomers=h_isomers,
        units="bohr",
    )
    ts = collinear_h3(1.6, 1.9, masses=ts_masses).replace(optical_isomers=ts_isomers)
    return Reaction(
        [h2, h],
        ts,
        engine,
        optimizer=exact_optimizer(),
        store=store,
        freq_scale=freq_scale,
        **kwargs,
    )


@pytest.fixture(scope="module")
def lqa_path():
    return mep_reaction(LEPSEngine()).compute_mep()


def mass_scaled(path):
    return np.array(
        [np.repeat(np.sqrt(m.masses), 3) * m.coords.ravel() for m in path.molecules]
    )


def test_auto_run_prerequisites_for_the_path(rxn, geometric_optimizer):
    path = rxn.compute_mep()
    assert geometric_optimizer.calls
    assert isinstance(path, ReactionPath)
    assert path.s[0] == pytest.approx(-0.5)
    assert path.s[-1] == pytest.approx(0.5)


def test_requested_limits():
    path = mep_reaction(LEPSEngine()).compute_mep(s_min=-0.4, s_max=0.4)
    assert path.s[0] == pytest.approx(-0.4, abs=1e-12)
    assert path.s[-1] == pytest.approx(0.4, abs=1e-12)
    assert (path.stop_reactant, path.stop_product) == ("s_limit", "s_limit")
    assert len(path) == 81


def test_first_points_straddle_the_saddle(lqa_path):
    i = lqa_path.ts_index
    assert lqa_path.energies[i - 1] < lqa_path.energies[i]
    assert lqa_path.energies[i + 1] < lqa_path.energies[i]


def test_energy_decreases_away_from_the_saddle(lqa_path):
    i = lqa_path.ts_index
    assert np.all(np.diff(lqa_path.energies[: i + 1]) > 0)
    assert np.all(np.diff(lqa_path.energies[i:]) < 0)


def test_points_are_evenly_spaced_in_arc_length(lqa_path):
    np.testing.assert_allclose(
        lqa_path.s / 0.01, np.round(lqa_path.s / 0.01), rtol=0, atol=1e-10
    )
    steps = np.linalg.norm(np.diff(mass_scaled(lqa_path), axis=0), axis=1)
    np.testing.assert_allclose(steps, 0.01, rtol=0, atol=1e-4)


def test_mode_count_along_a_collinear_path(lqa_path):
    assert all(f is not None and f.shape == (3,) for f in lqa_path.frequencies)
    assert np.all(np.isfinite(lqa_path.zpe))


def test_saddle_point_entry(lqa_path):
    rxn = mep_reaction(LEPSEngine())
    points = rxn.optimize()
    barrier = tst_rate(points.reactants, points.ts, [300.0]).barrier_zpe
    assert lqa_path.s[lqa_path.ts_index] == 0.0
    assert lqa_path.v_ag[lqa_path.ts_index] == pytest.approx(barrier, abs=1e-10)
    assert lqa_path.v_mep[lqa_path.ts_index] == pytest.approx(
        points.ts.energy - sum(r.energy for r in points.reactants), abs=1e-14
    )


def test_path_metadata(lqa_path):
    assert lqa_path.method == "lqa"
    assert lqa_path.ds == 0.01
    assert lqa_path.oriented
    assert lqa_path.gradients.shape == (101, 3, 3)
    assert lqa_path.molecules[lqa_path.ts_index].coords[2, 0] == pytest.approx(
        saddle_distance()
    )


# Argument validation


@pytest.mark.parametrize(
    "kwargs",
    [
        {"s_max": -0.2},
        {"s_min": 0.1},
        {"s_min": float("nan")},
        {"s_max": "0.5"},
        {"ds": 0.0},
        {"ds": 0.2},
        {"method": "euler", "hessian_every": 0},
        {"method": "euler", "hessian_every": 2.5},
        {"method": "euler", "hessian_every": True},
    ],
)
def test_invalid_arguments_fail_fast(kwargs):
    engine = CountingEngine()
    rxn = mep_reaction(engine)
    with pytest.raises(ValueError, match=list(kwargs)[-1]):
        rxn.compute_mep(**kwargs)
    assert sum(engine.calls.values()) == 0
    assert rxn.optimizer.calls == []


def test_unknown_method():
    engine = CountingEngine()
    rxn = mep_reaction(engine)
    with pytest.raises(ValueError, match="'lqa' or 'euler'"):
        rxn.compute_mep(method="rk4")
    assert sum(engine.calls.values()) == 0
    assert rxn.optimizer.calls == []


def test_lqa_with_sparse_hessians():
    engine = CountingEngine()
    with pytest.raises(ValueError, match="LQA needs a Hessian at every point"):
        mep_reaction(engine).compute_mep(hessian_every=5)
    assert sum(engine.calls.values()) == 0


def test_euler_defaults():
    path = mep_reaction(LEPSEngine()).compute_mep(-0.03, 0.03, method="euler")
    assert path.ds == 0.001
    np.testing.assert_array_equal(
        np.flatnonzero(path.has_frequencies), [0, 10, 20, 30, 40, 50, 60]
    )


# Variational TST


def test_cvt_runs_the_path_when_needed():
    engine = CountingEngine()
    rxn = mep_reaction(engine)
    result = rxn.rates([300.0, 1000.0], theory="cvt")
    assert engine.calls["hessian"] > 3
    assert result.theory == "cvt"
    assert result.cvt is not None
    assert result.cvt.s[0] == pytest.approx(-0.5)
    assert result.cvt.s[-1] == pytest.approx(0.5)
    assert np.all(result.cvt.k <= result.k_tst)


def test_cvt_reuses_the_stored_path():
    store = MemoryStore()
    mep_reaction(CountingEngine(), store).compute_mep()
    engine = CountingEngine()
    mep_reaction(engine, store).rates(300.0, theory="cvt")
    assert sum(engine.calls.values()) == 0


def test_cvt_on_a_given_path():
    rxn = mep_reaction(LEPSEngine())
    p = rxn.compute_mep(s_min=-1.0, s_max=1.0, coordinates="cartesian")
    result = rxn.rates(300.0, theory="cvt", path=p)
    assert result.cvt is not None
    np.testing.assert_array_equal(result.cvt.s, p.s[p.has_frequencies])
    assert result.cvt.s[0] < -0.5
    assert result.cvt.s[-1] > 0.5


@pytest.mark.filterwarnings("ignore:the transition state's atoms do not match")
def test_path_from_another_reaction():
    other = mep_reaction(LEPSEngine(), masses=(None, None, [D_MASS, 1.008, 1.008]))
    p = other.compute_mep(s_min=-0.1, s_max=0.1)
    rxn = mep_reaction(LEPSEngine())
    with pytest.raises(ValueError, match="does not belong to this reaction"):
        rxn.rates(300.0, theory="cvt", path=p)


@pytest.mark.parametrize("tunneling", [None, "wigner", "eckart"])
def test_path_without_a_path_based_calculation(lqa_path, tunneling):
    engine = CountingEngine()
    rxn = mep_reaction(engine)
    with pytest.raises(
        ValueError, match='only with theory "cvt", "icvt" or "muvt" or tunneling "zct"'
    ):
        rxn.rates(300.0, tunneling=tunneling, path=lqa_path)
    assert sum(engine.calls.values()) == 0
    assert not rxn.optimizer.calls


def test_path_must_be_a_reaction_path():
    rxn = mep_reaction(CountingEngine())
    with pytest.raises(TypeError, match="ReactionPath"):
        rxn.rates(300.0, theory="cvt", path=[0.0, 0.1])


def test_cvt_arrays_are_consistent():
    rxn = mep_reaction(LEPSEngine())
    t = [300.0, 600.0, 1000.0]
    result = rxn.rates(t, theory="cvt", tunneling="eckart")
    tst = rxn.rates(t, tunneling="eckart")
    assert result.cvt is not None
    assert tst.cvt is None
    np.testing.assert_array_equal(result.k, result.cvt.k * result.kappa)
    np.testing.assert_array_equal(result.k_tst, tst.k_tst)
    np.testing.assert_array_equal(result.kappa, tst.kappa)
    assert result.units == tst.units == result.cvt.units


def test_cvt_table_output():
    result = mep_reaction(LEPSEngine()).rates([300.0, 500.0, 1000.0], theory="cvt")
    lines = result.table().splitlines()
    assert len(lines) == 4
    assert "s*" in lines[0]
    assert "k_CVT" in lines[0]
    assert "cm^3 molecule^-1 s^-1" in lines[0]
    assert len(lines[1].split()) == 6


# ICVT and µVT


@pytest.fixture(scope="module")
def variational_results():
    rxn = mep_reaction(LEPSEngine())
    t = [300.0, 1000.0]
    with warnings.catch_warnings():
        # The default ±0.5 bohr path is too short for the µVT high-energy tail.
        warnings.filterwarnings("ignore", "muVT. at T")
        return {theory: rxn.rates(t, theory=theory) for theory in THEORIES}


# Equal rates can differ in the last digits, and the difference depends on the platform.
ROUNDING = 1.0 + 1e-12


def test_icvt_and_muvt(variational_results):
    cvt, icvt, muvt = (variational_results[t] for t in ("cvt", "icvt", "muvt"))
    assert np.all(icvt.k <= cvt.k * ROUNDING)
    assert np.all(muvt.k <= cvt.k * ROUNDING)
    assert np.all(muvt.k <= icvt.k * ROUNDING)


def test_ordering_of_the_variational_theories(variational_results):
    tst, cvt, icvt, muvt = (variational_results[t] for t in THEORIES)
    assert np.all(muvt.k <= icvt.k * ROUNDING)
    assert np.all(icvt.k <= cvt.k * ROUNDING)
    assert np.all(cvt.k <= tst.k * ROUNDING)


def test_icvt_and_muvt_details(variational_results):
    icvt = variational_results["icvt"]
    muvt = variational_results["muvt"]
    assert icvt.icvt is not None
    assert icvt.cvt is None
    assert icvt.muvt is None
    assert muvt.muvt is not None
    assert muvt.cvt is None
    assert muvt.icvt is None
    np.testing.assert_array_equal(icvt.k, icvt.icvt.k * icvt.kappa)
    np.testing.assert_array_equal(muvt.k, muvt.muvt.k * muvt.kappa)
    np.testing.assert_array_equal(icvt.k_tst, variational_results["tst"].k_tst)


def test_icvt_and_muvt_table_output():
    rxn = mep_reaction(LEPSEngine())
    t = [300.0, 500.0, 1000.0]
    icvt = rxn.rates(t, theory="icvt").table().splitlines()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "muVT. at T")
        muvt = rxn.rates(t, theory="muvt").table().splitlines()
    assert len(icvt) == len(muvt) == 4
    assert "s*" in icvt[0]
    assert "k_ICVT" in icvt[0]
    assert len(icvt[1].split()) == 6
    assert "k_muVT" in muvt[0]
    assert "s*" not in muvt[0]
    assert len(muvt[1].split()) == 5


@pytest.mark.filterwarnings("ignore:muVT. at T")
def test_icvt_and_muvt_reuse_the_stored_path():
    store = MemoryStore()
    mep_reaction(CountingEngine(), store).compute_mep()
    engine = CountingEngine()
    rxn = mep_reaction(engine, store)
    rxn.rates(300.0, theory="icvt")
    rxn.rates(300.0, theory="muvt")
    assert sum(engine.calls.values()) == 0


# Caching and resume


def test_repeated_call_is_free():
    store = MemoryStore()
    first = mep_reaction(CountingEngine(), store).compute_mep()
    engine = CountingEngine()
    second = mep_reaction(engine, store).compute_mep()
    assert sum(engine.calls.values()) == 0
    assert second == first


@pytest.fixture(params=["memory", "hdf5"])
def store_factory(request, tmp_path):
    if request.param == "memory":
        store = MemoryStore()
        return lambda: store
    pytest.importorskip("h5py")
    return lambda: str(tmp_path / "mep.h5")


def test_resume_after_interruption(store_factory):
    # Five runs characterize the species (see PRE_PATH_RUNS); the transition
    # state's Hessian run also gives the gradient the path starts from.
    crashing = CountingEngine(fail_after=PRE_PATH_RUNS + SIDE_RUNS + 15)
    with pytest.raises(RuntimeError, match="crashed"):
        mep_reaction(crashing, store_factory()).compute_mep()
    stored = crashing.computed_coords[PRE_PATH_RUNS + SIDE_RUNS :]

    engine = CountingEngine()
    resumed = mep_reaction(engine, store_factory()).compute_mep()
    for coords in engine.computed_coords:
        assert not any(np.allclose(coords, c, rtol=0, atol=1e-9) for c in stored)
    # Every point but the transition state and the 15 stored ones; the two
    # side Hessians come from the cache.
    assert engine.calls["compute"] == len(resumed) - 1 - 15
    assert resumed == mep_reaction(LEPSEngine()).compute_mep()


def test_extending_the_range():
    store = MemoryStore()
    mep_reaction(CountingEngine(), store).compute_mep(s_min=-0.2, s_max=0.2)
    engine = CountingEngine()
    wide = mep_reaction(engine, store).compute_mep(s_min=-0.4, s_max=0.4)
    new = np.sum(np.abs(wide.s) > 0.2 + 1e-9)
    assert engine.calls["compute"] == new == 40
    assert engine.calls["hessian"] == new
    assert wide == mep_reaction(LEPSEngine()).compute_mep(s_min=-0.4, s_max=0.4)


@pytest.mark.parametrize("jobs", [1, 4])
@pytest.mark.parametrize("method", ["lqa", "euler"])
def test_resumed_and_extended_paths_equal_a_new_path(method, jobs):
    options = {"method": method, "ds": 0.02, "hessian_every": 2}
    if method == "lqa":
        del options["hessian_every"]
    whole = mep_reaction(LEPSEngine(), jobs=jobs).compute_mep(-0.4, 0.4, **options)
    store = MemoryStore()
    mep_reaction(LEPSEngine(), store, jobs=jobs).compute_mep(-0.1, 0.2, **options)
    engine = CountingEngine()
    pinned = CachedEngine(engine, store, engine_id="tests.fakes.leps.LEPSEngine")
    extended = mep_reaction(pinned, store, jobs=jobs).compute_mep(-0.4, 0.4, **options)
    assert extended == whole
    stored = mep_reaction(LEPSEngine(), store).compute_mep(-0.1, 0.2, **options)
    for coords in engine.computed_coords:
        assert not any(np.array_equal(coords, m.coords) for m in stored.molecules)


@pytest.mark.parametrize("masses", [None, D_MASS])
def test_sct_converges_with_the_step_size(masses):
    # The old straight first step and constant Hessian give 8 % and 4 %.
    ts = None if masses is None else [masses, masses, 1.00782503223]
    h2 = None if masses is None else [masses, masses]
    kappa = []
    for ds in (0.02, 0.01):
        rxn = mep_reaction(LEPSEngine(), masses=(h2, None, ts))
        path = rxn.compute_mep(-1.2, 1.2, ds=ds)
        kappa.append(rxn.rates([200.0], tunneling="sct", path=path).kappa[0])
    assert kappa[0] == pytest.approx(kappa[1], rel=0.01)


def test_new_path_costs_two_side_hessians():
    store = MemoryStore()
    engine = CountingEngine()
    rxn = mep_reaction(engine, store)
    rxn.optimize()
    before = engine.calls["compute"], engine.calls["hessian"]
    path = rxn.compute_mep(-0.1, 0.1)
    new_points = len(path) - 1
    assert engine.calls["compute"] - before[0] == new_points + SIDE_RUNS
    assert engine.calls["hessian"] - before[1] == new_points + SIDE_RUNS
    again = CountingEngine()
    assert mep_reaction(again, store).compute_mep(-0.1, 0.1) == path
    assert sum(again.calls.values()) == 0


def test_unconverged_saddle_point_warns(monkeypatch):
    monkeypatch.setattr("pyvtst.core.mep._MAX_SHIFT", -1.0)
    with pytest.warns(UserWarning, match="optimize the saddle point"):
        mep_reaction(LEPSEngine()).compute_mep(-0.1, 0.1)


def test_shrinking_the_range_is_free():
    store = MemoryStore()
    full = mep_reaction(CountingEngine(), store).compute_mep()
    engine = CountingEngine()
    short = mep_reaction(engine, store).compute_mep(s_min=-0.2, s_max=0.1)
    assert sum(engine.calls.values()) == 0
    keep = (full.s >= -0.2 - 1e-9) & (full.s <= 0.1 + 1e-9)
    np.testing.assert_array_equal(short.energies, full.energies[keep])


def test_different_step_size_is_a_different_path():
    store = MemoryStore()
    mep_reaction(CountingEngine(), store).compute_mep(ds=0.01)
    engine = CountingEngine()
    coarse = mep_reaction(engine, store).compute_mep(ds=0.02)
    assert len(coarse) == 51
    assert engine.calls["compute"] == 50
    prefixes = {k.rsplit("/", 2)[0] for k in store.keys("mep/")}
    assert len(prefixes) == 2


def test_another_engine_does_not_reuse_optimizations_or_path_points():
    # Same level of theory, different engine class.
    store = MemoryStore()
    path = mep_reaction(LEPSEngine(), store).compute_mep(-0.1, 0.1)
    engine = CountingEngine()
    rxn = mep_reaction(engine, store)
    other = rxn.compute_mep(-0.1, 0.1)
    assert [kind for kind, _ in rxn.optimizer.calls] == ["minimize", "saddle"]
    # The species are characterized and every point but the transition state
    # is traced again.
    assert engine.calls["compute"] == PRE_PATH_RUNS + SIDE_RUNS + len(other) - 1
    assert len({k.rsplit("/", 2)[0] for k in store.keys("mep/")}) == 2
    assert other == path


def test_pinned_engine_id_shares_the_cache():
    store = MemoryStore()
    mep_reaction(LEPSEngine(), store).compute_mep(-0.1, 0.1)
    engine = CountingEngine()
    pinned = CachedEngine(engine, store, engine_id="tests.fakes.leps.LEPSEngine")
    rxn = mep_reaction(pinned, store)
    rxn.compute_mep(-0.1, 0.1)
    assert sum(engine.calls.values()) == 0
    assert rxn.optimizer.calls == []


class RecordingStore(MemoryStore):
    """A memory store that records the keys written."""

    def __init__(self):
        super().__init__()
        self.written: list[str] = []

    def put(self, key, record):
        self.written.append(key)
        super().put(key, record)


def test_damaged_point_record_is_recomputed_with_its_successors():
    store = RecordingStore()
    first = mep_reaction(CountingEngine(), store).compute_mep()
    minus = sorted(k for k in store.keys("mep/") if "/minus/" in k)
    assert len(minus) == 50
    store.put(minus[9], {"coords": np.zeros((2, 3)), "energy": 0.0})
    store.written.clear()

    again = mep_reaction(CountingEngine(), store).compute_mep()
    assert [k for k in store.written if k.startswith("mep/")] == minus[9:]
    repaired = store.get(minus[9])
    assert repaired is not None
    assert np.shape(repaired["coords"]) == (3, 3)
    assert again == first


# Methods, masses and orientation


def test_methods_agree():
    rxn = mep_reaction(LEPSEngine())
    lqa = rxn.compute_mep(-0.3, 0.3, ds=0.01)
    euler = rxn.compute_mep(-0.3, 0.3, ds=0.0005, method="euler")
    for s in (-0.3, 0.3):
        a = lqa.v_mep[np.argmin(np.abs(lqa.s - s))]
        b = euler.v_mep[np.argmin(np.abs(euler.s - s))]
        assert abs(a - b) * HARTREE_TO_KCAL_PER_MOL < 0.05


def test_euler_hessian_spacing():
    engine = CountingEngine()
    path = mep_reaction(engine).compute_mep(-0.1, 0.1, method="euler", hessian_every=10)
    with_freqs = np.round(path.s[path.has_frequencies] / path.ds).astype(int)
    np.testing.assert_array_equal(with_freqs, np.arange(-100, 101, 10))
    assert all(
        f is None
        for f, h in zip(path.frequencies, path.has_frequencies, strict=True)
        if not h
    )
    assert np.all(np.isnan(path.zpe[~path.has_frequencies]))
    # The two stationary-point Hessians, the two side Hessians and one per
    # tenth point.
    assert engine.calls["hessian"] == 2 + SIDE_RUNS + 20


def test_isotope_substitution_changes_the_path():
    d = [D_MASS] * 3
    h_path = mep_reaction(LEPSEngine()).compute_mep(-0.1, 0.1)
    d_path = mep_reaction(LEPSEngine(), masses=(d[:2], d[:1], d)).compute_mep(-0.1, 0.1)
    assert d_path.energies[-1] > h_path.energies[-1]


def test_asymmetric_isotopic_reaction():
    masses = ([D_MASS, D_MASS], None, [D_MASS, D_MASS, 1.00782503223])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        path = mep_reaction(LEPSEngine(), masses=masses).compute_mep(-0.2, 0.2)
    assert path.oriented

    def dd(mol):
        return abs(np.linalg.norm(mol.coords[0] - mol.coords[1]) - R0)

    assert dd(path.molecules[0]) < dd(path.molecules[-1])


def test_atom_order_mismatch():
    masses = ([D_MASS, D_MASS], None, [1.00782503223, D_MASS, D_MASS])
    rxn = mep_reaction(LEPSEngine(), masses=masses)
    with pytest.warns(UserWarning, match="sign of s is arbitrary"):
        path = rxn.compute_mep(-0.1, 0.1)
    assert not path.oriented
    assert len(path) == 21


def test_side_stopping_early_warns():
    rxn = mep_reaction(LEPSEngine())
    with pytest.warns(UserWarning, match=r"product side stopped at s = \+"):
        path = rxn.compute_mep(-0.2, 30.0, ds=0.1, method="euler", hessian_every=1000)
    assert path.stop_product in ("minimum", "energy_rise")
    assert path.stop_reactant == "s_limit"
    assert path.s[-1] < 30.0


def test_large_imaginary_generalized_frequency_warns(monkeypatch):
    def with_imaginary(mol, hessian, gradient=None, direction=None):
        freqs, modes = generalized_normal_modes(mol, hessian, gradient, direction)
        if gradient is not None:
            freqs = np.array([-200.0, *freqs[1:]])
        return freqs, modes

    monkeypatch.setattr("pyvtst.reaction.generalized_normal_modes", with_imaginary)
    with pytest.warns(UserWarning, match=r"s = -0\.0100 \(\[-200\.0\] cm\^-1\)"):
        path = mep_reaction(LEPSEngine()).compute_mep(
            -0.01, 0.01, coordinates="cartesian"
        )
    assert path.frequencies[0][0] == -200.0
    assert path.zpe[0] == pytest.approx(generalized_zpe(path.frequencies[0][1:]))


# Coordinates of the generalized frequencies

H3_INTERNALS = (("bond", 0, 1), ("bond", 1, 2), ("linear_bend", 0, 1, 2))


def test_default_is_curvilinear(lqa_path):
    assert lqa_path.coordinates == "redundant"
    assert lqa_path.internals == H3_INTERNALS
    assert all(f is not None and f.shape == (3,) for f in lqa_path.frequencies)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"coordinates": "polar"}, "coordinates"),
        ({"coordinates": "cartesian", "internals": [("bond", 0, 1)]}, "internals"),
        ({"internals": [("bond", 0, 7)]}, r"\('bond', 0, 7\)"),
        ({"internals": [("wag", 0, 1, 2)]}, "wag"),
    ],
)
def test_invalid_coordinate_arguments_fail_fast(kwargs, match):
    engine = CountingEngine()
    rxn = mep_reaction(engine)
    with pytest.raises(ValueError, match=match):
        rxn.compute_mep(**kwargs)
    assert sum(engine.calls.values()) == 0
    assert rxn.optimizer.calls == []


def test_insufficient_internal_coordinates_at_the_transition_state():
    store = MemoryStore()
    rxn = mep_reaction(LEPSEngine(), store)
    with pytest.raises(ValueError, match="2 of 4 internal directions at the trans"):
        rxn.compute_mep(internals=[("bond", 0, 1), ("bond", 1, 2)])
    assert list(store.keys("mep/")) == []


def test_coverage_error_names_the_point(monkeypatch):
    def bonds_only(mol, hessian, internals, *args, **kwargs):
        return curvilinear_generalized_modes(mol, hessian, internals[:2], **kwargs)

    monkeypatch.setattr("pyvtst.reaction.curvilinear_generalized_modes", bonds_only)
    with pytest.raises(ValueError, match=r"2 of 4 .* at s = -0\.0100 bohr"):
        mep_reaction(LEPSEngine()).compute_mep(-0.01, 0.01)


def test_automatic_set_is_recorded():
    store = MemoryStore()
    path = mep_reaction(LEPSEngine(), store).compute_mep(-0.1, 0.1)
    again = mep_reaction(LEPSEngine(), store).compute_mep(
        -0.1, 0.1, internals=path.internals
    )
    assert again == path


def test_switching_coordinates_is_free():
    store = MemoryStore()
    redundant = mep_reaction(CountingEngine(), store).compute_mep(-0.1, 0.1)
    engine = CountingEngine()
    cartesian = mep_reaction(engine, store).compute_mep(
        -0.1, 0.1, coordinates="cartesian"
    )
    assert sum(engine.calls.values()) == 0
    assert cartesian.coordinates == "cartesian"
    assert cartesian.internals == ()
    np.testing.assert_array_equal(cartesian.s, redundant.s)
    np.testing.assert_array_equal(cartesian.energies, redundant.energies)
    np.testing.assert_array_equal(cartesian.gradients, redundant.gradients)
    assert cartesian != redundant


def inject_imaginary(analysis):
    """Wrap a frequency analysis so that every point gets -200 cm^-1."""

    def wrapped(*args, **kwargs):
        freqs, modes = analysis(*args, **kwargs)
        return np.array([-200.0, *freqs[1:]]), modes

    return wrapped


def test_cartesian_warning_suggests_internal_coordinates(monkeypatch):
    monkeypatch.setattr(
        "pyvtst.reaction.generalized_normal_modes",
        inject_imaginary(generalized_normal_modes),
    )
    hint = r"s = -0\.4000 .*set coordinates to \"redundant\""
    with pytest.warns(UserWarning, match=hint):
        mep_reaction(LEPSEngine()).compute_mep(
            -0.4, 0.4, ds=0.1, coordinates="cartesian"
        )


def test_redundant_warning_has_no_hint(monkeypatch):
    monkeypatch.setattr(
        "pyvtst.reaction.curvilinear_generalized_modes",
        inject_imaginary(curvilinear_generalized_modes),
    )
    with pytest.warns(UserWarning, match=r"s = -0\.4000") as record:
        mep_reaction(LEPSEngine()).compute_mep(-0.4, 0.4, ds=0.1)
    assert all("coordinates=" not in str(w.message) for w in record)


# Frequency scale factor


@pytest.mark.parametrize("bad", [0.0, float("inf")])
def test_invalid_frequency_scale_fails_fast(bad):
    engine = CountingEngine()
    with pytest.raises(ValueError, match="freq_scale"):
        mep_reaction(engine, freq_scale=bad)
    assert sum(engine.calls.values()) == 0


def test_frequency_scale_is_read_only():
    rxn = mep_reaction(LEPSEngine(), freq_scale=0.9)
    assert rxn.freq_scale == 0.9
    with pytest.raises(AttributeError):
        rxn.freq_scale = 1.0


def test_default_frequency_scale_changes_nothing():
    t = [300.0, 1000.0]
    plain = mep_reaction(LEPSEngine()).rates(t, theory="cvt", tunneling="eckart")
    unit = mep_reaction(LEPSEngine(), freq_scale=1.0).rates(
        t, theory="cvt", tunneling="eckart"
    )
    np.testing.assert_array_equal(plain.k, unit.k)
    np.testing.assert_array_equal(plain.k_tst, unit.k_tst)
    np.testing.assert_array_equal(plain.kappa, unit.kappa)


def test_scaled_species_and_tunneling():
    plain = mep_reaction(LEPSEngine())
    scaled = mep_reaction(LEPSEngine(), freq_scale=0.9)
    ts1, ts9 = plain.optimize().ts, scaled.optimize().ts
    assert ts9.freq_scale == 0.9
    np.testing.assert_allclose(ts9.frequencies, 0.9 * ts1.frequencies, rtol=1e-12)
    assert all(sp.freq_scale == 0.9 for sp in scaled.optimize().reactants)
    result = scaled.rates(300.0, tunneling="wigner")
    assert ts1.imaginary_frequency is not None
    expected = wigner(0.9 * ts1.imaginary_frequency, [300.0])
    np.testing.assert_allclose(result.kappa, expected, rtol=1e-12)


@pytest.mark.parametrize("coordinates", ["redundant", "cartesian"])
def test_scaled_adiabatic_curve(coordinates):
    plain = mep_reaction(LEPSEngine()).compute_mep(coordinates=coordinates)
    rxn = mep_reaction(LEPSEngine(), freq_scale=0.9)
    path = rxn.compute_mep(coordinates=coordinates)
    assert path.freq_scale == 0.9
    for a, b in zip(path.frequencies, plain.frequencies, strict=True):
        assert (a is None) == (b is None)
        if a is not None and b is not None:
            np.testing.assert_allclose(a, 0.9 * b, rtol=1e-12)
    mask = path.has_frequencies
    np.testing.assert_allclose(path.zpe[mask], 0.9 * plain.zpe[mask], rtol=1e-12)
    barrier = rxn.rates(300.0).barrier_kcal / HARTREE_TO_KCAL_PER_MOL
    assert path.v_ag[path.ts_index] == pytest.approx(barrier, abs=1e-10)


def test_changing_the_frequency_scale_is_free():
    store = MemoryStore()
    first = mep_reaction(CountingEngine(), store)
    a = first.rates(300.0, theory="cvt")
    engine = CountingEngine()
    second = mep_reaction(engine, store, freq_scale=0.95)
    b = second.rates(300.0, theory="cvt")
    p1, p2 = first.compute_mep(), second.compute_mep()
    assert sum(engine.calls.values()) == 0
    assert second.optimize().ts.molecule == first.optimize().ts.molecule
    np.testing.assert_array_equal(p1.s, p2.s)
    np.testing.assert_allclose(
        second.optimize().ts.frequencies,
        0.95 * first.optimize().ts.frequencies,
        rtol=1e-12,
    )
    for f1, f2 in zip(p1.frequencies, p2.frequencies, strict=True):
        if f1 is not None and f2 is not None:
            np.testing.assert_allclose(f2, 0.95 * f1, rtol=1e-12)
    assert a.cvt is not None
    assert b.cvt is not None
    np.testing.assert_array_equal(a.cvt.s, b.cvt.s)


def test_path_computed_with_another_frequency_scale():
    p = mep_reaction(LEPSEngine()).compute_mep()
    rxn = mep_reaction(LEPSEngine(), freq_scale=0.95)
    with pytest.raises(ValueError, match=r"scaled by 1\.0, this reaction's by 0\.95"):
        rxn.rates(300.0, theory="cvt", path=p)


# Reaction-path curvature


@pytest.fixture(scope="module")
def cartesian_path():
    return mep_reaction(LEPSEngine()).compute_mep(coordinates="cartesian")


def total_curvature(path):
    return np.array(
        [np.nan if c is None else np.linalg.norm(c) for c in path.curvature]
    )


def test_curvature_agrees_with_the_traced_path(cartesian_path):
    engine = LEPSEngine()

    def direction(mol):
        g = engine.gradient(mol).reshape(-1) / np.repeat(np.sqrt(mol.masses), 3)
        return g / np.linalg.norm(g)

    # Differencing neighbouring path points instead would amplify their small
    # offsets from the true MEP by 1/|g|; each point is displaced on its own.
    eps = 1e-4
    checked = 0
    for s, mol, c in zip(
        cartesian_path.s,
        cartesian_path.molecules,
        cartesian_path.curvature,
        strict=True,
    ):
        if c is None or abs(s) < 0.05:
            continue
        v = direction(mol)
        step = (eps * v / np.repeat(np.sqrt(mol.masses), 3)).reshape(-1, 3)
        minus = direction(mol.replace(coords=mol.coords - step))
        plus = direction(mol.replace(coords=mol.coords + step))
        expected = np.linalg.norm(minus - plus) / (2.0 * eps)
        assert np.linalg.norm(c) == pytest.approx(expected, rel=1e-5)
        checked += 1
    assert checked > 80


def test_total_curvature_does_not_depend_on_the_coordinates(cartesian_path):
    redundant = mep_reaction(LEPSEngine()).compute_mep()
    assert redundant.coordinates == "redundant"
    np.testing.assert_array_equal(redundant.has_curvature, cartesian_path.has_curvature)
    np.testing.assert_allclose(
        total_curvature(redundant), total_curvature(cartesian_path), rtol=1e-8
    )


def test_curvature_entries_follow_the_hessians():
    path = mep_reaction(LEPSEngine()).compute_mep(
        -0.1, 0.1, method="euler", hessian_every=10
    )
    expected = path.has_frequencies.copy()
    expected[path.ts_index] = False
    np.testing.assert_array_equal(path.has_curvature, expected)
    for c, f in zip(path.curvature, path.frequencies, strict=True):
        if c is not None:
            assert c.shape == f.shape


def test_stored_path_gains_curvature():
    store = MemoryStore()
    first = mep_reaction(CountingEngine(), store).compute_mep(-0.1, 0.1)
    engine = CountingEngine()
    second = mep_reaction(engine, store).compute_mep(-0.1, 0.1)
    assert sum(engine.calls.values()) == 0
    assert second.curvature is not None
    assert second == first


# Multidimensional tunneling

# The default ±0.5 bohr path is too short for the LEPS adiabatic curve to fall
# to the reactants' zero-point level.
too_short = pytest.mark.filterwarnings("ignore:tunneling. the path ends")


@too_short
def test_zct_and_sct_with_conventional_tst():
    engine = CountingEngine()
    rxn = mep_reaction(engine)
    t = [300.0, 1000.0]
    sct = rxn.rates(t, tunneling="sct")
    assert engine.calls["hessian"] > 3
    zct = rxn.rates(t, tunneling="zct")
    np.testing.assert_array_equal(sct.k, sct.k_tst * sct.kappa)
    assert np.all(sct.kappa >= zct.kappa)
    assert np.all(zct.kappa > 1.0)
    assert sct.path_tunneling is not None
    np.testing.assert_allclose(sct.path_tunneling.kappa_cag, 1.0, rtol=0, atol=1e-12)


@too_short
def test_zct_and_sct_with_cvt():
    rxn = mep_reaction(LEPSEngine())
    t = [300.0, 1000.0]
    result = rxn.rates(t, theory="cvt", tunneling="zct")
    assert result.cvt is not None
    assert result.path_tunneling is not None
    np.testing.assert_array_equal(result.k, result.cvt.k * result.kappa)
    pt = result.path_tunneling
    v_ref = np.interp(result.cvt.s_star, pt.s, pt.v_ag)
    expected = np.exp(-(pt.v_max - v_ref) / (BOLTZMANN_AU * np.array(t)))
    np.testing.assert_allclose(pt.kappa_cag, expected, rtol=1e-6)


@too_short
@pytest.mark.filterwarnings("ignore:muVT. at T")
@pytest.mark.parametrize("theory", ["icvt", "muvt"])
def test_zct_and_sct_with_icvt_and_muvt(theory):
    rxn = mep_reaction(LEPSEngine())
    t = [300.0, 1000.0]
    result = rxn.rates(t, theory=theory, tunneling="sct")
    detail = result.icvt if theory == "icvt" else result.muvt
    assert detail is not None
    assert result.path_tunneling is not None
    np.testing.assert_array_equal(result.k, detail.k * result.kappa)
    np.testing.assert_array_equal(result.path_tunneling.kappa_cag, 1.0)


@too_short
def test_tunneling_on_a_given_path():
    engine = CountingEngine()
    rxn = mep_reaction(engine)
    p = rxn.compute_mep(s_min=-1.0, s_max=1.0)
    calls = sum(engine.calls.values())
    result = rxn.rates(300.0, tunneling="zct", path=p)
    assert sum(engine.calls.values()) == calls
    assert result.path_tunneling is not None
    np.testing.assert_array_equal(result.path_tunneling.s, p.s[p.has_frequencies])


@too_short
def test_tunneling_reuses_the_stored_path():
    store = MemoryStore()
    mep_reaction(CountingEngine(), store).compute_mep()
    engine = CountingEngine()
    mep_reaction(engine, store).rates(300.0, tunneling="sct")
    assert sum(engine.calls.values()) == 0


def test_tunneling_path_with_another_scale_factor():
    p = mep_reaction(LEPSEngine()).compute_mep(-0.1, 0.1)
    rxn = mep_reaction(LEPSEngine(), freq_scale=0.95)
    with pytest.raises(ValueError, match=r"0\.95.*1\.0|1\.0.*0\.95"):
        rxn.rates(300.0, tunneling="sct", path=p)


@too_short
def test_path_tunneling_details():
    rxn = mep_reaction(LEPSEngine())
    sct = rxn.rates([300.0, 600.0], tunneling="sct")
    assert sct.path_tunneling is not None
    assert sct.path_tunneling.method == "sct"
    np.testing.assert_array_equal(sct.path_tunneling.kappa, sct.kappa)
    assert rxn.rates(300.0, tunneling="eckart").path_tunneling is None
    assert rxn.rates(300.0).path_tunneling is None


def test_short_default_path_warns():
    with pytest.warns(UserWarning, match="tunneling: the path ends"):
        mep_reaction(LEPSEngine()).rates(300.0, tunneling="zct")


# Optical isomers


def rates_with(isomers, **kwargs):
    rxn = mep_reaction(LEPSEngine(), isomers=isomers)
    return rxn.rates([300.0, 1000.0], **kwargs)


def test_achiral_species_change_nothing():
    plain = mep_reaction(LEPSEngine()).rates(
        [300.0, 1000.0], theory="cvt", tunneling="sct"
    )
    unit = rates_with((1, 1, 1), theory="cvt", tunneling="sct")
    np.testing.assert_allclose(plain.k, unit.k, rtol=1e-13)
    np.testing.assert_allclose(plain.k_tst, unit.k_tst, rtol=1e-13)
    np.testing.assert_allclose(plain.kappa, unit.kappa, rtol=1e-13)


def test_chiral_transition_state_doubles_the_rate():
    base = rates_with((1, 1, 1), tunneling="eckart")
    chiral = rates_with((1, 1, 2), tunneling="eckart")
    np.testing.assert_allclose(chiral.k, 2.0 * base.k, rtol=1e-12)
    np.testing.assert_allclose(chiral.k_tst, 2.0 * base.k_tst, rtol=1e-12)
    np.testing.assert_array_equal(chiral.kappa, base.kappa)
    assert chiral.barrier_kcal == base.barrier_kcal


def test_chiral_reactant_halves_the_rate():
    base = rates_with((1, 1, 1))
    chiral = rates_with((2, 1, 1))
    np.testing.assert_allclose(chiral.k, 0.5 * base.k, rtol=1e-12)


def test_chiral_reactant_and_transition_state_cancel():
    base = rates_with((1, 1, 1))
    both = rates_with((2, 1, 2))
    np.testing.assert_allclose(both.k, base.k, rtol=1e-12)


def test_chiral_transition_state_in_variational_details():
    base = rates_with((1, 1, 1), theory="cvt")
    chiral = rates_with((1, 1, 2), theory="cvt")
    assert base.cvt is not None
    assert chiral.cvt is not None
    np.testing.assert_allclose(chiral.cvt.k, 2.0 * base.cvt.k, rtol=1e-12)
    np.testing.assert_allclose(
        np.exp(chiral.cvt.ln_k_gt), 2.0 * np.exp(base.cvt.ln_k_gt), rtol=1e-12
    )
    np.testing.assert_array_equal(chiral.cvt.s_star, base.cvt.s_star)
    lower = BOLTZMANN_AU * np.array([300.0, 1000.0]) * np.log(2.0)
    np.testing.assert_allclose(
        base.cvt.delta_g_star - chiral.cvt.delta_g_star, lower, rtol=1e-9
    )


@pytest.mark.parametrize("theory", ["icvt", "muvt"])
def test_chiral_transition_state_with_icvt_and_muvt(theory):
    base = rates_with((1, 1, 1), theory=theory)
    chiral = rates_with((1, 1, 2), theory=theory)
    np.testing.assert_allclose(chiral.k, 2.0 * base.k, rtol=1e-12)


def test_path_degeneracy():
    rxn = mep_reaction(LEPSEngine(), isomers=(1, 1, 2))
    # H2 has sigma 1 here, the transition state has sigma 1 and 2 isomers.
    assert rxn.path_degeneracy == 2.0
    h2 = Molecule(
        ["H", "H"],
        [[0.0, 0.0, 0.0], [1.8, 0.0, 0.0]],
        symmetry_number=12,
        units="bohr",
    )
    h = Molecule(["H"], [[0.0, 0.0, 0.0]], mult=2, units="bohr")
    ts = collinear_h3(1.6, 1.9).replace(optical_isomers=2)
    full = Reaction([h2, h], ts, LEPSEngine())
    assert full.path_degeneracy == 24.0


def test_changing_the_optical_isomers_is_free():
    store = MemoryStore()
    engine = CountingEngine()
    mep_reaction(engine, store=store).rates(300.0, theory="cvt")
    runs = sum(engine.calls.values())
    again = CountingEngine()
    mep_reaction(again, store=store, isomers=(1, 1, 2)).rates(300.0, theory="cvt")
    assert runs > 0
    assert sum(again.calls.values()) == 0


# Electronic levels

SPLIT = ((2, -70.0), (2, 70.0))


def levels_reaction(
    engine=None, store=None, h_levels=None, ts_levels=None, product_levels=None
):
    """H2 + H -> H + H2 on LEPS with exact stationary points."""
    h2 = Molecule(
        ["H", "H"], [[0.0, 0.0, 0.0], [1.8, 0.0, 0.0]], name="H2", units="bohr"
    )
    h = Molecule(
        ["H"], [[0.0, 0.0, 0.0]], mult=2, electronic_levels=h_levels, units="bohr"
    )
    return Reaction(
        [h2, h],
        collinear_h3(1.6, 1.9).replace(electronic_levels=ts_levels),
        LEPSEngine() if engine is None else engine,
        products=[h.replace(electronic_levels=product_levels), h2],
        optimizer=exact_optimizer(),
        store=MemoryStore() if store is None else store,
    )


def test_levels_survive_an_optimization():
    ts_levels = ((2, -100.0), (4, 300.0))
    rxn = levels_reaction(h_levels=SPLIT, ts_levels=ts_levels)
    points = rxn.optimize()
    assert points.reactants[1].molecule.electronic_levels == SPLIT
    assert points.ts.molecule.electronic_levels == ts_levels
    with warnings.catch_warnings(action="ignore"):
        path = rxn.compute_mep()
    assert {mol.electronic_levels for mol in path.molecules} == {ts_levels}


def test_changing_the_levels_is_free():
    engine, store = CountingEngine(), MemoryStore()
    with warnings.catch_warnings(action="ignore"):
        plain = levels_reaction(engine, store).rates(300.0, theory="cvt")
        calls = engine.calls["compute"]
        split = levels_reaction(engine, store, h_levels=SPLIT).rates(
            300.0, theory="cvt"
        )
    assert calls > 0
    assert engine.calls["compute"] == calls
    assert split.k[0] != plain.k[0]


@pytest.mark.parametrize("tunneling", [None, *TUNNELING])
@pytest.mark.parametrize("theory", THEORIES)
def test_explicit_single_levels_change_nothing(theory, tunneling):
    engine, store = LEPSEngine(), MemoryStore()
    t = [300.0, 1000.0]
    with warnings.catch_warnings(action="ignore"):
        plain = levels_reaction(engine, store).rates(
            t, theory=theory, tunneling=tunneling
        )
        explicit = levels_reaction(
            engine, store, h_levels=[(2, 0.0)], ts_levels=[(2, 0.0)]
        ).rates(t, theory=theory, tunneling=tunneling)
    # Two equal runs with path tunneling can differ in the last digit.
    np.testing.assert_allclose(explicit.k, plain.k, rtol=1e-13)


@pytest.mark.parametrize("tunneling", [None, *TUNNELING])
@pytest.mark.parametrize("theory", THEORIES)
def test_rate_constants_with_levels_give_the_equilibrium_constant(theory, tunneling):
    engine, store, t = LEPSEngine(), MemoryStore(), np.array([300.0, 1000.0])
    a, b, ts = SPLIT, ((4, -294.0), (2, 588.0)), ((2, -30.0), (2, 200.0))
    forward = levels_reaction(engine, store, a, ts, b)
    reverse = levels_reaction(engine, store, b, ts, a)
    with warnings.catch_warnings(action="ignore"):
        k_f = forward.rates(t, theory=theory, tunneling=tunneling).k
        k_r = reverse.rates(t, theory=theory, tunneling=tunneling).k

    def gibbs(species):
        return sum(sp.energy + thermo(sp, t).g_corr for sp in species)

    points = forward.optimize()
    delta = gibbs(points.products) - gibbs(points.reactants)
    np.testing.assert_allclose(k_f / k_r, np.exp(-delta / (BOLTZMANN_AU * t)), 1e-8)


def test_profile_of_a_computed_path_with_levels():
    rxn = levels_reaction(h_levels=SPLIT, ts_levels=[(2, -30.0)])
    with warnings.catch_warnings(action="ignore"):
        result = rxn.rates(300.0, tunneling="zct").path_tunneling
        path = rxn.compute_mep()
    v_ag = path.v_ag[np.isin(path.s, result.s)]
    np.testing.assert_allclose(v_ag, result.v_ag, rtol=0.0, atol=1e-12)


def test_path_end_warning_names_the_gap_from_the_levels():
    rxn = levels_reaction(h_levels=[(4, -294.0), (2, 588.0)])
    with pytest.warns(UserWarning, match=r"up to 0\.84 kcal/mol of this gap stays"):
        rxn.rates(300.0, tunneling="zct")


# Imaginary generalized modes in ZCT and SCT


@pytest.fixture(scope="module")
def imaginary_path(lqa_path):
    """The default path with a 200i cm⁻¹ mode at three points near s = -0.3."""
    inside = np.flatnonzero(np.abs(lqa_path.s + 0.3) < 0.015)
    assert inside.size == 3
    frequencies = tuple(
        np.array([-200.0, *f[1:]]) if i in inside else f
        for i, f in enumerate(lqa_path.frequencies)
    )
    return replace(lqa_path, frequencies=frequencies), lqa_path.s[inside]


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("tunneling", ["zct", "sct"])
def test_default_rule_keeps_points_with_an_imaginary_mode(imaginary_path, tunneling):
    path, s_inside = imaginary_path
    result = mep_reaction(LEPSEngine()).rates(300.0, tunneling=tunneling, path=path)
    assert result.path_tunneling is not None
    assert np.all(np.isin(s_inside, result.path_tunneling.s))


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_rule_exclude_leaves_points_with_an_imaginary_mode_out(imaginary_path):
    path, s_inside = imaginary_path
    result = mep_reaction(LEPSEngine()).rates(
        300.0, tunneling="zct", path=path, imaginary_modes="exclude"
    )
    assert result.path_tunneling is not None
    assert not np.any(np.isin(s_inside, result.path_tunneling.s))
    assert result.path_tunneling.s.size == path.s.size - 3


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_cvt_does_not_depend_on_the_rule(imaginary_path):
    path, s_inside = imaginary_path
    rxn = mep_reaction(LEPSEngine())
    zero = rxn.rates([300.0, 1000.0], theory="cvt", tunneling="zct", path=path)
    exclude = rxn.rates(
        [300.0, 1000.0],
        theory="cvt",
        tunneling="zct",
        path=path,
        imaginary_modes="exclude",
    )
    assert zero.cvt is not None
    assert exclude.cvt is not None
    np.testing.assert_array_equal(zero.cvt.k, exclude.cvt.k)
    np.testing.assert_array_equal(zero.cvt.s_star, exclude.cvt.s_star)
    assert not np.any(np.isin(s_inside, zero.cvt.s))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"tunneling": "zct", "imaginary_modes": "keep"}, "'zero' or 'exclude'"),
        ({"tunneling": "wigner", "imaginary_modes": "exclude"}, '"zct" or "sct"'),
        ({"theory": "cvt", "imaginary_modes": "exclude"}, '"zct" or "sct"'),
    ],
)
def test_invalid_rule_makes_no_calls(rxn, engine, geometric_optimizer, kwargs, match):
    with pytest.raises(ValueError, match=f"imaginary_modes.*{match}"):
        rxn.rates(300.0, **kwargs)
    assert sum(engine.calls.values()) == 0
    assert not geometric_optimizer.calls
