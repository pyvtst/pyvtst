"""Reaction with several jobs: same results, independent work at the same time."""

import warnings
from pathlib import Path

import numpy as np
import pytest

from pyvtst.ports import EngineResult, JobsPendingError, PendingJob
from pyvtst.stores import MemoryStore
from tests.fakes.counting import CallCounter, GaugeEngine
from tests.fakes.leps import LEPSEngine
from tests.hhd import ExactOptimizer
from tests.test_reaction import mep_reaction

T2 = [300.0, 1000.0]


def quiet_rates(rxn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*widen the path")
        warnings.filterwarnings("ignore", message=".*path ends")
        return rxn.rates(*args, **kwargs)


def test_same_results_in_parallel():
    serial = quiet_rates(mep_reaction(LEPSEngine(), jobs=1), T2, "cvt", "sct")
    parallel = quiet_rates(mep_reaction(LEPSEngine(), jobs=4), T2, "cvt", "sct")
    # Two serial runs already differ in the last digit (linear algebra
    # libraries), so "equal" means equal to 1e-10.
    np.testing.assert_allclose(serial.k, parallel.k, rtol=1e-10)
    np.testing.assert_allclose(serial.kappa, parallel.kappa, rtol=1e-10)


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, "2", None])
def test_invalid_jobs(bad):
    with pytest.raises(ValueError, match="jobs"):
        mep_reaction(LEPSEngine(), jobs=bad)


def test_species_run_at_the_same_time():
    engine = GaugeEngine(LEPSEngine())
    mep_reaction(engine, jobs=3).optimize()
    assert 1 < engine.most <= 3


def test_limit_is_respected():
    engine = GaugeEngine(LEPSEngine())
    mep_reaction(engine, jobs=2).optimize()
    assert engine.most <= 2


def test_serial_order_is_unchanged():
    engine = GaugeEngine(LEPSEngine(), delay=0.0)
    mep_reaction(engine).optimize()
    # H2 (optimizer energy, Hessian), the H atom (energy), the transition
    # state (optimizer energy, Hessian): one species after the other.
    assert engine.sequence == [
        ("energy", 2),
        ("hessian", 2),
        ("energy", 1),
        ("energy", 3),
        ("hessian", 3),
    ]
    assert engine.most == 1


def test_jobs_one_is_the_default():
    a, b = GaugeEngine(LEPSEngine(), delay=0.0), GaugeEngine(LEPSEngine(), delay=0.0)
    mep_reaction(a).optimize()
    mep_reaction(b, jobs=1).optimize()
    assert a.sequence == b.sequence


class FailingSaddle(ExactOptimizer):
    def saddle(self, mol, engine):
        raise RuntimeError("saddle search failed")


class CountingOptimizer(ExactOptimizer):
    def __init__(self):
        super().__init__()
        self.minimized = 0
        self.saddled = 0

    def minimize(self, mol, engine):
        self.minimized += 1
        return super().minimize(mol, engine)

    def saddle(self, mol, engine):
        self.saddled += 1
        return super().saddle(mol, engine)


def test_results_of_other_species_are_kept():
    store = MemoryStore()
    first = mep_reaction(LEPSEngine(), store=store, jobs=3)
    first._optimizer = FailingSaddle()
    with pytest.raises(RuntimeError, match="saddle search failed"):
        first.optimize()
    counting = CountingOptimizer()
    second = mep_reaction(LEPSEngine(), store=store, jobs=3)
    second._optimizer = counting
    second.optimize()
    assert counting.saddled == 1
    assert counting.minimized == 0


class PendingEngine(CallCounter):
    """Raises ``JobsPendingError`` for every molecule, as a no-wait runner does."""

    def compute(self, mol, *, derivatives):
        self.calls[derivatives] += 1
        job = PendingJob("htcondor", f"{mol.n_atoms}-{self.calls.total()}", Path("dir"))
        raise JobsPendingError([job])


@pytest.mark.parametrize("jobs", [1, 3])
def test_all_species_submitted_in_one_run(jobs):
    engine = PendingEngine(LEPSEngine())
    rxn = mep_reaction(engine, jobs=jobs)
    with pytest.raises(JobsPendingError) as caught:
        rxn.optimize()
    assert len(caught.value.jobs) == 3


def test_other_error_wins_over_pending():
    class Mixed(CallCounter):
        def compute(self, mol, *, derivatives):
            if mol.n_atoms == 1:
                raise JobsPendingError([PendingJob("htcondor", "1", Path("dir"))])
            return EngineResult(float("nan"))

    rxn = mep_reaction(Mixed(LEPSEngine()), jobs=3)
    with pytest.raises(ValueError, match="energy"):
        rxn.optimize()


# --- Euler walk with several jobs ----------------------------------------------

EULER = {"s_min": -0.06, "s_max": 0.06, "ds": 0.02, "method": "euler"}


def test_euler_hessians_after_the_walk():
    engine = GaugeEngine(LEPSEngine(), delay=0.01)
    rxn = mep_reaction(engine, jobs=4)
    rxn.optimize()
    engine.sequence.clear()
    rxn.compute_mep(hessian_every=2, **EULER)
    kinds = [kind for kind, _ in engine.sequence]
    # Three points on each branch; the points with the index 2 need a Hessian.
    assert kinds.count("gradient") == 6
    assert kinds.count("hessian") == 2
    assert max(i for i, k in enumerate(kinds) if k == "gradient") < min(
        i for i, k in enumerate(kinds) if k == "hessian"
    )


def test_euler_with_one_job_asks_for_hessians_during_the_walk():
    engine = GaugeEngine(LEPSEngine(), delay=0.0)
    rxn = mep_reaction(engine, jobs=1)
    rxn.optimize()
    engine.sequence.clear()
    rxn.compute_mep(hessian_every=2, **EULER)
    kinds = [kind for kind, _ in engine.sequence]
    assert kinds.count("gradient") == 4
    assert kinds.count("hessian") == 2
    assert engine.most == 1


def test_euler_path_in_parallel_equals_the_serial_path():
    serial = mep_reaction(LEPSEngine(), jobs=1).compute_mep(hessian_every=2, **EULER)
    parallel = mep_reaction(LEPSEngine(), jobs=4).compute_mep(hessian_every=2, **EULER)
    np.testing.assert_allclose(parallel.s, serial.s, rtol=1e-12)
    np.testing.assert_allclose(parallel.energies, serial.energies, rtol=1e-12)
    np.testing.assert_allclose(parallel.gradients, serial.gradients, atol=1e-12)
    for a, b in zip(parallel.frequencies, serial.frequencies, strict=True):
        if b is None:
            assert a is None
        else:
            np.testing.assert_allclose(a, b, rtol=1e-8)


def test_lqa_path_in_parallel_equals_the_serial_path():
    kwargs = {"s_min": -0.06, "s_max": 0.06, "ds": 0.02}
    serial = mep_reaction(LEPSEngine(), jobs=1).compute_mep(**kwargs)
    parallel = mep_reaction(LEPSEngine(), jobs=4).compute_mep(**kwargs)
    np.testing.assert_allclose(parallel.energies, serial.energies, rtol=1e-12)
    np.testing.assert_allclose(parallel.s, serial.s, rtol=1e-12)


@pytest.mark.parametrize(("first", "second"), [(1, 4), (4, 1)])
def test_store_of_one_jobs_value_serves_the_other(first, second):
    store = MemoryStore()
    engine = CallCounter(LEPSEngine())
    mep_reaction(engine, store=store, jobs=first).compute_mep(hessian_every=2, **EULER)
    engine.calls.clear()
    mep_reaction(engine, store=store, jobs=second).compute_mep(hessian_every=2, **EULER)
    assert sum(engine.calls.values()) == 0


def test_limited_engine_keeps_the_level():
    rxn = mep_reaction(LEPSEngine(), jobs=2)
    assert rxn._run_engine is not rxn.engine
    assert rxn._run_engine.level == rxn.engine.level
