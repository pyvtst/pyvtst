import dataclasses
import json
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pyvtst import Molecule
from pyvtst.core.keys import KEY_COORD_RESOLUTION
from pyvtst.engines import CachedEngine
from pyvtst.ports import Engine, EngineResult, LevelOfTheory
from pyvtst.stores import MemoryStore
from tests.fakes.counting import CallCounter, SlowCounter
from tests.fakes.leps import LEPSEngine

ROOT = Path(__file__).resolve().parents[2]
K = 0.5  # hartree/bohr²
RUN_NAMES = {"energy": "sp", "gradient": "force", "hessian": "freq"}


class CountingEngine(Engine):
    """Harmonic surface E = K/2 |x|² + charge/10 that counts its runs.

    Runs count by their ``derivatives``: ``"sp"`` (energy), ``"force"``
    (gradient) and ``"freq"`` (Hessian). With ``always_hessian``, every run
    returns the gradient and the Hessian.
    """

    def __init__(self, basis="def2-svp", *, always_hessian=False):
        self._level = LevelOfTheory("fake", basis)
        self.calls: Counter[str] = Counter()
        self.always_hessian = always_hessian

    @property
    def level(self):
        return self._level

    def compute(self, mol, *, derivatives):
        self.calls[RUN_NAMES[derivatives]] += 1
        energy = float(0.5 * K * np.sum(mol.coords**2) + 0.1 * mol.charge)
        gradient = K * mol.coords.copy()
        full = K * np.eye(3 * mol.n_atoms)
        if self.always_hessian or derivatives == "hessian":
            return EngineResult(energy, gradient, full)
        if derivatives == "gradient":
            return EngineResult(energy, gradient)
        return EngineResult(energy)


class OtherEngine(CountingEngine):
    pass


class BrokenEngine(CountingEngine):
    """Puts ``bad`` in place of one field of each result.

    ``bad`` maps a field name to its value. ``result`` replaces the whole
    result, and is raised if it is an exception.
    """

    def __init__(self, bad=None, result=None):
        super().__init__()
        self.bad = bad or {}
        self.result = result

    def compute(self, mol, *, derivatives):
        good = super().compute(mol, derivatives=derivatives)
        if isinstance(self.result, Exception):
            raise self.result
        if self.result is not None:
            return self.result
        return dataclasses.replace(good, **self.bad)


def water(**changes):
    coords = [[0.0, 0.0, 0.2214], [0.0, 1.4309, -0.8857], [0.0, -1.4309, -0.8857]]
    return Molecule(("O", "H", "H"), coords, units="bohr").replace(**changes)


def methane(**changes):
    coords = [[0.0, 0.0, 0.0], [1.2, 1.2, 1.2], [-1.2, -1.2, 1.2], [-1.2, 1.2, -1.2]]
    coords.append([1.2, -1.2, -1.2])
    return Molecule(("C", "H", "H", "H", "H"), coords, units="bohr").replace(**changes)


@pytest.fixture
def engine():
    return CountingEngine()


@pytest.fixture
def store():
    return MemoryStore()


@pytest.fixture
def cached(engine, store):
    return CachedEngine(engine, store)


def call_all(eng, mol):
    return eng.energy(mol), eng.gradient(mol), eng.hessian(mol)


def test_is_an_engine(cached):
    assert isinstance(cached, Engine)


def test_transparent_results(cached):
    mol = water()
    reference = CountingEngine()
    energy, gradient, hessian = call_all(cached, mol)
    assert type(energy) is float
    assert energy == reference.energy(mol)
    np.testing.assert_array_equal(gradient, reference.gradient(mol))
    np.testing.assert_array_equal(hessian, reference.hessian(mol))
    assert gradient.dtype == np.float64
    assert gradient.shape == (3, 3)
    assert hessian.shape == (9, 9)


def test_hits_return_equal_results(cached):
    mol = water()
    first = call_all(cached, mol)
    second = call_all(cached, mol)
    assert first[0] == second[0]
    np.testing.assert_array_equal(first[1], second[1])
    np.testing.assert_array_equal(first[2], second[2])


def test_level_passes_through(cached, engine):
    assert cached.level == engine.level


def test_second_call_is_a_hit(cached, engine):
    mol = water()
    first = cached.hessian(mol)
    second = cached.hessian(mol)
    assert engine.calls["freq"] == 1
    np.testing.assert_array_equal(first, second)


def test_each_kind_is_cached_once(cached, engine):
    for _ in range(3):
        call_all(cached, water())
    assert engine.calls == {"sp": 1, "force": 1, "freq": 1}


def test_one_run_serves_gradient_and_energy(cached, engine):
    cached.gradient(water())
    cached.energy(water())
    assert engine.calls == {"force": 1}


def test_energy_miss_asks_for_the_energy_only(cached, engine, store):
    mol = water()
    assert cached.energy(mol) == CountingEngine().energy(mol)
    assert engine.calls == {"sp": 1}
    assert not has_kind(store, "gradient")


def test_energy_is_a_hit_after_a_gradient_run(cached, engine):
    cached.gradient(water())
    cached.energy(water())
    assert engine.calls == {"force": 1}


def test_gradient_after_an_energy_only_run(store):
    engine = CallCounter(CountingEngine())
    cached = CachedEngine(engine, store)
    cached.energy(water())
    cached.gradient(water())
    assert engine.calls == {"energy": 1, "gradient": 1}


def test_missing_part_is_not_stored(store):
    engine = BrokenEngine(bad={"gradient": None})
    with pytest.raises(ValueError, match="gradient"):
        CachedEngine(engine, store).gradient(water())
    assert list(store.keys()) == []


def test_unknown_derivatives(cached, engine):
    with pytest.raises(ValueError, match="'energy', 'gradient' or 'hessian'"):
        cached.compute(water(), derivatives="third")
    assert engine.calls == {}


def test_hessian_run_serves_energy_and_gradient(cached, engine):
    mol = water()
    cached.hessian(mol)
    energy, gradient = cached.energy(mol), cached.gradient(mol)
    assert engine.calls == {"freq": 1}
    reference = CountingEngine().compute(mol, derivatives="gradient")
    assert energy == reference.energy
    np.testing.assert_array_equal(gradient, reference.gradient)


def test_unrequested_hessian_is_stored(store):
    engine = CountingEngine(always_hessian=True)
    cached = CachedEngine(engine, store)
    cached.compute(water(), derivatives="gradient")
    cached.hessian(water())
    assert engine.calls == {"force": 1}


def test_compute_is_served_from_the_store(cached, engine):
    mol = water()
    first = cached.compute(mol, derivatives="hessian")
    second = cached.compute(mol, derivatives="hessian")
    without = cached.compute(mol, derivatives="gradient")
    assert engine.calls == {"freq": 1}
    assert second.energy == first.energy == without.energy
    np.testing.assert_array_equal(second.gradient, first.gradient)
    np.testing.assert_array_equal(second.hessian, first.hessian)
    assert without.hessian is None


def test_compute_needs_every_record(cached, engine):
    mol = water()
    cached.compute(mol, derivatives="gradient")
    result = cached.compute(mol, derivatives="hessian")
    assert engine.calls == {"force": 1, "freq": 1}
    assert result.hessian.shape == (9, 9)
    store = cached._store
    store.put(key_of(store, "gradient"), {})
    cached.compute(mol, derivatives="gradient")
    assert engine.calls == {"force": 2, "freq": 1}


def test_wraps_another_cached_engine(engine, store):
    outer = CachedEngine(CachedEngine(engine, MemoryStore()), store)
    outer.hessian(water())
    outer.hessian(water())
    outer.energy(water())
    assert engine.calls == {"freq": 1}
    assert outer.level == engine.level


def test_returned_arrays_can_be_modified(cached):
    gradient = cached.gradient(water())
    gradient[:] = 99.0
    result = cached.compute(water(), derivatives="hessian")
    result.gradient[:] = 99.0
    result.hessian[:] = 99.0
    reference = CountingEngine()
    np.testing.assert_array_equal(cached.gradient(water()), reference.gradient(water()))
    np.testing.assert_array_equal(cached.hessian(water()), reference.hessian(water()))


def test_different_basis_is_a_miss(store):
    svp, tzvp = CountingEngine("def2-svp"), CountingEngine("def2-tzvp")
    CachedEngine(svp, store).hessian(water())
    CachedEngine(tzvp, store).hessian(water())
    assert tzvp.calls["freq"] == 1


@pytest.mark.parametrize(
    "changes",
    [{"charge": 2}, {"mult": 3}],
    ids=["charge", "mult"],
)
def test_charge_and_mult_cause_a_miss(cached, engine, changes):
    cached.energy(water())
    cached.energy(water(**changes))
    assert engine.calls["sp"] == 2


def test_coordinate_change_beyond_resolution_is_a_miss(cached, engine):
    mol = water()
    coords = mol.coords.copy()
    coords[1, 1] += 2 * KEY_COORD_RESOLUTION
    cached.gradient(mol)
    cached.gradient(mol.replace(coords=coords))
    assert engine.calls["force"] == 2


def test_isotopologue_reuses_the_hessian(cached, engine):
    ch4 = methane()
    masses = ch4.masses.copy()
    masses[1] = 2.01410177812
    ch3d = ch4.replace(masses=masses, name="CH3D")
    h = cached.hessian(ch4)
    np.testing.assert_array_equal(cached.hessian(ch3d), h)
    assert engine.calls["freq"] == 1


def test_different_engine_is_a_miss(store):
    a, b = CountingEngine(), OtherEngine()
    assert a.level == b.level
    CachedEngine(a, store).energy(water())
    CachedEngine(b, store).energy(water())
    assert b.calls["sp"] == 1
    CachedEngine(OtherEngine(), store).energy(water())
    assert len(list(store.keys())) == 2  # one energy per engine


def test_engine_id_defaults_to_class_name(cached):
    assert cached.engine_id == f"{__name__}.CountingEngine"


def test_engine_id_can_be_pinned(store):
    a, b = CountingEngine(), OtherEngine()
    CachedEngine(a, store, engine_id="mine").energy(water())
    CachedEngine(b, store, engine_id="mine").energy(water())
    assert b.calls["sp"] == 0


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("gradient", np.zeros((3, 2)), "shape"),
        ("gradient", np.full((3, 3), np.nan), "non-finite"),
        ("gradient", [[0.0] * 3] * 3, "numpy array"),
        ("gradient", np.zeros((3, 3), dtype=complex), "real"),
        ("hessian", np.zeros((3, 3)), "shape"),
        ("hessian", np.full((9, 9), np.inf), "non-finite"),
        ("hessian", None, "no hessian"),
        ("energy", float("nan"), "finite"),
        ("energy", np.zeros(1), "float"),
        ("energy", True, "float"),
        ("energy", None, "float"),
    ],
)
@pytest.mark.parametrize("method", ["energy", "gradient", "hessian"])
def test_invalid_results_are_not_cached(store, method, field, value, match):
    if field == "hessian" and method != "hessian":
        pytest.skip("only a Hessian request checks the Hessian")
    if method == "energy" and field != "energy":
        pytest.skip("an energy request stores and checks only the energy")
    engine = BrokenEngine(bad={field: value})
    cached = CachedEngine(engine, store)
    for _ in range(2):
        with pytest.raises(ValueError, match=match):
            getattr(cached, method)(water())
    assert sum(engine.calls.values()) == 2
    assert list(store.keys()) == []


def test_result_must_be_an_engine_result(store):
    engine = BrokenEngine(result=(0.0, np.zeros((3, 3))))
    with pytest.raises(ValueError, match="EngineResult"):
        CachedEngine(engine, store).gradient(water())
    assert list(store.keys()) == []


def test_numeric_results_are_converted(store):
    engine = BrokenEngine(
        bad={"energy": np.float32(-1.5), "gradient": np.zeros((3, 3), dtype=np.int64)}
    )
    cached = CachedEngine(engine, store)
    assert type(cached.energy(water())) is float
    assert cached.gradient(water()).dtype == np.float64


def test_engine_failure_is_not_cached(store):
    error = RuntimeError("SCF not converged")
    engine = BrokenEngine(result=error)
    cached = CachedEngine(engine, store)
    with pytest.raises(RuntimeError) as excinfo:
        cached.energy(water())
    assert excinfo.value is error
    assert list(store.keys()) == []


@pytest.mark.parametrize("kind", ["energy", "gradient", "hessian"])
def test_records_are_self_describing(cached, engine, store, kind):
    mol = water()
    cached.hessian(mol)
    assert len(list(store.keys())) == 3
    record = store.get(key_of(store, kind))
    assert set(record) == {kind, "level", "engine", "symbols", "coords"}
    assert record["level"] == engine.level.key()
    assert record["engine"] == cached.engine_id
    assert record["symbols"] == "O H H"
    np.testing.assert_array_equal(record["coords"], mol.coords)


def has_kind(store, kind):
    """Whether any record holds a result of this kind."""
    return any(kind in store.get(k) for k in store.keys(prefix=""))


def key_of(store, kind):
    """The key of the one record holding a result of this kind."""
    (key,) = (k for k in store.keys(prefix="") if kind in store.get(k))
    return key


def tamper(store, kind, **fields):
    key = key_of(store, kind)
    record = store.get(key)
    record.update(fields)
    store.put(key, record)
    return key


@pytest.mark.parametrize(
    "fields",
    [
        {"level": "b3lyp/def2-tzvp"},
        {"engine": "someone.Else"},
        {"symbols": "O H He"},
        {"symbols": "Xx H H"},
        {"symbols": 3},
        {"coords": np.zeros((3, 3))},
        {"coords": np.zeros(2)},
        {"coords": "nope"},
        {"hessian": np.zeros((2, 2))},
        {"hessian": "nope"},
    ],
    ids=lambda f: "-".join(f"{k}={v!r:.12}" for k, v in f.items()),
)
def test_mismatched_record_is_recomputed_and_overwritten(cached, engine, store, fields):
    mol = water()
    expected = cached.hessian(mol)
    key = tamper(store, "hessian", **fields)
    np.testing.assert_array_equal(cached.hessian(mol), expected)
    assert engine.calls["freq"] == 2
    record = store.get(key)
    assert record["level"] == engine.level.key()
    np.testing.assert_array_equal(record["hessian"], expected)
    cached.hessian(mol)
    assert engine.calls["freq"] == 2


def test_record_missing_fields_is_recomputed(cached, engine, store):
    cached.energy(water())
    store.put(key_of(store, "energy"), {})
    cached.energy(water())
    assert engine.calls["sp"] == 2


RUN_SCRIPT = """
import json, sys
sys.path.insert(0, sys.argv[1])
from pyvtst.engines import CachedEngine
from pyvtst.stores import HDF5Store
from tests.engines.test_cached import CountingEngine, methane, water

engine = CountingEngine()
cached = CachedEngine(engine, HDF5Store(sys.argv[2]))
results = []
for mol in (water(), water(charge=2), methane()):
    results.append([
        cached.energy(mol),
        cached.gradient(mol).tolist(),
        cached.hessian(mol).tolist(),
    ])
print(json.dumps({"calls": dict(engine.calls), "results": results}))
"""


def test_zero_engine_calls_in_a_new_process(tmp_path):
    pytest.importorskip("h5py")
    path = tmp_path / "cache.h5"

    def run():
        out = subprocess.run(
            [sys.executable, "-c", RUN_SCRIPT, str(ROOT), str(path)],
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(out.stdout)

    first, second = run(), run()
    assert first["calls"] == {"sp": 3, "force": 3, "freq": 3}
    assert second["calls"] == {}
    assert second["results"] == first["results"]


# --- calls from several threads ----------------------------------------------


def run_threads(targets):
    results: list[Any] = [None] * len(targets)
    errors: list[BaseException | None] = [None] * len(targets)

    def guarded(i):
        try:
            results[i] = targets[i]()
        except BaseException as exc:
            errors[i] = exc

    threads = [threading.Thread(target=guarded, args=(i,)) for i in range(len(targets))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results, errors


def test_one_engine_call_for_the_same_request(h3_ts_guess):
    slow = SlowCounter(LEPSEngine())
    cached = CachedEngine(slow, MemoryStore())
    results, errors = run_threads([lambda: cached.hessian(h3_ts_guess)] * 4)
    assert errors == [None] * 4
    assert slow.calls["hessian"] == 1
    assert sum(slow.calls.values()) == 1
    for result in results[1:]:
        np.testing.assert_array_equal(result, results[0])


def test_lower_request_waits_for_a_higher_running_call(h3_ts_guess):
    slow = SlowCounter(LEPSEngine())
    cached = CachedEngine(slow, MemoryStore())

    def later_energy():
        time.sleep(0.05)
        return cached.energy(h3_ts_guess)

    _, errors = run_threads([lambda: cached.hessian(h3_ts_guess), later_energy])
    assert errors == [None, None]
    assert sum(slow.calls.values()) == 1


def test_different_molecules_run_at_the_same_time(h3_ts_guess, h2_stretched):
    # Both calls must be inside the engine at once, or the barrier times out.
    slow = SlowCounter(LEPSEngine(), meet=threading.Barrier(2))
    cached = CachedEngine(slow, MemoryStore())
    _, errors = run_threads(
        [
            lambda: cached.energy(h3_ts_guess),
            lambda: cached.energy(h2_stretched),
        ]
    )
    assert errors == [None, None]
    assert slow.calls["energy"] == 2


def test_failed_call_is_not_shared(h3_ts_guess):
    slow = SlowCounter(LEPSEngine(), fail_first=1)
    cached = CachedEngine(slow, MemoryStore())
    results, errors = run_threads([lambda: cached.energy(h3_ts_guess)] * 3)
    failed = [e for e in errors if e is not None]
    assert len(failed) == 1
    assert isinstance(failed[0], RuntimeError)
    assert [r for r in results if r is not None] == [results[errors.index(None)]] * 2
    # The failed call and one call by a waiting thread; the third thread hits.
    assert slow.calls["energy"] == 2


def test_higher_request_does_not_wait_for_a_lower_running_call(h3_ts_guess):
    slow = SlowCounter(LEPSEngine())
    cached = CachedEngine(slow, MemoryStore())

    def later_hessian():
        time.sleep(0.05)
        return cached.hessian(h3_ts_guess)

    _, errors = run_threads([lambda: cached.energy(h3_ts_guess), later_hessian])
    assert errors == [None, None]
    # An energy run cannot give a Hessian, so both run.
    assert slow.calls == Counter({"energy": 1, "hessian": 1})


def test_leader_uses_a_result_stored_in_the_meantime(h3_ts_guess):
    counter = CallCounter(LEPSEngine())
    cached = CachedEngine(counter, MemoryStore())
    stored = cached.energy(h3_ts_guess)
    counter.calls.clear()
    lookups = []
    real_lookup = cached.lookup

    def first_misses(mol, derivatives):
        lookups.append(derivatives)
        return None if len(lookups) == 1 else real_lookup(mol, derivatives)

    cached.lookup = first_misses  # type: ignore[method-assign]
    assert cached.energy(h3_ts_guess) == stored
    assert sum(counter.calls.values()) == 0
    assert len(lookups) == 2
