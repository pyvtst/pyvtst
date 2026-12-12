"""The ``runner`` argument of the program engines and optimizers."""

import threading
from collections.abc import Callable
from typing import Any

import pytest

from pyvtst import Molecule
from pyvtst.engines import GaussianEngine, OrcaEngine
from pyvtst.optimizers import GaussianOptimizer, OrcaOptimizer
from pyvtst.programs import LocalRunner, Runner
from pyvtst.programs import runners as runners_module

BUILDERS: dict[str, Callable[..., Any]] = {
    "gaussian-engine": lambda **kw: GaussianEngine("HF", "STO-3G", **kw),
    "orca-engine": lambda **kw: OrcaEngine("HF", "STO-3G", **kw),
    "gaussian-optimizer": lambda **kw: GaussianOptimizer(**kw),
    "orca-optimizer": lambda **kw: OrcaOptimizer(**kw),
}


@pytest.fixture(params=sorted(BUILDERS))
def build(request, fake_gaussian, fake_orca):
    return BUILDERS[request.param]


def test_default_runner_is_local(build):
    assert isinstance(build()._settings.runner, LocalRunner | type(None))


def test_runner_is_kept(build):
    runner = LocalRunner()
    assert build(runner=runner)._settings.runner is runner


def test_not_a_runner(build):
    with pytest.raises(TypeError, match="runner"):
        build(runner="htcondor")


@pytest.mark.parametrize("name", ["gaussian-engine", "orca-engine"])
def test_runner_is_not_in_the_level(name, fake_gaussian, fake_orca):
    plain = BUILDERS[name]()
    other = BUILDERS[name](runner=LocalRunner())
    assert plain.level == other.level


@pytest.mark.parametrize("name", ["gaussian-optimizer", "orca-optimizer"])
def test_runner_is_not_in_the_key(name, fake_gaussian, fake_orca):
    assert BUILDERS[name]().key() == BUILDERS[name](runner=LocalRunner()).key()


def test_local_runner_is_a_runner():
    assert isinstance(LocalRunner(), Runner)
    assert runners_module.LocalRunner is LocalRunner


def test_concurrent_local_jobs(fake_gaussian, tmp_path):
    engine = GaussianEngine("HF", "STO-3G", workdir=tmp_path / "jobs")
    mols = [
        Molecule(
            ["H", "H"],
            [[0.0, 0.0, 0.0], [1.6 + 0.1 * i, 0.0, 0.0]],
            name=f"H2-{i}",
            units="bohr",
        )
        for i in range(4)
    ]
    energies: dict[int, float] = {}

    def work(i):
        energies[i] = engine.compute(mols[i], derivatives="energy").energy

    threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(energies) == 4
    assert len(list((tmp_path / "jobs").iterdir())) == 4
    for i, mol in enumerate(mols):
        assert energies[i] == engine.compute(mol, derivatives="energy").energy
