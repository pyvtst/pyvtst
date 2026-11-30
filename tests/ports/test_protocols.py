import dataclasses

import numpy as np
import pytest

from pyvtst import Molecule
from pyvtst.ports import (
    ConvergenceError,
    Engine,
    EngineError,
    EngineResult,
    LevelOfTheory,
    OptimizationResult,
    Optimizer,
    check_derivatives,
)


class StubEngine:
    level = LevelOfTheory("stub", "none")

    def compute(self, mol, *, derivatives):
        n = 3 * mol.n_atoms
        return EngineResult(0.0, np.zeros((mol.n_atoms, 3)), np.zeros((n, n)))

    def energy(self, mol):
        return 0.0

    def gradient(self, mol):
        return np.zeros((mol.n_atoms, 3))

    def hessian(self, mol):
        return np.zeros((3 * mol.n_atoms, 3 * mol.n_atoms))


class NoHessian:
    level = LevelOfTheory("stub", "none")

    def compute(self, mol, *, derivatives):
        return EngineResult(0.0, np.zeros((mol.n_atoms, 3)))

    def energy(self, mol):
        return 0.0

    def gradient(self, mol):
        return np.zeros((mol.n_atoms, 3))


class NoCompute:
    level = LevelOfTheory("stub", "none")

    def energy(self, mol):
        return 0.0

    def gradient(self, mol):
        return np.zeros((mol.n_atoms, 3))

    def hessian(self, mol):
        return np.zeros((3 * mol.n_atoms, 3 * mol.n_atoms))


class Harmonic(Engine):
    """Implements only compute and inherits the other methods.

    ``parts`` names what each run returns besides the energy; ``None`` means
    exactly what was asked for.
    """

    level = LevelOfTheory("harmonic", "none")

    def __init__(self, parts=None):
        self.parts = parts
        self.runs: list[str] = []

    def compute(self, mol, *, derivatives):
        self.runs.append(derivatives)
        n = 3 * mol.n_atoms
        asked = {"energy": (), "gradient": ("gradient",)}.get(
            derivatives, ("gradient", "hessian")
        )
        parts = asked if self.parts is None else self.parts
        return EngineResult(
            float(np.sum(mol.coords**2)),
            2 * mol.coords if "gradient" in parts else None,
            np.eye(n) if "hessian" in parts else None,
        )


class StubOptimizer:
    def minimize(self, mol, engine):
        return OptimizationResult(mol, engine.energy(mol), 0)

    def saddle(self, mol, engine):
        return OptimizationResult(mol, engine.energy(mol), 0)

    def key(self):
        return "stub"


def test_stub_engine_satisfies_protocol():
    assert isinstance(StubEngine(), Engine)


def test_missing_hessian_fails_protocol():
    assert not isinstance(NoHessian(), Engine)


def test_missing_compute_fails_protocol():
    assert not isinstance(NoCompute(), Engine)


def test_subclass_inherits_wrappers_over_compute():
    engine = Harmonic()
    mol = Molecule(["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], units="bohr")
    assert isinstance(engine, Engine)
    assert engine.energy(mol) == 1.0
    np.testing.assert_array_equal(engine.gradient(mol), 2 * mol.coords)
    np.testing.assert_array_equal(engine.hessian(mol), np.eye(6))
    assert engine.runs == ["energy", "gradient", "hessian"]


def test_energy_request_asks_for_no_gradient():
    engine = Harmonic()
    mol = Molecule(["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], units="bohr")
    engine.energy(mol)
    assert engine.runs == ["energy"]


@pytest.mark.parametrize(
    ("parts", "call", "needle"),
    [((), "gradient", "no gradient"), (("gradient",), "hessian", "no hessian")],
)
def test_missing_part(parts, call, needle):
    mol = Molecule(["H"], [[0.0, 0.0, 0.0]], mult=2, units="bohr")
    with pytest.raises(ValueError, match=needle):
        getattr(Harmonic(parts=parts), call)(mol)


def test_more_than_asked_is_accepted():
    engine = Harmonic(parts=("gradient", "hessian"))
    mol = Molecule(["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], units="bohr")
    assert engine.energy(mol) == 1.0
    result = engine.compute(mol, derivatives="energy")
    assert result.gradient is not None
    assert result.hessian is not None


def test_require_returns_the_part():
    result = EngineResult(-1.0, np.ones((1, 3)))
    np.testing.assert_array_equal(result.require("gradient"), np.ones((1, 3)))
    with pytest.raises(ValueError, match="hessian: the engine returned no hessian"):
        result.require("hessian")


@pytest.mark.parametrize("value", ["energy", "gradient", "hessian"])
def test_accepted_derivatives(value):
    assert check_derivatives(value) == value


@pytest.mark.parametrize("value", ["Energy", "freq", None, 1])
def test_unknown_derivatives(value):
    with pytest.raises(ValueError, match="'energy', 'gradient' or 'hessian'"):
        check_derivatives(value)


def test_engine_result_is_immutable():
    result = EngineResult(0.0, np.zeros((1, 3)))
    assert result.hessian is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.energy = 1.0  # type: ignore[misc]


def test_stub_optimizer_satisfies_protocol():
    assert isinstance(StubOptimizer(), Optimizer)
    assert not isinstance(StubEngine(), Optimizer)


def test_optimization_result_is_immutable():
    mol = Molecule(["H"], [[0.0, 0.0, 0.0]], mult=2, units="bohr")
    result = OptimizationResult(mol, -0.5, 3)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.energy = 0.0  # type: ignore[misc]


def test_errors_are_runtime_errors():
    assert issubclass(EngineError, RuntimeError)
    assert issubclass(ConvergenceError, RuntimeError)


def test_convergence_error_carries_last_molecule():
    mol = Molecule(["H"], [[0.0, 0.0, 0.0]], mult=2, units="bohr")
    err = ConvergenceError("no luck", mol)
    assert err.last_molecule is mol
    assert str(err) == "no luck"
    assert ConvergenceError("no luck").last_molecule is None
