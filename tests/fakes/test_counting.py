import pytest

from tests.fakes.counting import CallCounter
from tests.fakes.leps import LEPSEngine, collinear_h3


def test_each_level_is_counted():
    engine = CallCounter(LEPSEngine())
    mol = collinear_h3(1.6, 1.9)
    engine.energy(mol)
    engine.gradient(mol)
    engine.hessian(mol)
    engine.compute(mol, derivatives="gradient")
    assert engine.calls == {"energy": 1, "gradient": 2, "hessian": 1}


def test_results_are_the_wrapped_results():
    inner = LEPSEngine()
    mol = collinear_h3(1.6, 1.9)
    assert CallCounter(inner).energy(mol) == pytest.approx(inner.energy(mol))


def test_level_is_the_wrapped_level():
    inner = LEPSEngine(k=0.2)
    assert CallCounter(inner).level == inner.level
