import re
import threading

import numpy as np
import pytest

pyscf = pytest.importorskip("pyscf")
from pyscf import cc, scf  # noqa: E402

from pyvtst import Molecule  # noqa: E402
from pyvtst.core.finite_difference import fd_hessian  # noqa: E402
from pyvtst.engines import PySCFEngine  # noqa: E402
from pyvtst.ports import EngineError  # noqa: E402


@pytest.fixture
def water():
    return Molecule(
        ["O", "H", "H"],
        [[0.0, 0.0, 0.22], [0.0, 1.43, -0.89], [0.0, -1.43, -0.89]],
        name="water",
        units="bohr",
    )


@pytest.fixture
def hydroxyl():
    return Molecule(
        ["O", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.83]], mult=2, units="bohr"
    )


def test_level_reflects_result_affecting_settings():
    level = PySCFEngine("B3LYP", "def2-SVP", grid_level=4).level
    assert level.method == "b3lyp"
    assert level.basis == "def2-svp"
    assert dict(level.options)["grid_level"] == 4
    assert set(dict(level.options)) == {
        "reference",
        "hessian",
        "conv_tol",
        "grid_level",
    }


def test_grid_level_only_for_dft():
    assert "grid_level" not in dict(PySCFEngine("HF", "sto-3g").level.options)


def test_level_records_resolved_hessian_mode():
    auto = PySCFEngine("HF", "sto-3g")
    assert auto.level == PySCFEngine("HF", "sto-3g", hessian="analytic").level
    assert dict(auto.level.options)["hessian"] == "analytic"
    mp2 = PySCFEngine("MP2", "sto-3g")
    assert mp2.level == PySCFEngine("MP2", "sto-3g", hessian="fd").level
    assert dict(mp2.level.options)["hessian"] == "fd"


def test_fd_step_only_in_level_for_fd_hessians():
    assert (
        PySCFEngine("HF", "sto-3g", fd_step=1e-3).level
        == PySCFEngine("HF", "sto-3g").level
    )
    assert (
        PySCFEngine("HF", "sto-3g", hessian="fd", fd_step=1e-3).level
        != PySCFEngine("HF", "sto-3g", hessian="fd").level
    )


def test_performance_settings_excluded():
    a = PySCFEngine("HF", "sto-3g", max_memory_mb=1000, max_cycle=200, verbose=True)
    b = PySCFEngine("HF", "sto-3g", max_memory_mb=8000)
    assert a.level == b.level


def test_unknown_method():
    with pytest.raises(ValueError, match="NOT-A-FUNCTIONAL"):
        PySCFEngine("NOT-A-FUNCTIONAL", "sto-3g")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"reference": "rohf"}, "reference"),
        ({"hessian": "magic"}, "hessian"),
        ({"fd_step": 0.0}, "fd_step"),
        ({"max_cycle": 0}, "max_cycle"),
        ({"max_memory_mb": 0}, "max_memory_mb"),
    ],
)
def test_invalid_settings(kwargs, match):
    with pytest.raises(ValueError, match=match):
        PySCFEngine("HF", "sto-3g", **kwargs)


def test_memory_defaults_to_pyscf_setting(water, monkeypatch):
    # Mole.max_memory holds PySCF's default, read from PYSCF_MAX_MEMORY.
    monkeypatch.setattr(pyscf.gto.Mole, "max_memory", 1234)
    assert PySCFEngine("HF", "sto-3g")._build(water).max_memory == 1234


def test_explicit_memory_overrides_pyscf_setting(water):
    engine = PySCFEngine("HF", "sto-3g", max_memory_mb=1500)
    assert engine._build(water).max_memory == 1500


def test_closed_shell_uses_restricted(water):
    mf, _ = PySCFEngine("HF", "sto-3g")._run(water)
    assert isinstance(mf, scf.hf.RHF)


def test_open_shell_uses_unrestricted(hydroxyl):
    mf, _ = PySCFEngine("HF", "sto-3g")._run(hydroxyl)
    assert isinstance(mf, scf.uhf.UHF)


def test_forced_unrestricted_singlet(water):
    mf, _ = PySCFEngine("HF", "sto-3g", reference="unrestricted")._run(water)
    assert isinstance(mf, scf.uhf.UHF)


def test_restricted_doublet_rejected(hydroxyl):
    with pytest.raises(ValueError, match="multiplicity"):
        PySCFEngine("HF", "sto-3g", reference="restricted").energy(hydroxyl)


def test_analytic_hessian_for_hf(water):
    engine = PySCFEngine("HF", "sto-3g")
    numeric = fd_hessian(
        lambda x: engine.gradient(water.replace(coords=x)), water.coords
    )
    np.testing.assert_allclose(engine.hessian(water), numeric, rtol=0, atol=1e-4)


@pytest.mark.parametrize("method", ["HF", "PBE"])
def test_analytic_hessian_for_open_shell(method, h3_ts_guess):
    analytic = PySCFEngine(method, "sto-3g").hessian(h3_ts_guess)
    fd = PySCFEngine(method, "sto-3g", hessian="fd").hessian(h3_ts_guess)
    np.testing.assert_allclose(analytic, fd, rtol=0, atol=1e-4)


def test_finite_difference_fallback_for_mp2(water):
    hess = PySCFEngine("MP2", "sto-3g").hessian(water)
    assert hess.shape == (9, 9)
    np.testing.assert_allclose(hess, hess.T, rtol=0, atol=1e-12)


def test_mp2_energy_below_hf(water):
    assert PySCFEngine("MP2", "sto-3g").energy(water) < PySCFEngine(
        "HF", "sto-3g"
    ).energy(water)


def test_analytic_requested_but_unavailable():
    with pytest.raises(ValueError, match="MP2"):
        PySCFEngine("MP2", "sto-3g", hessian="analytic")


def test_gradient_points_uphill():
    h2 = Molecule(["H", "H"], [[0.0, 0.0, 0.0], [1.6, 0.0, 0.0]], units="bohr")
    grad = PySCFEngine("HF", "sto-3g").gradient(h2)
    assert grad[1, 0] > 0
    assert grad[0, 0] == pytest.approx(-grad[1, 0])


def test_non_converged_scf_is_an_error(water):
    engine = PySCFEngine("HF", "sto-3g", max_cycle=1)
    with pytest.raises(EngineError, match=re.escape(engine.level.key())) as excinfo:
        engine.energy(water)
    assert "water" in str(excinfo.value)


@pytest.mark.filterwarnings("ignore:Basis may be available:UserWarning")
def test_element_missing_from_basis():
    potassium = Molecule(["K"], [[0.0, 0.0, 0.0]], mult=2, units="bohr")
    with pytest.raises(ValueError, match="cannot describe K"):
        PySCFEngine("HF", "cc-pvdz").energy(potassium)


# --- coupled cluster ----------------------------------------------------------


@pytest.fixture
def h2():
    return Molecule(
        ["H", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]], name="H2", units="bohr"
    )


def test_coupled_cluster_level():
    level = PySCFEngine("CCSD(T)", "cc-pVDZ", frozen_core=True).level
    assert (level.method, level.basis) == ("ccsd(t)", "cc-pvdz")
    options = dict(level.options)
    assert options["frozen_core"] is True
    assert set(options) == {"reference", "frozen_core", "conv_tol"}


def test_frozen_core_is_part_of_the_coupled_cluster_level():
    assert (
        PySCFEngine("CCSD", "sto-3g").level
        != PySCFEngine("CCSD", "sto-3g", frozen_core=True).level
    )


def test_existing_levels_have_no_frozen_core():
    level = PySCFEngine("MP2", "sto-3g").level
    assert "frozen_core" not in dict(level.options)
    assert level.key() == (
        "mp2/sto-3g?conv_tol=f:1e-10&fd_step=f:0.005&hessian=s:fd&reference=s:auto"
    )


def test_frozen_core_without_coupled_cluster():
    with pytest.raises(ValueError, match="frozen_core"):
        PySCFEngine("MP2", "sto-3g", frozen_core=True)


@pytest.mark.parametrize("hessian", ["analytic", "fd"])
def test_coupled_cluster_needs_the_auto_hessian_mode(hessian):
    with pytest.raises(ValueError, match="energies only"):
        PySCFEngine("CCSD(T)", "sto-3g", hessian=hessian)


@pytest.mark.parametrize("call", ["compute", "gradient", "hessian"])
def test_coupled_cluster_gives_no_gradient(h2, call):
    engine = PySCFEngine("CCSD(T)", "sto-3g")
    args = {"derivatives": "gradient"} if call == "compute" else {}
    with pytest.raises(ValueError, match="energies only"):
        getattr(engine, call)(h2, **args)


class FakeCCSD:
    """Stands in for pyscf.cc.CCSD, so no test runs a coupled-cluster calculation."""

    def __init__(self, mf, frozen=None, *, converged=True):
        self.mf, self.frozen, self.converged = mf, frozen, converged
        self.max_cycle = None
        self.e_tot = float("nan")

    def kernel(self):
        self.e_tot = self.mf.e_tot - 0.25

    def ccsd_t(self):
        return -0.125


@pytest.fixture
def fake_ccsd(monkeypatch):
    """Put FakeCCSD in place of pyscf.cc.CCSD and return the solvers it makes."""
    made = []

    def make(mf, frozen=None):
        made.append(FakeCCSD(mf, frozen))
        return made[-1]

    monkeypatch.setattr(cc, "CCSD", make)
    return made


@pytest.mark.parametrize(("method", "triples"), [("CCSD", 0.0), ("CCSD(T)", -0.125)])
def test_coupled_cluster_energy_on_the_hf_reference(h2, fake_ccsd, method, triples):
    hf = PySCFEngine("HF", "sto-3g").energy(h2)
    result = PySCFEngine(method, "sto-3g", max_cycle=40).compute(
        h2, derivatives="energy"
    )
    assert result.energy == pytest.approx(hf - 0.25 + triples, abs=1e-9)
    assert result.gradient is None
    assert result.hessian is None
    (solver,) = fake_ccsd
    assert isinstance(solver.mf, scf.hf.RHF)
    assert solver.mf.converged
    assert (solver.frozen, solver.max_cycle) == (None, 40)


def test_frozen_core_freezes_the_chemical_core(water, fake_ccsd):
    PySCFEngine("CCSD", "sto-3g", frozen_core=True).energy(water)
    assert fake_ccsd[0].frozen == 1


def test_coupled_cluster_not_converged(h2, monkeypatch):
    monkeypatch.setattr(
        cc, "CCSD", lambda mf, frozen=None: FakeCCSD(mf, frozen, converged=False)
    )
    with pytest.raises(EngineError, match="amplitudes did not converge for H2"):
        PySCFEngine("CCSD(T)", "sto-3g").energy(h2)


def test_calls_from_two_threads(water, hydroxyl):
    engine = PySCFEngine("HF", "STO-3G")
    serial = [engine.energy(water), engine.energy(hydroxyl)]
    found = {}

    def work(name, mol):
        found[name] = engine.energy(mol)

    threads = [
        threading.Thread(target=work, args=("water", water)),
        threading.Thread(target=work, args=("hydroxyl", hydroxyl)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert found["water"] == pytest.approx(serial[0], abs=1e-10)
    assert found["hydroxyl"] == pytest.approx(serial[1], abs=1e-10)
