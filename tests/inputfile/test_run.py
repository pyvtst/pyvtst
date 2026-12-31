"""Running input files on the LEPS engine."""

import numpy as np
import pytest

import pyvtst.inputfile.build as build
from pyvtst import ArrheniusFit, Molecule, RateResult, Reaction
from pyvtst.inputfile import load, run
from pyvtst.inputfile.build import execute
from pyvtst.io import from_zmatrix
from pyvtst.ports import ConvergenceError
from tests.inputfile.conftest import (
    H3_INPUT,
    PRODUCTS,
    CountingLEPS,
    ExactOptimizer,
    dual_level_text,
    high_level_engine,
    leps_registry,
)


def with_rates(rates):
    return H3_INPUT.replace('[[rates]]\nT = [300, 1000]\ntunneling = "eckart"\n', rates)


def direct_reaction(engine):
    """The H3_INPUT reaction built with the Python API."""
    h2 = Molecule(
        ["H", "H"], [[0.0, 0.0, 0.0], [1.8, 0.0, 0.0]], name="H2", units="bohr"
    )
    h = Molecule(["H"], [[0.0, 0.0, 0.0]], mult=2, name="H", units="bohr")
    ts = Molecule(
        ["H", "H", "H"],
        [[-1.6, 0.0, 0.0], [0.0, 0.0, 0.0], [1.9, 0.0, 0.0]],
        mult=2,
        name="H3",
        units="bohr",
    )
    return Reaction([h2, h], ts, engine, optimizer=ExactOptimizer())


def test_registered_test_adapter_runs(write, registry, leps):
    results = run(write(H3_INPUT), registry=registry)
    assert len(results) == 1
    assert isinstance(results[0], RateResult)
    assert list(results[0].T) == [300.0, 1000.0]
    assert results[0].tunneling == "eckart"
    assert leps.calls > 0


def test_same_numbers_as_the_python_api(write, registry):
    (result,) = run(write(H3_INPUT), registry=registry)
    direct = direct_reaction(CountingLEPS()).rates([300, 1000], tunneling="eckart")
    assert isinstance(result, RateResult)
    np.testing.assert_array_equal(result.k, direct.k)
    np.testing.assert_array_equal(result.kappa, direct.kappa)


def test_arrhenius_fits_are_recorded(write, registry):
    rates = (
        "[[rates]]\nT = [300, 1000]\n\n"
        "[[rates]]\nT = { start = 300, stop = 1000, step = 100 }\n"
        'arrhenius = "modified"\n'
    )
    log = execute(load(write(with_rates(rates)), registry), registry)
    assert log.exception is None
    no_fit, fit = log.fits
    assert no_fit is None
    assert isinstance(fit, ArrheniusFit)
    assert fit.model == "modified"
    assert fit.units == log.results[1].units
    np.testing.assert_allclose(fit(log.results[1].T), log.results[1].k, rtol=0.05)


def test_failed_fit_keeps_the_job_and_later_jobs(write, registry):
    rates = (
        '[[rates]]\nT = [2, 3, 4, 300]\narrhenius = "modified"\n\n'
        "[[rates]]\nT = [300, 1000]\n"
    )
    log = execute(load(write(with_rates(rates)), registry), registry)
    assert log.exception is None
    assert len(log.results) == 2
    assert log.fits[0] == "k: values must be finite and > 0, got 0, 0"
    assert log.fits[1] is None


def test_several_jobs_share_the_work(write, registry, leps):
    rates = (
        '[[rates]]\nT = [300, 1000]\ntheory = "tst"\ntunneling = "eckart"\n\n'
        '[[rates]]\nT = [300, 1000]\ntheory = "cvt"\ntunneling = "sct"\n'
    )
    with pytest.warns(UserWarning, match="the path ends"):
        results = run(write(with_rates(rates)), registry=registry)
    rate_results = [r for r in results if isinstance(r, RateResult)]
    assert [(r.theory, r.tunneling) for r in rate_results] == [
        ("tst", "eckart"),
        ("cvt", "sct"),
    ]

    engine = CountingLEPS()
    rxn = direct_reaction(engine)
    rxn.optimize()
    path = rxn.compute_mep()
    rxn.rates([300, 1000], "tst", "eckart")
    with pytest.warns(UserWarning, match="the path ends"):
        direct = rxn.rates([300, 1000], "cvt", "sct", path=path)
    assert leps.calls == engine.calls
    # Path tunneling sums in BLAS, which can differ in the last bit between runs.
    np.testing.assert_allclose(results[1].k, direct.k, rtol=1e-12)


def test_wider_path_for_cvt(write, registry):
    text = with_rates(
        "[mep]\ns_min = -1.0\ns_max = 1.0\nds = 0.02\n\n"
        '[[rates]]\nT = 300\ntheory = "cvt"\n'
    )
    log = execute(load(write(text), registry), registry)
    assert log.exception is None
    assert log.path is not None
    assert log.path.s[0] == pytest.approx(-1.0)
    assert log.path.s[-1] == pytest.approx(1.0)
    assert isinstance(log.results[0], RateResult)
    cvt = log.results[0].cvt
    assert cvt is not None
    assert cvt.s[0] == pytest.approx(-1.0)
    assert cvt.s[-1] == pytest.approx(1.0)


def test_path_defaults_without_the_section(write, registry):
    log = execute(
        load(write(with_rates('[[rates]]\nT = 300\ntunneling = "zct"\n')), registry),
        registry,
    )
    assert log.exception is None
    assert log.path is not None
    assert log.path.s[0] == pytest.approx(-0.5)
    assert log.path.s[-1] == pytest.approx(0.5)
    assert (log.path.method, log.path.ds) == ("lqa", 0.01)


def test_internal_coordinates_and_path_without_path_jobs(write, registry):
    body = 'internals = [["bond", 0, 1], ["bond", 1, 2], ["linear_bend", 0, 1, 2]]'
    text = with_rates(f"[mep]\nds = 0.05\n{body}\n\n[[rates]]\nT = 300\n")
    log = execute(load(write(text), registry), registry)
    assert log.exception is None
    assert log.path is not None
    assert log.path.internals == (
        ("bond", 0, 1),
        ("bond", 1, 2),
        ("linear_bend", 0, 1, 2),
    )
    assert isinstance(log.results[0], RateResult)
    assert log.results[0].theory == "tst"


def test_explicit_no_tunneling(write, registry):
    (result,) = run(
        write(with_rates('[[rates]]\nT = [300, 600]\ntunneling = "none"\n')),
        registry=registry,
    )
    assert isinstance(result, RateResult)
    assert result.tunneling is None
    np.testing.assert_array_equal(result.kappa, [1.0, 1.0])


def test_calculation_error_is_raised_after_the_report(write, tmp_path, leps):
    registry = leps_registry(leps)
    text = H3_INPUT.replace('type = "exact"', 'type = "exact"\nfail_saddle = true')
    output = tmp_path / "out" / "h3.out"
    with pytest.raises(ConvergenceError, match="H3"):
        run(write(text), output=output, registry=registry)
    assert (
        output.read_text()
        .rstrip()
        .splitlines()[-1]
        .startswith("pyvtst stopped with an error:")
    )


def test_warnings_are_recorded(write, registry):
    text = H3_INPUT.replace('name = "H3"\nmult = 2', 'name = "H3"\nmult = 4')
    log = execute(load(write(text), registry), registry)
    assert log.exception is None
    assert any("total spin is not conserved" in w for w in log.warnings)


def test_default_optimizer(write, registry):
    pytest.importorskip("geometric")
    text = H3_INPUT.replace('[optimizer]\ntype = "exact"\n', "")
    (result,) = run(write(text), registry=registry)
    direct = direct_reaction(CountingLEPS()).rates([300, 1000], tunneling="eckart")
    np.testing.assert_allclose(result.k, direct.k, rtol=1e-3)


# Dual level


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_two_leps_engines_run_dual_level(write):
    low, high = CountingLEPS(), high_level_engine()
    registry = leps_registry(low, high)
    rates = '[[rates]]\nT = [300, 1000]\ntheory = "cvt"\nhigh_level_points = 2\n'
    (result,) = run(write(dual_level_text(rates)), registry=registry)
    assert isinstance(result, RateResult)
    assert result.dual_level is not None
    assert high.calls > 0

    direct_high = high_level_engine()
    rxn = direct_reaction(CountingLEPS())
    rxn = Reaction(
        rxn.reactants,
        rxn.ts,
        CountingLEPS(),
        products=(
            Molecule(
                ["H", "H"], [[0.0, 0.0, 0.0], [1.8, 0.0, 0.0]], name="H2", units="bohr"
            ),
            Molecule(["H"], [[0.0, 0.0, 0.0]], mult=2, name="H", units="bohr"),
        ),
        optimizer=ExactOptimizer(),
        high_level=direct_high,
    )
    direct = rxn.rates([300, 1000], "cvt", high_level_points=2)
    assert high.calls == direct_high.calls
    np.testing.assert_allclose(result.k, direct.k, rtol=1e-12)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_user_given_ispe_range_reaches_the_result(write):
    registry = leps_registry(CountingLEPS(), high_level_engine())
    rates = '[[rates]]\nT = 300\ntheory = "cvt"\nispe_range = 0.8\n'
    (result,) = run(write(dual_level_text(rates)), registry=registry)
    assert isinstance(result, RateResult)
    assert result.dual_level is not None
    assert result.dual_level.correction is not None
    assert result.dual_level.correction.length == pytest.approx(0.8)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_jobs_share_high_level_energies(write):
    low, high = CountingLEPS(), high_level_engine()
    registry = leps_registry(low, high)
    one = '[[rates]]\nT = 300\ntheory = "cvt"\nhigh_level_points = 2\n'
    run(write(dual_level_text(one)), registry=registry)
    single = high.calls
    two = one + "\n" + one.replace("T = 300", "T = 500")
    high.calls = 0
    run(write(dual_level_text(two), "two.toml"), registry=registry)
    assert high.calls == single


def test_zmatrix_transition_state_gives_the_rates_of_its_coordinates(write, registry):
    ts = from_zmatrix("H\nH 1 1.6\nH 2 1.9 1 180", mult=2, units="bohr")
    xyz = "\n".join(
        f"H {float(x)!r} {float(y)!r} {float(z)!r}" for x, y, z in ts.coords
    )
    zmatrix_text = H3_INPUT.replace(
        'xyz = """\nH -1.6 0.0 0.0\nH  0.0 0.0 0.0\nH  1.9 0.0 0.0\n"""',
        'zmatrix = """\nH\nH 1 1.6\nH 2 1.9 1 180\n"""',
    )
    xyz_text = H3_INPUT.replace("H -1.6 0.0 0.0\nH  0.0 0.0 0.0\nH  1.9 0.0 0.0", xyz)
    assert zmatrix_text != H3_INPUT != xyz_text
    (from_z,) = run(write(zmatrix_text, "z.toml"), registry=registry)
    (from_xyz,) = run(write(xyz_text, "x.toml"), registry=registry)
    np.testing.assert_array_equal(from_z.k, from_xyz.k)


@pytest.fixture
def seen_rules(monkeypatch):
    """The ``imaginary_modes`` keyword of each call of ``Reaction.rates``."""
    seen = []
    rates = Reaction.rates

    def spy(self, *args, **kwargs):
        seen.append(kwargs.get("imaginary_modes"))
        return rates(self, *args, **kwargs)

    monkeypatch.setattr(Reaction, "rates", spy)
    return seen


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_rule_for_imaginary_modes_reaches_the_calculation(write, registry, seen_rules):
    jobs = (
        '[[rates]]\nT = 300\ntunneling = "sct"\nimaginary_modes = "exclude"\n\n'
        '[[rates]]\nT = 300\ntunneling = "sct"\n'
    )
    run(write(with_rates(jobs)), registry=registry)
    assert seen_rules == ["exclude", None]


@pytest.fixture
def seen_jobs(monkeypatch):
    """The ``jobs`` value of each Reaction that a run builds."""
    seen = []

    def spy(*args, **kwargs):
        seen.append(kwargs.get("jobs"))
        return Reaction(*args, **kwargs)

    monkeypatch.setattr(build, "Reaction", spy)
    return seen


def test_jobs_from_the_file(write, registry, seen_jobs):
    run(write("jobs = 2\n" + H3_INPUT), registry=registry)
    assert seen_jobs == [2]


def test_jobs_from_the_call(write, registry, seen_jobs):
    run(write("jobs = 2\n" + H3_INPUT), registry=registry, jobs=8)
    assert seen_jobs == [8]


@pytest.mark.parametrize("bad", [0, True, 1.5])
def test_invalid_jobs_from_the_call(write, registry, bad):
    with pytest.raises(ValueError, match="jobs"):
        run(write(H3_INPUT), registry=registry, jobs=bad)


# Electronic levels


def with_levels(value):
    """H3_INPUT with ``electronic_levels`` on the H atom."""
    atom = 'name = "H"\nmult = 2\n'
    assert atom in H3_INPUT
    return H3_INPUT.replace(atom, f"{atom}electronic_levels = {value}\n")


def test_levels_give_the_same_numbers_as_the_python_api(write, registry):
    (result,) = run(write(with_levels("[[2, -70.0], [2, 70.0]]")), registry=registry)
    direct = direct_reaction(CountingLEPS())
    h2, h = direct.reactants
    split = Reaction(
        [h2, h.replace(electronic_levels=[(2, -70.0), (2, 70.0)])],
        direct.ts,
        CountingLEPS(),
        optimizer=ExactOptimizer(),
    )
    np.testing.assert_array_equal(
        result.k, split.rates([300, 1000], tunneling="eckart").k
    )


def test_report_lists_the_levels_of_the_species_that_has_them(
    write, tmp_path, registry
):
    output = tmp_path / "h3.out"
    run(
        write(with_levels("[[2, -70.0], [2, 70.0]]")),
        output=output,
        registry=registry,
    )
    text = output.read_text()
    block = (
        "  electronic levels (degeneracy, energy in cm^-1):\n"
        "    2       -70.000\n"
        "    2        70.000\n"
    )
    assert text.count(block) == 1
    assert text.index("reactant 'H'") < text.index(block)
    assert text.index(block) < text.index("transition state 'H3'")


def test_report_without_levels_has_no_line_about_them(write, tmp_path, registry):
    output = tmp_path / "h3.out"
    run(write(H3_INPUT), output=output, registry=registry)
    assert "electronic level" not in output.read_text()


def test_report_lists_the_levels_of_the_other_species(write, tmp_path, registry):
    text = H3_INPUT.replace(
        'name = "H3"\n', 'name = "H3"\nelectronic_levels = [[2, 11.0]]\n'
    )
    text = text.replace("[[rates]]", PRODUCTS.lstrip() + "\n[[rates]]")
    text = text.replace(
        "[products.p2]\n", "[products.p2]\nelectronic_levels = [[2, 22.0]]\n"
    )
    output = tmp_path / "h3.out"
    run(write(text), output=output, registry=registry)
    report = output.read_text()
    assert report.count("electronic levels") == 2
    ts, first, second = (
        report.index(s) for s in ("transition state 'H3'", "11.000\n", "22.000\n")
    )
    assert ts < first < report.index("product 'H2'") < second
