import dataclasses
import warnings

import numpy as np
import pytest

from pyvtst import (
    Molecule,
    MultiArrheniusFit,
    MultiChannelReaction,
    MultiChannelResult,
    RateResult,
    Reaction,
    fit_arrhenius,
)
from pyvtst.channels import _difference
from pyvtst.core.stationary import StationaryPoint
from pyvtst.engines import CachedEngine
from pyvtst.ports import Derivatives, Engine, EngineResult
from pyvtst.stores import MemoryStore
from tests.fakes.counting import CallCounter, GaugeEngine
from tests.fakes.leps import LEPSEngine
from tests.hhd import M_H, ExactOptimizer, channel, diatomic, h_atom, hd, ts

T2 = [300.0, 1000.0]
T5 = [300.0, 400.0, 600.0, 800.0, 1000.0]
HL_K = 0.2


def system(engine=None, store=None, **kwargs):
    """The H + HD system with the channels "h_end" and "d_end"."""
    engine = LEPSEngine() if engine is None else engine
    store = MemoryStore() if store is None else store
    out = MultiChannelReaction()
    out.add_channel("h_end", channel("h", engine, store, **kwargs))
    out.add_channel("d_end", channel("d", engine, store, **kwargs))
    return out


def quiet_rates(sys_, *args, **kwargs):
    """Rates with the short-path warnings of the default path left out."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*widen the path")
        warnings.filterwarnings("ignore", message=".*path ends")
        return sys_.rates(*args, **kwargs)


# H + HD helper


def test_two_different_transition_states():
    a = channel("h", LEPSEngine()).optimize().ts
    b = channel("d", LEPSEngine()).optimize().ts
    assert a.imaginary_frequency is not None
    assert b.imaginary_frequency is not None
    assert abs(a.imaginary_frequency - b.imaginary_frequency) > 10.0


# Channel collection


def test_two_channels_in_order():
    engine = CallCounter(LEPSEngine())
    sys_ = system(engine)
    assert sys_.names == ("h_end", "d_end")
    assert len(sys_) == 2
    assert isinstance(sys_["d_end"], Reaction)
    assert sys_["d_end"].ts.name == "H-D-H"
    assert sum(engine.calls.values()) == 0


def test_unknown_channel_name():
    with pytest.raises(KeyError, match="addition"):
        system()["addition"]


@pytest.mark.parametrize("name", ["2nd channel", "", "a b", 7])
def test_invalid_name(name):
    with pytest.raises(ValueError, match="starts with a letter"):
        MultiChannelReaction().add_channel(name, channel("h", LEPSEngine()))


def test_name_in_use():
    sys_ = MultiChannelReaction()
    sys_.add_channel("addition", channel("h", LEPSEngine()))
    with pytest.raises(ValueError, match="'addition'"):
        sys_.add_channel("addition", channel("d", LEPSEngine()))


def test_same_reaction_twice():
    rxn = channel("h", LEPSEngine())
    sys_ = MultiChannelReaction()
    sys_.add_channel("a", rxn)
    with pytest.raises(ValueError, match="channel 'a'"):
        sys_.add_channel("b", rxn)


def test_not_a_reaction():
    with pytest.raises(TypeError, match="Reaction"):
        MultiChannelReaction().add_channel("a", "not a reaction")  # type: ignore[arg-type]


# Shared settings of channels


def two(first, second):
    sys_ = MultiChannelReaction()
    sys_.add_channel("first", first)
    sys_.add_channel("second", second)
    return sys_


def test_reactants_in_another_order():
    first = channel("h", LEPSEngine())
    second = channel("d", LEPSEngine(), reactants=(hd(), h_atom()))
    assert two(first, second).names == ("first", "second")


def test_different_reactant():
    first = channel("h", LEPSEngine())
    h2 = diatomic((M_H, M_H), "H2", sigma=2)
    second = channel("d", LEPSEngine(), reactants=(h2, h_atom()))
    with pytest.raises(ValueError, match=r"'second'.*reactants.*'first'"):
        two(first, second)


def test_chiral_reactant_in_one_channel_only():
    first = channel("h", LEPSEngine())
    chiral_hd = hd().replace(optical_isomers=2)
    second = channel("d", LEPSEngine(), reactants=(chiral_hd, h_atom()))
    with pytest.raises(ValueError, match="reactants"):
        two(first, second)


def test_different_scale_factor():
    first = channel("h", LEPSEngine(), freq_scale=1.0)
    second = channel("d", LEPSEngine(), freq_scale=0.95)
    with pytest.raises(ValueError, match=r"1\.0 against|0\.95 against"):
        two(first, second)


def test_different_level_of_theory():
    first = channel("h", LEPSEngine())
    second = channel("d", LEPSEngine(k=HL_K))
    with pytest.raises(ValueError, match="engine level"):
        two(first, second)


def test_high_level_in_one_channel_only():
    first = channel("h", LEPSEngine(), high_level=LEPSEngine(k=HL_K))
    second = channel("d", LEPSEngine())
    with pytest.raises(ValueError, match="high-level engine"):
        two(first, second)


def test_different_high_level_engines():
    first = channel("h", LEPSEngine(), high_level=LEPSEngine(k=HL_K))
    second = channel("d", LEPSEngine(), high_level=LEPSEngine(k=0.3))
    with pytest.raises(ValueError, match=r"high-level engine.*against"):
        two(first, second)


def test_different_number_of_reactants():
    first = channel("h", LEPSEngine())
    second = channel("d", LEPSEngine(), reactants=(ts("d").replace(name="H3"),))
    with pytest.raises(ValueError, match=r"'second'.*reactants.*'first'"):
        two(first, second)


def test_different_transition_state_optical_isomers_are_allowed():
    first = channel("h", LEPSEngine())
    second = Reaction(
        [hd(), h_atom()],
        ts("d", optical_isomers=2),
        LEPSEngine(),
        optimizer=ExactOptimizer(),
    )
    assert len(two(first, second)) == 2


# Multi-channel rate calculation


def test_shared_options():
    total = quiet_rates(system(), T2, theory="cvt")
    for name, end in (("h_end", "h"), ("d_end", "d")):
        direct = quiet_rates_direct(channel(end, LEPSEngine()), T2, theory="cvt")
        np.testing.assert_allclose(total.channels[name].k, direct.k, rtol=1e-12)
        assert total.channels[name].theory == "cvt"


def quiet_rates_direct(rxn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*widen the path")
        return rxn.rates(*args, **kwargs)


def test_options_for_one_channel():
    total = quiet_rates(
        system(),
        300.0,
        theory="cvt",
        tunneling="sct",
        overrides={"d_end": {"theory": "tst", "tunneling": "eckart"}},
    )
    h, d = total.channels["h_end"], total.channels["d_end"]
    assert (h.theory, h.tunneling) == ("cvt", "sct")
    assert (d.theory, d.tunneling) == ("tst", "eckart")


def test_path_for_one_channel():
    sys_ = system()
    p = sys_["h_end"].compute_mep(s_min=-1.0, s_max=1.0)
    total = quiet_rates(sys_, 300.0, theory="cvt", overrides={"h_end": {"path": p}})
    h, d = total.channels["h_end"].cvt, total.channels["d_end"].cvt
    assert h is not None
    assert d is not None
    assert h.s.min() < -0.6
    assert d.s.min() >= -0.5


def test_invalid_option_in_the_second_channel():
    engine = CallCounter(LEPSEngine())
    sys_ = system(engine)
    with pytest.raises(ValueError, match=r"channel 'd_end'.*'tst'"):
        sys_.rates(300.0, overrides={"d_end": {"theory": "us"}})
    assert sum(engine.calls.values()) == 0


def test_unknown_channel_in_overrides():
    with pytest.raises(ValueError, match=r"'addition'.*'h_end', 'd_end'"):
        system().rates(300.0, overrides={"addition": {"theory": "cvt"}})


def test_unknown_option_in_overrides():
    with pytest.raises(ValueError, match="'temperature'"):
        system().rates(300.0, overrides={"h_end": {"temperature": 300.0}})


def test_shared_high_level_points_skip_channels_without_a_path():
    sys_ = system(high_level=LEPSEngine(k=HL_K))
    total = quiet_rates(
        sys_,
        300.0,
        theory="cvt",
        high_level_points=2,
        overrides={"d_end": {"theory": "tst"}},
    )
    h = total.channels["h_end"].dual_level
    d = total.channels["d_end"]
    assert h is not None
    assert h.nodes_s is not None
    assert d.theory == "tst"


def test_high_level_points_for_a_channel_without_a_path():
    engine = CallCounter(LEPSEngine())
    sys_ = system(engine, high_level=LEPSEngine(k=HL_K))
    with pytest.raises(ValueError, match=r"channel 'd_end'.*high_level_points"):
        sys_.rates(
            300.0,
            theory="cvt",
            overrides={"d_end": {"theory": "tst", "high_level_points": 2}},
        )
    assert sum(engine.calls.values()) == 0


def test_shared_high_level_points_without_a_path_channel():
    sys_ = system(high_level=LEPSEngine(k=HL_K))
    with pytest.raises(ValueError, match="no channel needs a path"):
        sys_.rates(300.0, high_level_points=2)


def test_shared_rule_for_imaginary_modes(monkeypatch):
    seen = {}

    def spy(self, T, **kwargs):
        seen[self.ts.name] = kwargs["imaginary_modes"]
        return rates(self, T, **kwargs)

    rates = Reaction.rates
    sys_ = system()
    monkeypatch.setattr(Reaction, "rates", spy)
    quiet_rates(
        sys_,
        300.0,
        tunneling="zct",
        imaginary_modes="exclude",
        overrides={"d_end": {"tunneling": "eckart"}},
    )
    assert sorted(seen.values()) == ["exclude", "zero"]


def test_rule_for_imaginary_modes_of_one_channel():
    engine = CallCounter(LEPSEngine())
    sys_ = system(engine)
    with pytest.raises(ValueError, match=r"channel 'd_end'.*imaginary_modes"):
        sys_.rates(300.0, overrides={"d_end": {"imaginary_modes": "exclude"}})
    assert sum(engine.calls.values()) == 0


def test_shared_rule_without_a_tunneling_channel():
    with pytest.raises(ValueError, match=r"imaginary_modes.*no channel has it"):
        system().rates(300.0, theory="cvt", imaginary_modes="exclude")


def test_shared_high_level_points_without_a_high_level_engine():
    with pytest.raises(ValueError, match="high-level engine"):
        system().rates(300.0, theory="cvt", high_level_points=2)


def test_no_channels():
    with pytest.raises(ValueError, match="no channels"):
        MultiChannelReaction().rates(300.0)


# Reactant agreement after optimization


class CountingOptimizer(ExactOptimizer):
    def __init__(self, shift=0.0):
        super().__init__(shift)
        self.minimized = []

    def minimize(self, mol, engine):
        self.minimized.append(mol.name)
        return super().minimize(mol, engine)


def test_shared_store_optimizes_the_reactants_once():
    optimizer = CountingOptimizer()
    store = MemoryStore()
    sys_ = MultiChannelReaction()
    sys_.add_channel("h_end", channel("h", LEPSEngine(), store, optimizer))
    sys_.add_channel("d_end", channel("d", LEPSEngine(), store, optimizer))
    sys_.rates(300.0)
    # The reactant HD once for both channels, and each channel's product.
    assert sorted(optimizer.minimized) == ["DH", "H2", "HD"]


def test_different_optimizers_give_different_minima():
    sys_ = MultiChannelReaction()
    sys_.add_channel("h_end", channel("h", LEPSEngine()))
    sys_.add_channel(
        "d_end", channel("d", LEPSEngine(), optimizer=ExactOptimizer(shift=0.05))
    )
    with pytest.raises(ValueError, match=r"'d_end'.*'HD'.*'h_end'"):
        sys_.rates(300.0)


class OffsetLEPS(Engine):
    """A LEPS surface shifted in energy, with the level of the plain one."""

    def __init__(self, k, offset):
        self.inner = LEPSEngine(k=k)
        self.offset = offset

    @property
    def level(self):
        return self.inner.level

    def compute(self, mol, *, derivatives: Derivatives) -> EngineResult:
        result = self.inner.compute(mol, derivatives=derivatives)
        return EngineResult(
            energy=result.energy + self.offset,
            gradient=result.gradient,
            hessian=result.hessian,
        )


def test_dual_level_channels_and_high_level_reactant_check():
    sys_ = system(high_level=LEPSEngine(k=HL_K))
    total = quiet_rates(sys_, 300.0, theory="cvt")
    assert all(r.dual_level is not None for r in total.channels.values())

    leps_id = CachedEngine(LEPSEngine(), MemoryStore()).engine_id
    shifted = CachedEngine(OffsetLEPS(HL_K, 1e-4), MemoryStore(), engine_id=leps_id)
    sys2 = MultiChannelReaction()
    sys2.add_channel("h_end", channel("h", LEPSEngine(), high_level=LEPSEngine(k=HL_K)))
    sys2.add_channel("d_end", channel("d", LEPSEngine(), high_level=shifted))
    with pytest.raises(ValueError, match=r"'d_end'.*energies differ"):
        quiet_rates(sys2, 300.0)


def test_linear_and_bent_minima_differ_in_frequency_count():
    linear = Molecule(
        ["O", "C", "O"], [[0.0, 0.0, -1.16], [0.0, 0.0, 0.0], [0.0, 0.0, 1.16]]
    )
    bent = linear.replace(coords=[[0.0, 0.3, -1.1], [0.0, 0.0, 0.0], [0.0, 0.3, 1.1]])
    a = StationaryPoint(linear, -188.0, np.array([600.0, 600.0, 1300.0, 2300.0]))
    b = StationaryPoint(bent, -188.0, np.array([600.0, 1300.0, 2300.0]))
    assert _difference(a, b) == "4 and 3 frequencies"
    assert _difference(a, a) is None


# Duplicate transition states


def test_same_transition_state_in_two_channels():
    store = MemoryStore()
    sys_ = MultiChannelReaction()
    sys_.add_channel("a", channel("h", LEPSEngine(), store))
    sys_.add_channel("b", channel("h", LEPSEngine(), store))
    with pytest.warns(UserWarning, match=r"'a' and 'b'.*optical_isomers"):
        total = sys_.rates(300.0)
    np.testing.assert_allclose(total.k, 2.0 * total.channels["a"].k, rtol=1e-12)


def test_different_transition_states_give_no_duplicate_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        system().rates(300.0)


# MultiChannelResult


def test_sum_and_branching_ratios():
    total = system().rates(T2)
    assert isinstance(total, MultiChannelResult)
    k_sum = total.channels["h_end"].k + total.channels["d_end"].k
    np.testing.assert_allclose(total.k, k_sum, rtol=1e-12)
    np.testing.assert_allclose(
        total.branching["h_end"] + total.branching["d_end"], 1.0, rtol=1e-12
    )
    assert total.units == "cm^3 molecule^-1 s^-1"
    assert list(total.channels) == ["h_end", "d_end"]
    np.testing.assert_array_equal(total.T, T2)


def test_channel_details_stay_available():
    total = quiet_rates(system(), 300.0, theory="cvt", tunneling="sct")
    assert isinstance(total.channels["h_end"], RateResult)
    assert total.channels["h_end"].cvt is not None
    assert total.channels["h_end"].path_tunneling is not None


def test_read_only_result():
    total = system().rates(T2)
    with pytest.raises(ValueError, match="read-only"):
        total.k[0] = 1.0
    with pytest.raises(ValueError, match="read-only"):
        total.branching["h_end"][0] = 1.0
    with pytest.raises(TypeError):
        total.channels["new"] = total.channels["h_end"]
    with pytest.raises(AttributeError):
        total.k = np.zeros(2)


def test_results_with_other_temperatures():
    a = channel("h", LEPSEngine()).rates(T2)
    b = channel("d", LEPSEngine()).rates([300.0, 500.0])
    with pytest.raises(ValueError, match="temperatures"):
        MultiChannelResult._from_results({"a": a, "b": b})


def test_no_results():
    with pytest.raises(ValueError, match="at least one channel result"):
        MultiChannelResult._from_results({})


def test_results_with_other_units():
    a = channel("h", LEPSEngine()).rates(T2)
    b = dataclasses.replace(a, units="s^-1")
    with pytest.raises(ValueError, match=r"channel 'b': its unit 's\^-1'"):
        MultiChannelResult._from_results({"a": a, "b": b})


# Multi-channel table


def test_table_of_two_channels():
    lines = system().rates([300.0, 500.0, 1000.0]).table().splitlines()
    assert "cm^3 molecule^-1 s^-1" in lines[0]
    for head in ("k_h_end", "k_d_end", " k", "f_h_end", "f_d_end"):
        assert head in lines[1]
    assert len(lines) == 2 + 3


# Arrhenius fits of a MultiChannelResult


def test_fit_of_the_total():
    total = system().rates(T5)
    fit = total.fit_arrhenius("modified")
    direct = fit_arrhenius(total.T, total.k, "modified")
    assert (fit.A, fit.n, fit.Ea_kcal) == (direct.A, direct.n, direct.Ea_kcal)
    assert fit.units == total.units


def test_fit_of_each_channel():
    total = system().rates(T5)
    fits = total.fit_channels("modified")
    assert fits.names == ("h_end", "d_end")
    direct = total.channels["h_end"].fit_arrhenius("modified")
    assert (fits["h_end"].A, fits["h_end"].n, fits["h_end"].Ea_kcal) == (
        direct.A,
        direct.n,
        direct.Ea_kcal,
    )
    assert isinstance(fits, MultiArrheniusFit)
    rel = np.abs(fits(total.T) / total.k - 1.0)
    assert np.all(rel <= fits.max_rel_dev + 1e-15)


def test_channel_fit_warning_points_at_the_caller():
    total = system().rates([300.0, 400.0, 1000.0])
    with pytest.warns(UserWarning, match="Arrhenius fit") as caught:
        total.fit_channels("arrhenius")
    assert any(w.filename == __file__ for w in caught)


# Parallel channels


def test_parallel_channels_give_the_same_results():
    serial = quiet_rates(system(), T2, theory="cvt")
    parallel = quiet_rates(system_with_jobs(4), T2, theory="cvt")
    np.testing.assert_allclose(parallel.k, serial.k, rtol=1e-10)
    for name in serial.channels:
        np.testing.assert_allclose(
            parallel.channels[name].k, serial.channels[name].k, rtol=1e-10
        )


def system_with_jobs(jobs, engine=None, store=None, optimizer=None):
    engine = LEPSEngine() if engine is None else engine
    store = MemoryStore() if store is None else store
    out = MultiChannelReaction(jobs=jobs)
    out.add_channel("h_end", channel("h", engine, store, optimizer=optimizer))
    out.add_channel("d_end", channel("d", engine, store, optimizer=optimizer))
    return out


@pytest.mark.parametrize("bad", [0, -2, True, 1.5])
def test_invalid_channel_jobs(bad):
    with pytest.raises(ValueError, match="jobs"):
        MultiChannelReaction(jobs=bad)


@pytest.mark.filterwarnings("ignore:channels .* have the same transition state")
def test_limit_over_all_channels():
    engine = GaugeEngine(LEPSEngine())
    out = MultiChannelReaction(jobs=2)
    store = MemoryStore()
    for end, name in (("h", "a"), ("d", "b"), ("h", "c")):
        out.add_channel(name, channel(end, engine, store, jobs=8))
    quiet_rates(out, T2, theory="tst")
    assert 1 < engine.most <= 2


def test_shared_reactant_is_computed_once():
    class Counting(ExactOptimizer):
        def __init__(self):
            super().__init__()
            self.minimized = []

        def minimize(self, mol, engine):
            self.minimized.append(mol.name)
            return super().minimize(mol, engine)

    optimizer = Counting()
    quiet_rates(system_with_jobs(4, optimizer=optimizer), T2, theory="tst")
    assert optimizer.minimized.count("HD") == 1


def test_channel_jobs_do_not_apply_during_rates():
    engine = GaugeEngine(LEPSEngine())
    out = MultiChannelReaction()
    store = MemoryStore()
    out.add_channel("h_end", channel("h", engine, store, jobs=4))
    out.add_channel("d_end", channel("d", engine, store, jobs=4))
    quiet_rates(out, T2, theory="tst")
    assert engine.most == 1
    assert out["h_end"]._jobs == 4


# Electronic levels

SPLIT = [(2, -70.0), (2, 70.0)]


def split_h_atom():
    return h_atom().replace(electronic_levels=SPLIT)


def test_levels_in_one_channel_only():
    first = channel("h", LEPSEngine(), reactants=(split_h_atom(), hd()))
    second = channel("d", LEPSEngine())
    match = r"'second'.*reactants.*'first'.*\(different electronic_levels\)"
    with pytest.raises(ValueError, match=match):
        two(first, second)


def test_explicit_single_level_equals_no_levels():
    explicit = h_atom().replace(electronic_levels=[(2, 0.0)])
    first = channel("h", LEPSEngine(), reactants=(explicit, hd()))
    assert two(first, channel("d", LEPSEngine())).names == ("first", "second")


def test_different_levels_of_the_transition_states():
    first = channel("h", LEPSEngine(), guess=ts("h").replace(electronic_levels=SPLIT))
    assert two(first, channel("d", LEPSEngine())).names == ("first", "second")


@pytest.mark.parametrize(
    ("changes", "ratio"),
    [
        ({"electronic_levels": [(4, 0.0)]}, 2.0),
        ({"symmetry_number": 2}, 0.5),
        ({"optical_isomers": 2}, 2.0),
    ],
)
def test_same_guess_keeps_its_own_molecule(changes, ratio):
    engine, store = LEPSEngine(), MemoryStore()
    # Channels share computed species only when jobs > 1.
    sys_ = MultiChannelReaction(jobs=2)
    sys_.add_channel("first", channel("h", engine, store))
    guess = ts("h").replace(**changes)
    sys_.add_channel("second", channel("h", engine, store, guess=guess))
    with pytest.warns(UserWarning, match="same transition state"):
        result = quiet_rates(sys_, T2, theory="tst")
    for name, value in changes.items():
        if name == "electronic_levels":
            value = ((4, 0.0),)
        assert getattr(sys_["second"].optimize().ts.molecule, name) == value
    np.testing.assert_allclose(
        result.channels["second"].k, ratio * result.channels["first"].k, rtol=1e-10
    )
