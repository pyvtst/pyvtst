"""Input files with several channels, on the LEPS engine (H + HD)."""

import warnings

import numpy as np
import pytest

from pyvtst import Molecule, MultiChannelReaction, MultiChannelResult, Reaction
from pyvtst.inputfile import AdapterEntry, InputError, load, run
from pyvtst.inputfile.build import ChannelFits, execute
from pyvtst.stores import MemoryStore
from tests.hhd import M_D, M_H, ExactOptimizer
from tests.inputfile.conftest import (
    H3_INPUT,
    CountingLEPS,
    high_level_engine,
    leps_registry,
)

HHD_INPUT = f'''\
title = "H + HD on LEPS"

[engine]
type = "leps"

[optimizer]
type = "hhd"

[reactants.r1]
name = "H"
mult = 2
xyz = "H 0 0 0"

[reactants.r2]
name = "HD"
units = "bohr"
masses = [{M_H}, {M_D}]
xyz = """
H 0.0 0.0 0.0
H 1.8 0.0 0.0
"""

[channels.h_end.ts]
name = "H-H-D"
mult = 2
units = "bohr"
masses = [{M_H}, {M_H}, {M_D}]
xyz = """
H -1.6 0.0 0.0
H  0.0 0.0 0.0
H  1.9 0.0 0.0
"""

[channels.h_end.products.p1]
name = "H2"
units = "bohr"
symmetry_number = 2
xyz = """
H 0.0 0.0 0.0
H 1.8 0.0 0.0
"""

[channels.h_end.products.p2]
name = "D"
mult = 2
masses = [{M_D}]
xyz = "H 0 0 0"

[channels.d_end.ts]
name = "H-D-H"
mult = 2
units = "bohr"
masses = [{M_H}, {M_H}, {M_D}]
xyz = """
H -1.6 0.0 0.0
H  1.9 0.0 0.0
H  0.0 0.0 0.0
"""

[channels.d_end.products.p1]
name = "H"
mult = 2
xyz = "H 0 0 0"

[channels.d_end.products.p2]
name = "HD"
units = "bohr"
masses = [{M_H}, {M_D}]
xyz = """
H 0.0 0.0 0.0
H 1.8 0.0 0.0
"""

[[rates]]
T = [300, 1000]
'''

RATES = "[[rates]]\nT = [300, 1000]\n"


def hhd_registry(engine, high_level=None):
    return leps_registry(engine, high_level).with_optimizer(
        "hhd", AdapterEntry(fields=(), build=lambda options: ExactOptimizer())
    )


@pytest.fixture
def registry(leps):
    return hhd_registry(leps)


def with_rates(rates, text=HHD_INPUT):
    return text.replace(RATES, rates)


def errors(write, text, registry):
    with pytest.raises(InputError) as info:
        load(write(text, "hhd.toml"), registry)
    return "\n".join(info.value.errors)


def quiet_run(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*path ends")
        warnings.filterwarnings("ignore", message=".*widen")
        warnings.filterwarnings("ignore", message=".*TST is unreliable")
        return run(*args, **kwargs)


# Loading


def test_two_channels_load_in_file_order(write, registry):
    spec = load(write(HHD_INPUT, "hhd.toml"), registry)
    assert spec.ts is None
    assert spec.channels is not None
    assert [c.name for c in spec.channels] == ["h_end", "d_end"]
    assert spec.channels[0].products is not None
    assert [m.name for m in spec.channels[0].products] == ["H2", "D"]


def test_default_names_of_channel_molecules(write, registry):
    text = HHD_INPUT.replace('name = "H-H-D"\n', "").replace('name = "D"\n', "")
    spec = load(write(text, "hhd.toml"), registry)
    assert spec.channels is not None
    assert spec.channels[0].ts.name == "h_end.ts"
    assert spec.channels[0].products is not None
    assert spec.channels[0].products[1].name == "h_end.p2"


def test_chiral_transition_state_in_one_channel(write, registry):
    text = HHD_INPUT.replace(
        'name = "H-H-D"\n', 'name = "H-H-D"\noptical_isomers = 2\n'
    )
    spec = load(write(text, "hhd.toml"), registry)
    assert spec.channels is not None
    assert spec.channels[0].ts.optical_isomers == 2
    assert spec.channels[1].ts.optical_isomers == 1
    (chiral,) = quiet_run(write(text, "hhd.toml"), registry=registry)
    (plain,) = quiet_run(write(HHD_INPUT, "plain.toml"), registry=registry)
    np.testing.assert_allclose(
        chiral.channels["h_end"].k, 2.0 * plain.channels["h_end"].k, rtol=1e-12
    )
    np.testing.assert_allclose(chiral.channels["d_end"].k, plain.channels["d_end"].k)


def test_invalid_number_of_optical_isomers(write, registry):
    text = HHD_INPUT.replace(
        'name = "H-H-D"\n', 'name = "H-H-D"\noptical_isomers = 3\n'
    )
    message = errors(write, text, registry)
    assert "channels.h_end.ts.optical_isomers: must be 1 or 2" in message


def test_optical_isomers_in_a_single_reaction_file(write, leps):
    text = H3_INPUT.replace(
        '[ts]\nname = "H3"\n', '[ts]\nname = "H3"\noptical_isomers = 2\n'
    )
    spec = load(write(text), leps_registry(leps))
    assert spec.ts is not None
    assert spec.ts.optical_isomers == 2


def test_channel_without_a_transition_state(write, registry):
    text = HHD_INPUT + '\n[channels.addition.products.p1]\nxyz = "H 0 0 0"\n'
    message = errors(write, text, registry)
    assert "channels.addition.ts: missing required key" in message


def test_unbalanced_channel(write, registry):
    start = HHD_INPUT.index("[channels.d_end.ts]")
    end = HHD_INPUT.index("[channels.d_end.products.p1]")
    four_h = "H 0 0 0\\nH 1 0 0\\nH 2 0 0\\nH 3 0 0"
    block = f'[channels.d_end.ts]\nmult = 1\nxyz = "{four_h}"\n\n'
    text = HHD_INPUT[:start] + block + HHD_INPUT[end:]
    message = errors(write, text, registry)
    assert "channels.d_end.ts: element composition differs" in message


def test_invalid_channel_name(write, registry):
    text = HHD_INPUT.replace("[channels.d_end.", '[channels."2nd".')
    message = errors(write, text, registry)
    assert "channels.2nd: a channel name starts with a letter" in message


def test_empty_channels_table(write, registry):
    head = HHD_INPUT[: HHD_INPUT.index("[channels.h_end.ts]")]
    text = head + "[channels]\n\n" + RATES
    message = errors(write, text, registry)
    assert "channels: at least one channel is required" in message


def test_transition_state_and_channels_together(write, registry):
    text = HHD_INPUT + '\n[ts]\nmult = 2\nxyz = "H 0 0 0\\nH 1 0 0\\nH 2 0 0"\n'
    message = errors(write, text, registry)
    assert "ts: belongs in a channel table" in message


def test_neither_transition_state_nor_channels(write, registry):
    head = HHD_INPUT[: HHD_INPUT.index("[channels.h_end.ts]")]
    message = errors(write, head + RATES, registry)
    assert "ts: missing required key" in message
    assert "[channels.<name>]" in message


HIGH_LEVEL_INPUT = HHD_INPUT.replace(
    "[optimizer]", '[high_level]\ntype = "leps_hl"\n\n[optimizer]'
)
HEAD = HHD_INPUT[: HHD_INPUT.index("[channels.h_end.ts]")]


def test_channels_that_are_not_tables(write, registry):
    message = errors(write, "channels = 5\n" + HEAD + RATES, registry)
    assert "channels: expected a table, found an integer" in message
    assert "ts: missing required key" not in message


def test_channel_that_is_not_a_table(write, registry):
    text = "channels = { addition = 5 }\n" + HEAD + RATES
    message = errors(write, text, registry)
    assert "channels.addition: expected a table" in message


def test_channel_without_products(write, registry):
    end = HHD_INPUT.index("[channels.d_end.products.p1]")
    text = HHD_INPUT[:end] + RATES
    spec = load(write(text, "hhd.toml"), registry)
    assert spec.channels is not None
    assert spec.channels[1].products is None
    (result,) = quiet_run(write(text, "hhd.toml"), registry=registry)
    assert list(result.channels) == ["h_end", "d_end"]


def test_channel_path_settings_that_are_not_a_table(write, registry):
    text = HHD_INPUT.replace(
        "[channels.h_end.ts]", "[channels.h_end]\nmep = 5\n\n[channels.h_end.ts]"
    )
    message = errors(write, text, registry)
    assert "channels.h_end.mep: expected a table" in message


# Channel options in rate jobs


def test_unknown_channel_in_overrides(write, registry):
    text = with_rates(RATES + '\n[rates.overrides.addition]\ntheory = "cvt"\n')
    message = errors(write, text, registry)
    assert "rates[0].overrides.addition: no such channel" in message
    assert "h_end, d_end" in message


def test_overrides_without_channels(write, leps):
    text = H3_INPUT + '\n[rates.overrides.a]\ntheory = "cvt"\n'
    message = errors(write, text, leps_registry(leps))
    assert "rates[0].overrides: needs [channels]" in message


def test_invalid_value_in_overrides(write, registry):
    text = with_rates(RATES + '\n[rates.overrides.d_end]\ntheory = "us"\n')
    message = errors(write, text, registry)
    assert "rates[0].overrides.d_end.theory: expected one of" in message


def test_high_level_points_for_a_channel_without_a_path(write, leps):
    text = HHD_INPUT.replace(
        "[optimizer]", '[high_level]\ntype = "leps_hl"\n\n[optimizer]'
    )
    text = with_rates(
        RATES + 'theory = "cvt"\n\n[rates.overrides.d_end]\ntheory = "tst"\n'
        "high_level_points = 2\n",
        text,
    )
    message = errors(write, text, hhd_registry(leps, high_level_engine()))
    assert "rates[0].overrides.d_end.high_level_points: is used only" in message


def test_shared_high_level_points_without_a_path_channel(write, leps):
    text = HHD_INPUT.replace(
        "[optimizer]", '[high_level]\ntype = "leps_hl"\n\n[optimizer]'
    )
    text = with_rates(RATES + "high_level_points = 2\n", text)
    message = errors(write, text, hhd_registry(leps, high_level_engine()))
    assert "no channel of the job needs a path" in message


def test_overrides_that_are_not_tables(write, registry):
    message = errors(write, with_rates(RATES + "overrides = 5\n"), registry)
    assert "rates[0].overrides: expected a table, found an integer" in message


def test_override_that_is_not_a_table(write, registry):
    text = with_rates(RATES + "\n[rates.overrides]\nd_end = 5\n")
    message = errors(write, text, registry)
    assert "rates[0].overrides.d_end: expected a table" in message


def test_imaginary_modes_with_one_tunneling_channel(write, registry):
    text = with_rates(
        RATES
        + 'imaginary_modes = "exclude"\n\n[rates.overrides.h_end]\ntunneling = "zct"\n'
    )
    spec = load(write(text, "hhd.toml"), registry)
    assert spec.rates[0].imaginary_modes == "exclude"
    total = quiet_run(write(text, "hhd.toml"), registry=registry)[0]
    assert total.channels["h_end"].tunneling == "zct"


def test_imaginary_modes_without_a_tunneling_channel(write, registry):
    message = errors(write, with_rates(RATES + 'imaginary_modes = "zero"\n'), registry)
    assert "rates[0].imaginary_modes: needs tunneling" in message
    assert "no channel of the job has it" in message


def test_ispe_range_for_one_channel(write, leps):
    text = with_rates(
        RATES + 'theory = "cvt"\n\n[rates.overrides.h_end]\nispe_range = 0.5\n',
        HIGH_LEVEL_INPUT,
    )
    spec = load(write(text, "hhd.toml"), hhd_registry(leps, high_level_engine()))
    assert dict(dict(spec.rates[0].overrides)["h_end"]) == {"ispe_range": 0.5}


def test_invalid_ispe_range_for_one_channel(write, leps):
    text = with_rates(
        RATES + 'theory = "cvt"\n\n[rates.overrides.h_end]\nispe_range = -1.0\n',
        HIGH_LEVEL_INPUT,
    )
    message = errors(write, text, hhd_registry(leps, high_level_engine()))
    assert "rates[0].overrides.h_end.ispe_range: must be finite and > 0" in message


def test_high_level_points_for_one_channel_without_high_level(write, registry):
    text = with_rates(
        RATES + 'theory = "cvt"\n\n[rates.overrides.h_end]\nhigh_level_points = 2\n'
    )
    message = errors(write, text, registry)
    assert (
        "rates[0].overrides.h_end.high_level_points: needs a [high_level] table"
        in message
    )


# Running


def test_two_channels(write, registry):
    (result,) = quiet_run(write(HHD_INPUT, "hhd.toml"), registry=registry)
    assert isinstance(result, MultiChannelResult)
    assert list(result.channels) == ["h_end", "d_end"]


def test_path_settings_for_one_channel(write, registry):
    text = with_rates(
        "[mep]\ns_max = 0.5\n\n[channels.h_end.mep]\ns_max = 1.0\n\n"
        + RATES
        + 'theory = "cvt"\n'
    )
    (result,) = quiet_run(write(text, "hhd.toml"), registry=registry)
    h, d = result.channels["h_end"].cvt, result.channels["d_end"].cvt
    assert h is not None
    assert d is not None
    assert h.s.max() > 0.6
    assert d.s.max() <= 0.5 + 1e-12


def test_other_theory_for_one_channel(write, registry):
    text = with_rates(
        RATES
        + 'theory = "cvt"\ntunneling = "sct"\n\n'
        + '[rates.overrides.d_end]\ntheory = "tst"\ntunneling = "eckart"\n'
    )
    (result,) = quiet_run(write(text, "hhd.toml"), registry=registry)
    h, d = result.channels["h_end"], result.channels["d_end"]
    assert (h.theory, h.tunneling) == ("cvt", "sct")
    assert (d.theory, d.tunneling) == ("tst", "eckart")


def direct_system(engine):
    """The HHD_INPUT channels built with the Python API."""
    store = MemoryStore()

    def mol(symbols, coords, **kw):
        return Molecule(symbols, coords, units="bohr", **kw)

    h = mol(["H"], [[0.0, 0.0, 0.0]], mult=2, name="H")
    hd = mol(["H", "H"], [[0, 0, 0], [1.8, 0, 0]], masses=[M_H, M_D], name="HD")
    ts_h = mol(
        ["H"] * 3,
        [[-1.6, 0, 0], [0, 0, 0], [1.9, 0, 0]],
        mult=2,
        masses=[M_H, M_H, M_D],
        name="H-H-D",
    )
    ts_d = ts_h.replace(coords=[[-1.6, 0, 0], [1.9, 0, 0], [0, 0, 0]], name="H-D-H")
    h2 = mol(["H", "H"], [[0, 0, 0], [1.8, 0, 0]], symmetry_number=2, name="H2")
    d = mol(["H"], [[0.0, 0.0, 0.0]], mult=2, masses=[M_D], name="D")
    system = MultiChannelReaction()
    for name, ts, products in (("h_end", ts_h, [h2, d]), ("d_end", ts_d, [h, hd])):
        system.add_channel(
            name,
            Reaction(
                [h, hd],
                ts,
                engine,
                products=products,
                optimizer=ExactOptimizer(),
                store=store,
            ),
        )
    return system


def test_same_numbers_for_channels(write, registry):
    (result,) = quiet_run(write(HHD_INPUT, "hhd.toml"), registry=registry)
    direct = direct_system(CountingLEPS()).rates([300, 1000])
    np.testing.assert_array_equal(result.k, direct.k)
    for name in ("h_end", "d_end"):
        np.testing.assert_array_equal(result.channels[name].k, direct.channels[name].k)


def test_shared_work_over_jobs(write, leps):
    text = with_rates(RATES + "\n" + RATES + 'theory = "cvt"\n')
    quiet_run(write(text, "hhd.toml"), registry=hhd_registry(leps))
    engine = CountingLEPS()
    system = direct_system(engine)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in system.names:
            system[name].optimize()
            system[name].compute_mep()
        system.rates([300, 1000])
        system.rates([300, 1000], theory="cvt")
    assert leps.calls == engine.calls


def test_failed_channel_fits_keep_the_job(write, registry):
    text = with_rates('[[rates]]\nT = [1, 300, 1000]\narrhenius = "arrhenius"\n')
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        log = execute(load(write(text, "hhd.toml"), registry), registry)
    assert log.exception is None
    (fits,) = log.fits
    assert isinstance(fits, ChannelFits)
    assert isinstance(fits.total, str)
    assert fits.total.startswith("k: values must be finite and > 0")
    assert isinstance(fits.channels, str)
    assert fits.channels.startswith("k: values must be finite and > 0")


class FailingSaddle(ExactOptimizer):
    """Fails to find the saddle point of one transition state."""

    def __init__(self, ts_name):
        super().__init__()
        self.ts_name = ts_name

    def key(self):
        return f"failing-{self.ts_name}"

    def saddle(self, mol, engine):
        if mol.name == self.ts_name:
            raise RuntimeError(f"no saddle point for {mol.name}")
        return super().saddle(mol, engine)


@pytest.mark.parametrize(("failing", "shown"), [("H-H-D", ()), ("H-D-H", ("h_end",))])
def test_report_after_a_failed_channel(write, leps, tmp_path, failing, shown):
    registry = leps_registry(leps).with_optimizer(
        "hhd", AdapterEntry(fields=(), build=lambda options: FailingSaddle(failing))
    )
    out = tmp_path / "hhd.out"
    with pytest.raises(RuntimeError, match="no saddle point"):
        run(write(HHD_INPUT, "hhd.toml"), output=out, registry=registry)
    report = out.read_text(encoding="utf-8")
    assert ("STATIONARY POINTS" in report) == bool(shown)
    for name in ("h_end", "d_end"):
        assert (f"channel {name}\ntransition state" in report) == (name in shown)
    assert "ZPE-corrected barrier" not in report


# Report


def report_of(write, text, registry, tmp_path, name="hhd"):
    out = tmp_path / f"{name}.out"
    (result,) = quiet_run(write(text, f"{name}.toml"), output=out, registry=registry)
    return result, out.read_text(encoding="utf-8")


def test_channel_report(write, registry, tmp_path):
    result, report = report_of(write, HHD_INPUT, registry, tmp_path)
    stationary = report[report.index("STATIONARY POINTS") : report.index("BARRIER")]
    assert stationary.count("reactant 'HD'") == 1
    assert stationary.count("reactant 'H'") == 1
    assert "channel h_end\ntransition state 'H-H-D'" in stationary
    assert "channel d_end\ntransition state 'H-D-H'" in stationary
    assert "optical isomers 1" in stationary
    barrier = report[report.index("BARRIER") : report.index("RATE CONSTANTS")]
    assert barrier.count("ZPE-corrected barrier dE0") == 2
    assert barrier.count("reaction-path degeneracy L") == 2
    rates = report[report.index("RATE CONSTANTS") : report.index("WARNINGS")]
    assert "channel h_end: theory tst, tunneling none" in rates
    assert result.channels["d_end"].table() in rates
    assert "total of all channels\n" + result.table() in rates
    assert report.rstrip().endswith("pyvtst finished normally")


def test_single_reaction_report_gives_optical_isomers_and_degeneracy(
    write, leps, tmp_path
):
    out = tmp_path / "h3.out"
    run(write(H3_INPUT), output=out, registry=leps_registry(leps))
    report = out.read_text(encoding="utf-8")
    assert "optical isomers 1" in report
    assert "reaction-path degeneracy L: 1" in report


def test_fits_printed_for_channels(write, registry, tmp_path):
    text = with_rates(
        "[[rates]]\nT = { start = 300, stop = 1000, step = 100 }\n"
        'arrhenius = "modified"\n'
    )
    _, report = report_of(write, text, registry, tmp_path)
    rates = report[report.index("total of all channels") :]
    total_at = rates.index("Arrhenius fit (modified)")
    sum_at = rates.index("Sum of 2 channel fits (modified)")
    assert total_at < sum_at
    assert "channel h_end:" in rates[sum_at:]
    assert "sum fitted over 300-1000 K" in rates


def test_one_trajectory_for_each_channel(write, registry, tmp_path):
    text = with_rates(RATES + 'theory = "cvt"\n')
    _, report = report_of(write, text, registry, tmp_path)
    assert (tmp_path / "hhd_h_end_mep.xyz").is_file()
    assert (tmp_path / "hhd_d_end_mep.xyz").is_file()
    assert not (tmp_path / "hhd_mep.xyz").exists()
    assert "hhd_h_end_mep.xyz" in report
    assert "hhd_d_end_mep.xyz" in report


def test_dual_level_channel_report(write, leps, tmp_path):
    text = HHD_INPUT.replace(
        "[optimizer]", '[high_level]\ntype = "leps_hl"\n\n[optimizer]'
    )
    text = with_rates(RATES + 'theory = "cvt"\n', text)
    registry = hhd_registry(leps, high_level_engine())
    _, report = report_of(write, text, registry, tmp_path)
    barrier = report[report.index("BARRIER") : report.index("REACTION PATH")]
    assert barrier.count("low-level ZPE-corrected barrier") == 2
    assert barrier.count("high-level ZPE-corrected barrier") == 2
    rates = report[report.index("RATE CONSTANTS") : report.index("WARNINGS")]
    assert rates.count("ISPE: s0 =") == 2
    assert "high-level energy" in report


def test_channel_transition_state_from_a_zmatrix(write, registry):
    text = HHD_INPUT.replace(
        'xyz = """\nH -1.6 0.0 0.0\nH  0.0 0.0 0.0\nH  1.9 0.0 0.0\n"""',
        'zmatrix = """\nH\nH 1 1.6\nH 2 1.9 1 180\n"""',
    )
    assert text != HHD_INPUT
    spec = load(write(text, "hhd.toml"), registry)
    assert spec.channels is not None
    ts = spec.channels[0].ts
    assert ts.symbols == ("H", "H", "H")
    expected = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.6], [0.0, 0.0, 3.5]])
    np.testing.assert_allclose(ts.coords, expected, atol=1e-12)
