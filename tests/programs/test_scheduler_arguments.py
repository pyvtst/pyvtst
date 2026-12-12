"""Engine and optimizer arguments that depend on the kind of runner."""

from collections.abc import Callable
from typing import Any

import pytest

from pyvtst.engines import GaussianEngine, OrcaEngine
from pyvtst.optimizers import GaussianOptimizer, OrcaOptimizer
from pyvtst.programs import gaussian, orca
from pyvtst.programs.runners import JobOutcome, LocalRunner


class StubScheduler:
    """A runner that has the traits of a scheduler runner and runs nothing."""

    needs_workdir = True
    checks_executables = False

    def __init__(self, memory_mb=None):
        self.memory_mb = memory_mb

    def run(self, job):
        return JobOutcome((), ())

    def cancel(self):
        pass


@pytest.fixture(autouse=True)
def no_programs(monkeypatch, tmp_path):
    """A submit host without Gaussian, formchk or ORCA."""
    for name in ("PYVTST_G16", "PYVTST_FORMCHK", "PYVTST_ORCA"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))


GAUSSIAN: dict[str, Callable[..., Any]] = {
    "engine": lambda **kw: GaussianEngine("HF", "STO-3G", **kw),
    "optimizer": lambda **kw: GaussianOptimizer(**kw),
}
ORCA: dict[str, Callable[..., Any]] = {
    "engine": lambda **kw: OrcaEngine("HF", "STO-3G", **kw),
    "optimizer": lambda **kw: OrcaOptimizer(**kw),
}
ALL: dict[str, Callable[..., Any]] = {
    "gaussian-engine": GAUSSIAN["engine"],
    "gaussian-optimizer": GAUSSIAN["optimizer"],
    "orca-engine": ORCA["engine"],
    "orca-optimizer": ORCA["optimizer"],
}


@pytest.mark.parametrize("name", sorted(ALL))
def test_scheduler_without_workdir(name):
    with pytest.raises(ValueError, match="workdir") as caught:
        ALL[name](runner=StubScheduler(), executable="/opt/prog/prog")
    assert "temporary directory" in str(caught.value)


@pytest.mark.parametrize("name", sorted(ALL))
def test_local_runner_needs_no_workdir(name, fake_gaussian, fake_orca):
    ALL[name](runner=LocalRunner())


@pytest.mark.parametrize("name", sorted(GAUSSIAN))
def test_gaussian_found_on_the_compute_node(name, tmp_path):
    build = GAUSSIAN[name]
    unit = build(runner=StubScheduler(), workdir=tmp_path)
    assert unit._settings.g16 == "g16"
    assert unit._settings.formchk == "formchk"


@pytest.mark.parametrize("name", sorted(GAUSSIAN))
def test_given_gaussian_paths_are_used_as_given(name, tmp_path):
    unit = GAUSSIAN[name](
        runner=StubScheduler(),
        workdir=tmp_path,
        executable="/apps/g16/g16",
        formchk="/apps/g16/formchk",
    )
    assert unit._settings.g16 == "/apps/g16/g16"
    assert unit._settings.formchk == "/apps/g16/formchk"


def test_gaussian_environment_variable_is_used_as_given(monkeypatch, tmp_path):
    monkeypatch.setenv("PYVTST_G16", "/apps/g16/g16")
    unit = GaussianEngine("HF", "STO-3G", runner=StubScheduler(), workdir=tmp_path)
    assert unit._settings.g16 == "/apps/g16/g16"


@pytest.mark.parametrize("name", sorted(ORCA))
def test_orca_path_on_the_compute_nodes(name, tmp_path):
    unit = ORCA[name](
        runner=StubScheduler(), workdir=tmp_path, executable="/opt/orca/orca"
    )
    assert unit._settings.orca == "/opt/orca/orca"


def test_orca_path_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("PYVTST_ORCA", "/opt/orca/orca")
    unit = OrcaEngine("HF", "STO-3G", runner=StubScheduler(), workdir=tmp_path)
    assert unit._settings.orca == "/opt/orca/orca"


@pytest.mark.parametrize("name", sorted(ORCA))
def test_no_orca_path(name, tmp_path):
    with pytest.raises(ValueError, match="executable") as caught:
        ORCA[name](runner=StubScheduler(), workdir=tmp_path)
    assert "PYVTST_ORCA" in str(caught.value)


@pytest.mark.parametrize("name", sorted(ORCA))
def test_relative_orca_path(name, tmp_path):
    with pytest.raises(ValueError, match="absolute"):
        ORCA[name](runner=StubScheduler(), workdir=tmp_path, executable="bin/orca")


def test_local_orca_still_needs_an_existing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="executable"):
        OrcaEngine("HF", "STO-3G", executable=tmp_path / "none")


# --- Gaussian memory in MB -------------------------------------------------------


@pytest.mark.parametrize(
    ("memory", "mb"),
    [
        ("4GB", 4096),
        ("4gb", 4096),
        ("1MW", 8),
        ("500MW", 4000),
        ("2048KB", 2),
        ("1TB", 1024**2),
        ("1KW", 1),
        ("1GW", 8192),
        ("1TW", 8 * 1024**2),
        ("131072", 1),
        ("1048576", 8),
        ("512MB", 512),
        ("1.5GB", 1536),
    ],
)
def test_memory_in_mb(memory, mb):
    assert gaussian.memory_mb(memory) == mb


@pytest.mark.parametrize("memory", ["lots", "4 GB", "4XB", "GB", "-1GB"])
def test_memory_that_cannot_be_converted(memory):
    with pytest.raises(ValueError, match="memory"):
        gaussian.memory_mb(memory)


@pytest.mark.parametrize("name", sorted(GAUSSIAN))
def test_scheduler_needs_a_memory_that_it_can_convert(name, tmp_path):
    with pytest.raises(ValueError, match="memory"):
        GAUSSIAN[name](runner=StubScheduler(), workdir=tmp_path, memory="lots")


def test_runner_memory_replaces_the_conversion(tmp_path):
    GaussianEngine(
        "HF", "STO-3G", runner=StubScheduler(6000), workdir=tmp_path, memory="lots"
    )


def test_local_runner_keeps_any_memory(fake_gaussian):
    GaussianEngine("HF", "STO-3G", runner=LocalRunner(), memory="lots")


@pytest.mark.parametrize(
    ("path", "absolute"),
    [
        ("/opt/orca/orca", True),
        ("C:\\orca\\orca.exe", True),
        ("bin/orca", False),
        ("orca", False),
        ("", False),
    ],
)
def test_absolute_path_on_any_computer(path, absolute):
    assert orca._absolute_anywhere(path) is absolute
