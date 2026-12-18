"""``pyvtst submit``: the driver job, with a fake HTCondor."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from pyvtst.inputfile import DEFAULT_REGISTRY, load
from pyvtst.inputfile.cli import main
from pyvtst.inputfile.submit import check_input
from tests.fakes.scheduler import MODE_VARIABLE
from tests.inputfile.test_gaussian import GAUSSIAN_INPUT
from tests.inputfile.test_scheduler import with_scheduler


@pytest.fixture
def idle(monkeypatch):
    """Jobs stay in the queue, so the fake runs no driver."""
    monkeypatch.setenv(MODE_VARIABLE, "idle")


def run_submit(*args):
    return main(["submit", *map(str, args)])


def parsed(path):
    return {
        key.strip(): value.strip()
        for key, value in (
            line.split("=", 1) for line in path.read_text().splitlines() if "=" in line
        )
    }


def test_driver_is_submitted(write, fake_htcondor, idle, tmp_path, capsys):
    path = write(with_scheduler(), "calc/h3.toml")
    assert run_submit(path) == 0
    (call,) = fake_htcondor.calls("condor_submit")
    assert call[1] == "-terse"
    (job,) = fake_htcondor.jobs()
    out = capsys.readouterr().out
    assert f"cluster {job['id']}" in out
    assert "calc/h3.out" in out
    # No Gaussian job and no report.
    assert not (tmp_path / "calc" / "h3.out").exists()
    record = json.loads((tmp_path / "calc" / "h3-driver.json").read_text())
    assert record["cluster"] == job["id"]


def test_description_contents(write, fake_htcondor, idle, tmp_path):
    path = write(with_scheduler(), "calc/h3.toml")
    assert run_submit(path, "--jobs", 8) == 0
    values = parsed(tmp_path / "calc" / "h3-driver.sub")
    calc = (tmp_path / "calc").resolve()
    assert values["universe"] == "local"
    assert Path(values["executable"]) == Path(sys.executable).absolute()
    assert "'-m' 'pyvtst'" in values["arguments"]
    assert f"'{path.absolute()}'" in values["arguments"]
    assert values["arguments"].endswith("'--jobs' '8'\"")
    assert "'-o'" not in values["arguments"]
    assert values["getenv"] == "true"
    assert Path(values["initialdir"]).resolve() == calc


def test_report_path_of_the_driver(write, fake_htcondor, idle, tmp_path, capsys):
    path = write(with_scheduler(), "calc/h3.toml")
    target = tmp_path / "results" / "run1.out"
    assert run_submit(path, "-o", target) == 0
    values = parsed(tmp_path / "calc" / "h3-driver.sub")
    assert f"'-o' '{target.absolute()}'" in values["arguments"]
    assert str(target.absolute()) in capsys.readouterr().out


def test_input_errors(write, fake_htcondor, idle, capsys):
    path = write("[engine]\ntype = 'nothing'\n", "bad.toml")
    assert run_submit(path) == 2
    assert capsys.readouterr().err
    assert fake_htcondor.calls("condor_submit") == []


def test_no_wait_is_refused(write, fake_htcondor, idle, capsys):
    path = write(with_scheduler())
    with pytest.raises(SystemExit) as caught:
        run_submit(path, "--no-wait")
    assert caught.value.code == 2
    assert fake_htcondor.calls("condor_submit") == []


def test_input_file_named_submit(write, fake_gaussian, tmp_path, monkeypatch):
    write(GAUSSIAN_INPUT, "submit")
    monkeypatch.chdir(tmp_path)
    assert main(["./submit"]) == 0
    assert (tmp_path / "submit.out").exists()


# --- the checks of the input ------------------------------------------------------


def test_no_scheduler(write, fake_htcondor, capsys):
    assert run_submit(write(GAUSSIAN_INPUT)) == 2
    err = capsys.readouterr().err
    assert "[scheduler]" in err
    assert '"htcondor"' in err
    assert fake_htcondor.calls("condor_submit") == []


def test_engine_in_the_driver_process(write, fake_htcondor, capsys):
    high = '\n[high_level]\ntype = "pyscf"\nmethod = "HF"\nbasis = "STO-3G"\n'
    path = write(with_scheduler(base=GAUSSIAN_INPUT + high))
    assert run_submit(path) == 2
    assert "high_level" in capsys.readouterr().err
    assert fake_htcondor.calls("condor_submit") == []


def test_geometric_optimizer_is_accepted(write):
    text = GAUSSIAN_INPUT.replace(
        '[optimizer]\ntype = "gaussian"\nconvergence = "verytight"',
        '[optimizer]\ntype = "geometric"',
    )
    assert text != GAUSSIAN_INPUT
    spec = load(write(with_scheduler(base=text)))
    assert check_input(spec, DEFAULT_REGISTRY) == []


def test_other_scheduler_is_refused(write):
    registry = DEFAULT_REGISTRY.with_scheduler(
        "other", DEFAULT_REGISTRY.schedulers["htcondor"]
    )
    text = with_scheduler().replace('type = "HTCondor"', 'type = "other"')
    spec = load(write(text), registry)
    (error,) = check_input(spec, registry)
    assert error.startswith("scheduler.type")
    assert '"other"' in error


# --- one driver for each input ----------------------------------------------------


def test_driver_still_in_the_queue(write, fake_htcondor, idle, capsys):
    path = write(with_scheduler())
    assert run_submit(path) == 0
    (job,) = fake_htcondor.jobs()
    capsys.readouterr()
    assert run_submit(path) == 1
    err = capsys.readouterr().err
    assert job["id"] in err
    assert "condor_rm" in err
    assert len(fake_htcondor.calls("condor_submit")) == 1


def test_driver_finished(write, fake_htcondor, idle, tmp_path):
    path = write(with_scheduler())
    assert run_submit(path) == 0
    (job,) = fake_htcondor.jobs()
    fake_htcondor.change(job["id"], status="completed")
    assert run_submit(path) == 0
    assert len(fake_htcondor.calls("condor_submit")) == 2
    record = json.loads((tmp_path / "h3-driver.json").read_text())
    assert record["cluster"] != job["id"]


def test_failed_status_query(write, fake_htcondor, idle, tmp_path, capsys):
    path = write(with_scheduler())
    (tmp_path / "h3-driver.json").write_text("not json")
    assert run_submit(path) == 1
    assert "driver record" in capsys.readouterr().err
    assert fake_htcondor.calls("condor_submit") == []


def test_failed_condor_q(write, fake_htcondor, tmp_path, monkeypatch, capsys):
    path = write(with_scheduler())
    (tmp_path / "h3-driver.json").write_text(json.dumps({"cluster": "7"}))
    failed = subprocess.CompletedProcess([], 1, stdout="", stderr="schedd down")
    monkeypatch.setattr("pyvtst.inputfile.submit._query", lambda identifier: failed)
    assert run_submit(path) == 1
    assert "condor_q failed: schedd down" in capsys.readouterr().err
    assert fake_htcondor.calls("condor_submit") == []


# --- failures of HTCondor ---------------------------------------------------------


def test_htcondor_not_installed(write, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    assert run_submit(write(with_scheduler())) == 1
    assert "condor_submit" in capsys.readouterr().err
    assert not (tmp_path / "h3-driver.json").exists()


def test_submission_rejected(write, fake_htcondor, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv(MODE_VARIABLE, "reject")
    assert run_submit(write(with_scheduler())) == 1
    assert "condor_submit failed" in capsys.readouterr().err
    assert not (tmp_path / "h3-driver.json").exists()


# --- the driver job runs the input -------------------------------------------------


def rates_part(report):
    lines = report.read_text().splitlines()
    return lines[lines.index("RATE CONSTANTS") :]


def test_driver_runs_the_input(write, fake_gaussian, fake_htcondor, tmp_path):
    direct = write(with_scheduler(), "direct/h3.toml")
    assert main([str(direct)]) == 0
    driven = write(with_scheduler(), "driven/h3.toml")
    assert run_submit(driven) == 0
    (driver,) = [j for j in fake_htcondor.jobs() if j.get("command")]
    fake_htcondor.wait_until_ended([driver["id"]], timeout=120)
    fake_htcondor.wait_until_ended()
    assert fake_htcondor.job(driver["id"])["exit_code"] == 0
    stdout = (tmp_path / "driven" / "h3-driver.stdout").read_text()
    assert "h3.out" in stdout
    report = tmp_path / "driven" / "h3.out"
    assert report.read_text().splitlines()[-1] == "pyvtst finished normally"
    assert rates_part(report) == rates_part(tmp_path / "direct" / "h3.out")
