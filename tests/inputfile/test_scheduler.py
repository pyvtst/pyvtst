"""The [scheduler] table, the no-wait mode and Ctrl-C, with fake schedulers."""

from pathlib import Path

import numpy as np
import pytest

from pyvtst import RateResult
from pyvtst.inputfile import InputError, load, run
from pyvtst.inputfile.cli import main
from pyvtst.ports import JobsPendingError
from tests.fakes.scheduler import MODE_VARIABLE
from tests.inputfile.conftest import PYSCF_INPUT
from tests.inputfile.test_gaussian import GAUSSIAN_INPUT

DOCS = Path(__file__).resolve().parents[2]

HTCONDOR = """
[scheduler]
type = "HTCondor"
setup = ["module load gaussian"]
poll_interval = 0.05
"""


def with_scheduler(text=HTCONDOR, base=GAUSSIAN_INPUT):
    return base + text


def load_errors(write, text):
    with pytest.raises(InputError) as caught:
        load(write(text))
    return caught.value.errors


def submissions(fake):
    return len(fake.calls("condor_submit")) + len(fake.calls("sbatch"))


# --- loading -------------------------------------------------------------------------


def test_scheduler_is_loaded(write):
    spec = load(write(with_scheduler()))
    assert spec.scheduler is not None
    assert spec.scheduler.type == "htcondor"
    options = spec.scheduler.kwargs
    assert options["setup"] == ["module load gaussian"]
    assert options["transfer_files"] is True
    assert options["poll_interval"] == 0.05


def test_loading_needs_no_scheduler_commands(write, monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    load(write(with_scheduler()))


def test_no_scheduler_by_default(write):
    assert load(write(GAUSSIAN_INPUT)).scheduler is None


def test_scheduler_without_a_program_adapter(write):
    errors = load_errors(write, PYSCF_INPUT + '\n[scheduler]\ntype = "slurm"\n')
    assert len(errors) == 1
    assert "scheduler.type" in errors[0]
    assert "Gaussian or ORCA" in errors[0]


def test_option_of_the_other_scheduler(write):
    errors = load_errors(
        write, with_scheduler('\n[scheduler]\ntype = "htcondor"\npartition = "short"\n')
    )
    assert len(errors) == 1
    assert "scheduler.partition" in errors[0]
    assert "unknown key" in errors[0]
    assert "transfer_files" in errors[0]


def test_unknown_scheduler(write):
    errors = load_errors(write, with_scheduler('\n[scheduler]\ntype = "pbs"\n'))
    assert len(errors) == 1
    assert "scheduler.type" in errors[0]
    assert "'htcondor', 'slurm'" in errors[0]


def test_slurm_options(write):
    text = '\n[scheduler]\ntype = "slurm"\npartition = "short"\nqos = "normal"\n'
    spec = load(write(with_scheduler(text)))
    assert spec.scheduler is not None
    assert spec.scheduler.kwargs["partition"] == "short"


# --- runs ----------------------------------------------------------------------------


def test_htcondor_from_an_input_file(write, fake_gaussian, fake_htcondor, tmp_path):
    path = write(with_scheduler(), "calc/h3.toml")
    (result,) = run(path, output=tmp_path / "calc" / "h3.out")
    jobs = tmp_path / "calc" / "h3-jobs"
    assert jobs.is_dir()
    directories = [p for p in jobs.iterdir() if p.is_dir()]
    assert len(directories) == submissions(fake_htcondor) > 0
    script = (directories[0] / "job.sh").read_text()
    assert script.index("module load gaussian") < script.index("job.gjf")
    (local,) = run(write(GAUSSIAN_INPUT, "local.toml"))
    assert isinstance(result, RateResult)
    assert isinstance(local, RateResult)
    np.testing.assert_allclose(result.k, local.k, rtol=1e-10)
    report = (tmp_path / "calc" / "h3.out").read_text()
    assert "scheduler: htcondor" in report


def test_given_workdir_is_kept(write, fake_gaussian, fake_htcondor, tmp_path):
    text = GAUSSIAN_INPUT.replace("nprocs = 4\n", 'nprocs = 4\nworkdir = "mine"\n')
    run(write(with_scheduler(base=text)))
    # The engine jobs go to its workdir; the optimizer has none, so its jobs go
    # to the default directory.
    assert any("freq" in p.name for p in (tmp_path / "mine").iterdir())
    assert all("freq" not in p.name for p in (tmp_path / "h3-jobs").iterdir())


def test_missing_scheduler_commands_fail_the_run(
    write, fake_gaussian, tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    path = write(with_scheduler())
    assert main([str(path)]) == 1
    assert "condor_submit" in capsys.readouterr().err


def test_pending_jobs_from_the_python_api(
    write, fake_gaussian, fake_htcondor, tmp_path, monkeypatch
):
    monkeypatch.setenv(MODE_VARIABLE, "idle")
    out = tmp_path / "h3.out"
    with pytest.raises(JobsPendingError) as caught:
        run(write(with_scheduler()), output=out, wait=False)
    report = out.read_text()
    assert "pending jobs" in report
    for job in caught.value.jobs:
        assert job.identifier in report
        assert str(job.directory) in report


def test_wait_must_be_a_bool(write):
    with pytest.raises(ValueError, match="wait"):
        run(write(with_scheduler()), wait="no")  # type: ignore[arg-type]


def test_no_wait_without_scheduler_has_no_effect(write, fake_gaussian, capsys):
    path = write(GAUSSIAN_INPUT)
    assert main([str(path), "--no-wait"]) == 0


def test_pending_jobs_from_the_command_line_and_run_again(
    write, fake_gaussian, fake_htcondor, capsys
):
    path = write(with_scheduler())
    codes = []
    for _ in range(40):
        code = main([str(path), "--no-wait"])
        codes.append(code)
        if code != 3:
            break
        fake_htcondor.wait_until_ended()
    assert codes[0] == 3
    assert codes[-1] == 0
    err = capsys.readouterr().err
    assert "run the same command again later" in err
    before = submissions(fake_htcondor)
    # All the jobs have finished: no job is submitted again.
    assert main([str(path), "--no-wait"]) == 0
    assert submissions(fake_htcondor) == before


def test_ctrl_c_cancels_the_jobs(write, fake_gaussian, fake_htcondor, monkeypatch):
    monkeypatch.setenv(MODE_VARIABLE, "idle")

    def interrupted(futures):
        fake_htcondor.wait_for(2)
        raise KeyboardInterrupt

    monkeypatch.setattr("pyvtst.parallel._wait", interrupted)
    path = write("jobs = 2\n" + with_scheduler())
    assert main([str(path)]) == 130
    jobs = fake_htcondor.jobs()
    assert len(jobs) >= 2
    removed = {i for call in fake_htcondor.calls("condor_rm") for i in call[1:]}
    assert removed == {j["id"] for j in jobs}
    assert all(j["status"] == "removed" for j in jobs)


def test_documented_scheduler_example_loads(write):
    text = (DOCS / "docs" / "user" / "clusters.md").read_text(encoding="utf-8")
    (example,) = [block.split("```")[0] for block in text.split("```toml\n")[1:]]
    molecules = GAUSSIAN_INPUT[GAUSSIAN_INPUT.index("[reactants.r1]") :]
    spec = load(write(example + "\n" + molecules))
    assert spec.jobs == 8
    assert spec.scheduler is not None
    assert spec.scheduler.kwargs["queue_timeout"] == 3600
