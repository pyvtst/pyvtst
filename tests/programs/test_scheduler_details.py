"""Error paths and parsers of the scheduler runners."""

import subprocess
import threading
from pathlib import Path

import pytest

from pyvtst import Molecule
from pyvtst.engines import GaussianEngine
from pyvtst.inputfile import DEFAULT_REGISTRY
from pyvtst.inputfile.registry import AdapterEntry
from pyvtst.ports import EngineError, JobsPendingError
from pyvtst.programs import HTCondorRunner, SlurmRunner, scheduler
from pyvtst.programs.htcondor import parse_history, parse_queue, parse_terse
from pyvtst.programs.runners import (
    Command,
    Job,
    Resources,
    note_job,
    rejects_failed_jobs,
)
from pyvtst.programs.scheduler import (
    State,
    read_status,
    update_record,
    write_record,
)
from pyvtst.programs.slurm import (
    parse_parsable,
    parse_sacct,
    parse_squeue,
    slurm_state,
)
from tests.fakes.scheduler import MODE_VARIABLE, record_of

H2 = Molecule(["H", "H"], [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], name="H2", units="bohr")


def htcondor(**kwargs):
    kwargs.setdefault("poll_interval", 0.05)
    runner = HTCondorRunner(**kwargs)
    runner.status_grace = 0.3
    return runner


def done(stdout="", returncode=0, stderr=""):
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


# --- registry --------------------------------------------------------------------


def test_registry_builds_both_runners(fake_htcondor, fake_slurm):
    assert isinstance(DEFAULT_REGISTRY.schedulers["htcondor"].build({}), HTCondorRunner)
    assert isinstance(DEFAULT_REGISTRY.schedulers["slurm"].build({}), SlurmRunner)


def test_registry_with_scheduler():
    entry = AdapterEntry(fields=(), build=lambda options: None)
    registry = DEFAULT_REGISTRY.with_scheduler("PBS", entry)
    assert registry.schedulers["pbs"] is entry
    assert "pbs" not in DEFAULT_REGISTRY.schedulers


# --- HTCondor commands and output ---------------------------------------------------


def test_rejected_submission(fake_gaussian, fake_htcondor, tmp_path, monkeypatch):
    monkeypatch.setenv(MODE_VARIABLE, "reject")
    engine = GaussianEngine(
        "HF", "STO-3G", workdir=tmp_path / "jobs", runner=htcondor()
    )
    with pytest.raises(EngineError, match="condor_submit failed") as caught:
        engine.energy(H2)
    assert "does not accept jobs" in str(caught.value)
    (directory,) = (tmp_path / "jobs").iterdir()
    assert record_of(directory)["state"] == "failed"


def test_rejected_slurm_submission(fake_gaussian, fake_slurm, tmp_path, monkeypatch):
    monkeypatch.setenv(MODE_VARIABLE, "reject")
    runner = SlurmRunner(poll_interval=0.05)
    engine = GaussianEngine("HF", "STO-3G", workdir=tmp_path / "jobs", runner=runner)
    with pytest.raises(EngineError, match="sbatch failed"):
        engine.energy(H2)


def test_htcondor_queries(fake_htcondor, monkeypatch):
    runner = htcondor()
    calls = []

    def command(args, cwd=None):
        calls.append(args[0])
        if args[0] == "condor_q":
            return done("1\t2\tundefined\n")
        return done("", returncode=1)

    monkeypatch.setattr(runner, "_command", command)
    assert runner._query([]) == {}
    runner._remove([])
    assert calls == []
    # A failed condor_history gives no state for the jobs that left the queue.
    assert runner._query(["1", "2"]) == {"1": State("running")}
    assert calls == ["condor_q", "condor_history"]


def test_failed_condor_q_raises(fake_htcondor, monkeypatch):
    runner = htcondor()
    monkeypatch.setattr(runner, "_command", lambda args, cwd=None: done("", 1, "down"))
    with pytest.raises(OSError, match="condor_q failed: down"):
        runner._query(["1"])
    assert runner._safe_query(["1"]) == {}


def test_parse_terse():
    assert parse_terse("12.0 - 12.0\n") == "12"
    assert parse_terse("Submitting job(s).\n") is None


def test_parse_queue():
    text = "\n".join(
        [
            "garbage",
            "1\t1\tundefined",
            "2\t2",
            "3\t3\tundefined",
            "4\t4\tundefined",
            "5\t5\tError from slot",
            "6\t9\tundefined",
        ]
    )
    assert parse_queue(text) == {
        "1": State("queued"),
        "2": State("running"),
        "4": State("done"),
        "5": State("held", "Error from slot"),
        "6": State("running"),
    }


def test_parse_history():
    text = "\n".join(
        [
            "x",
            "1\t4\t0\tundefined",
            "2\t3",
            "3\t3\tundefined\tThe PeriodicRemove expression evaluated to TRUE",
        ]
    )
    states = parse_history(text)
    assert states["1"] == State("done")
    assert states["2"] == State("failed", "removed (no reason given)")
    assert states["3"].timed_out


# --- Slurm commands and output --------------------------------------------------------


def test_slurm_queries(fake_slurm, monkeypatch):
    runner = SlurmRunner(poll_interval=0.05)
    calls = []

    def command(args, cwd=None):
        calls.append(args[0])
        return done("1|RUNNING|None\n") if args[0] == "squeue" else done("", 1)

    monkeypatch.setattr(runner, "_command", command)
    assert runner._query([]) == {}
    runner._remove([])
    assert runner._query(["1", "2"]) == {"1": State("running", "RUNNING")}
    assert calls == ["squeue", "sacct"]


def test_slurm_job_without_memory_request(fake_slurm, tmp_path):
    runner = SlurmRunner()
    job = Job(tmp_path, "x", (Command(("true",)),), Resources(memory_mb=None))
    assert not any("--mem" in line for line in runner._prologue(job))


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        ("", State("running", "")),
        ("SOMETHING_NEW", State("running", "SOMETHING_NEW")),
        ("COMPLETED+", State("done", "COMPLETED")),
    ],
)
def test_other_slurm_states(state, expected):
    assert slurm_state(state) == expected


def test_parsable_output_after_a_message():
    assert parse_parsable("sbatch: note\n123;cluster\n") == "123"


def test_slurm_parsers_skip_other_lines():
    assert parse_squeue("header\n7|PENDING|Priority\n") == {
        "7": State("queued", "PENDING")
    }
    assert parse_sacct("7.batch|COMPLETED|0:0\n7|COMPLETED|0:0\n") == {
        "7": State("done", "COMPLETED")
    }


# --- the shared base ------------------------------------------------------------------


def test_repr(fake_htcondor):
    assert repr(htcondor(wait=False)) == "HTCondorRunner(wait=False)"


def test_no_wait_runner_called_again_submits_nothing(
    fake_gaussian, fake_htcondor, tmp_path, monkeypatch
):
    monkeypatch.setenv(MODE_VARIABLE, "idle")
    engine = GaussianEngine(
        "HF", "STO-3G", workdir=tmp_path / "jobs", runner=htcondor(wait=False)
    )
    for _ in range(2):
        with pytest.raises(JobsPendingError):
            engine.energy(H2)
    assert len(fake_htcondor.calls("condor_submit")) == 1


def test_record_that_breaks_during_the_run(
    fake_gaussian, fake_htcondor, tmp_path, monkeypatch
):
    monkeypatch.setenv(MODE_VARIABLE, "idle")
    engine = GaussianEngine(
        "HF", "STO-3G", workdir=tmp_path / "jobs", runner=htcondor(wait=False)
    )
    with pytest.raises(JobsPendingError) as caught:
        engine.energy(H2)
    (job,) = caught.value.jobs
    (job.directory / "pyvtst-job.json").write_text("broken")
    with pytest.raises(JobsPendingError):
        engine.energy(H2)
    assert len(fake_htcondor.calls("condor_submit")) == 2


def test_records_that_are_not_used(fake_gaussian, fake_htcondor, tmp_path, monkeypatch):
    monkeypatch.setenv(MODE_VARIABLE, "idle")
    engine = GaussianEngine(
        "HF", "STO-3G", workdir=tmp_path / "jobs", runner=htcondor(wait=False)
    )
    with pytest.raises(JobsPendingError) as caught:
        engine.energy(H2)
    (job,) = caught.value.jobs
    record = record_of(job.directory)
    # A finished job with a failed program is not used again.
    (job.directory / "pyvtst-status").write_text("0 1\n")
    other = tmp_path / "jobs" / "0099-other"
    other.mkdir()
    write_record(other, {**record, "scheduler": "slurm"})
    unknown = tmp_path / "jobs" / "0098-unknown"
    unknown.mkdir()
    write_record(unknown, {**record, "fingerprint": 7})
    engine = GaussianEngine(
        "HF", "STO-3G", workdir=tmp_path / "jobs", runner=htcondor(wait=False)
    )
    with pytest.raises(JobsPendingError):
        engine.energy(H2)
    assert len(fake_htcondor.calls("condor_submit")) == 2


def test_cancel_before_the_submission(
    fake_gaussian, fake_htcondor, tmp_path, monkeypatch
):
    runner = htcondor()
    real_attach = runner._attach

    def attach_then_cancel(root, fingerprint):
        found = real_attach(root, fingerprint)
        runner.cancel()
        return found

    monkeypatch.setattr(runner, "_attach", attach_then_cancel)
    engine = GaussianEngine("HF", "STO-3G", workdir=tmp_path / "jobs", runner=runner)
    with pytest.raises(KeyboardInterrupt):
        engine.energy(H2)
    assert fake_htcondor.calls("condor_submit") == []


def test_cancel_during_the_submission(
    fake_gaussian, fake_htcondor, tmp_path, monkeypatch
):
    monkeypatch.setenv(MODE_VARIABLE, "idle")
    runner = htcondor()
    real_submit = runner._submit_new

    def submit_then_cancel(job, root, fingerprint):
        found = real_submit(job, root, fingerprint)
        runner.cancel()
        return found

    monkeypatch.setattr(runner, "_submit_new", submit_then_cancel)
    engine = GaussianEngine("HF", "STO-3G", workdir=tmp_path / "jobs", runner=runner)
    with pytest.raises(KeyboardInterrupt):
        engine.energy(H2)
    (job,) = fake_htcondor.jobs()
    assert job["status"] == "removed"
    assert record_of(job["dir"])["state"] == "cancelled"


class _InterruptedEvent(threading.Event):
    """An event whose wait gets Ctrl-C, as in the main thread."""

    def wait(self, timeout=None):
        raise KeyboardInterrupt


def test_ctrl_c_in_the_waiting_thread(
    fake_gaussian, fake_htcondor, tmp_path, monkeypatch
):
    monkeypatch.setenv(MODE_VARIABLE, "idle")

    class Watch(scheduler._Watch):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.done = _InterruptedEvent()

    monkeypatch.setattr(scheduler, "_Watch", Watch)
    engine = GaussianEngine(
        "HF", "STO-3G", workdir=tmp_path / "jobs", runner=htcondor()
    )
    with pytest.raises(KeyboardInterrupt):
        engine.energy(H2)
    (job,) = fake_htcondor.jobs()
    assert job["status"] == "removed"
    assert record_of(job["dir"])["state"] == "cancelled"


def test_failed_poll_is_tried_again(
    fake_gaussian, fake_htcondor, tmp_path, monkeypatch
):
    runner = htcondor()
    real_poll = runner._poll
    failures: list[int] = []

    def flaky(watches):
        if not failures:
            failures.append(1)
            raise OSError("the scheduler did not answer")
        real_poll(watches)

    monkeypatch.setattr(runner, "_poll", flaky)
    engine = GaussianEngine("HF", "STO-3G", workdir=tmp_path / "jobs", runner=runner)
    assert isinstance(engine.energy(H2), float)
    assert failures == [1]


def test_update_record_without_a_record(tmp_path):
    update_record(tmp_path, state="failed")
    assert not (tmp_path / "pyvtst-job.json").exists()


def test_read_status(tmp_path):
    assert read_status(tmp_path) is None
    (tmp_path / "pyvtst-status").write_text("junk\n0 0\n1 x\n2 -1\n")
    assert read_status(tmp_path) == [0, None, -1]


def test_failure_before_any_job_rejects_nothing():
    @rejects_failed_jobs
    def fails():
        raise EngineError("no job ran")

    with pytest.raises(EngineError):
        fails()


def test_failure_after_a_local_job_rejects_nothing(tmp_path):
    class Plain:
        pass

    @rejects_failed_jobs
    def fails():
        note_job(Plain(), Path(tmp_path))  # type: ignore[arg-type]
        raise EngineError("bad log")

    with pytest.raises(EngineError):
        fails()
