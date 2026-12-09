"""SlurmRunner against fake Slurm commands."""

import threading
from pathlib import Path
from typing import Any

import pytest

from pyvtst import Molecule
from pyvtst.engines import GaussianEngine, OrcaEngine
from pyvtst.parallel import run_group
from pyvtst.ports import EngineError, JobsPendingError
from pyvtst.programs import SlurmRunner, runners
from pyvtst.programs.slurm import parse_parsable, slurm_state
from tests.fakes.scheduler import MODE_VARIABLE


def runner(**kwargs):
    kwargs.setdefault("poll_interval", 0.05)
    made = SlurmRunner(**kwargs)
    made.status_grace = 0.3
    return made


def h2(distance=1.5, name="H2"):
    return Molecule(
        ["H", "H"], [[0.0, 0.0, 0.0], [distance, 0.0, 0.0]], name=name, units="bohr"
    )


def gaussian(workdir, **kwargs):
    kwargs.setdefault("runner", runner())
    return GaussianEngine("HF", "STO-3G", workdir=workdir, **kwargs)


def in_thread(func):
    box = {}

    def work():
        try:
            box["value"] = func()
        except BaseException as exc:
            box["error"] = exc

    thread = threading.Thread(target=work)
    thread.start()
    return thread, box


def script(fake, index=0):
    return (Path(fake.jobs()[index]["dir"]) / "job.sh").read_text()


def pending_options(fake, engine, monkeypatch):
    monkeypatch.setenv(MODE_VARIABLE, "idle")
    with pytest.raises(JobsPendingError):
        engine.energy(h2())
    return fake.jobs()[0]["description"]


def test_missing_scheduler_commands(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="sbatch"):
        SlurmRunner()


@pytest.mark.parametrize("name", ["partition", "account", "qos"])
def test_bad_text_options(name):
    kwargs: dict[str, Any] = {name: ""}
    with pytest.raises(ValueError, match=name):
        SlurmRunner(**kwargs)


def test_energy_through_slurm(fake_gaussian, fake_slurm, tmp_path):
    energy = gaussian(tmp_path / "jobs").energy(h2())
    assert energy == pytest.approx(GaussianEngine("HF", "STO-3G").energy(h2()))
    assert len(fake_slurm.calls("sbatch")) == 1
    assert fake_slurm.calls("sbatch")[0][1:] == ["--parsable", "job.sh"]


def test_gaussian_memory_request(fake_gaussian, fake_slurm, tmp_path, monkeypatch):
    engine = gaussian(
        tmp_path / "jobs", nprocs=4, memory="4GB", runner=runner(wait=False)
    )
    options = pending_options(fake_slurm, engine, monkeypatch)
    assert options["ntasks"] == "1"
    assert options["cpus-per-task"] == "4"
    assert options["mem"] == "5120M"


def test_gaussian_memory_in_words(fake_gaussian, fake_slurm, tmp_path, monkeypatch):
    engine = gaussian(tmp_path / "jobs", memory="500MW", runner=runner(wait=False))
    assert pending_options(fake_slurm, engine, monkeypatch)["mem"] == "5000M"


def test_orca_job_requests_tasks(fake_orca, fake_slurm, tmp_path, monkeypatch):
    engine = OrcaEngine(
        "HF", "3-21G", nprocs=4, workdir=tmp_path / "jobs", runner=runner(wait=False)
    )
    options = pending_options(fake_slurm, engine, monkeypatch)
    assert options["ntasks"] == "4"
    assert options["cpus-per-task"] == "1"


def test_cluster_options(fake_gaussian, fake_slurm, tmp_path, monkeypatch):
    engine = gaussian(
        tmp_path / "jobs",
        timeout=61,
        runner=runner(
            partition="short",
            account="chem",
            qos="normal",
            extra=["#SBATCH --constraint=avx2"],
            wait=False,
        ),
    )
    options = pending_options(fake_slurm, engine, monkeypatch)
    assert options["partition"] == "short"
    assert options["account"] == "chem"
    assert options["qos"] == "normal"
    assert options["time"] == "2"
    assert options["constraint"] == "avx2"
    assert options["chdir"] == fake_slurm.jobs()[0]["dir"]
    text = script(fake_slurm)
    # Every directive comes before the first command.
    assert text.rindex("#SBATCH") < text.index("\ncd ")


@pytest.mark.parametrize(
    ("state", "message"),
    [
        ("TIMEOUT", "stopped at its time limit"),
        ("OUT_OF_MEMORY", "OUT_OF_MEMORY"),
        ("NODE_FAIL", "NODE_FAIL"),
        ("CANCELLED by 1234", "CANCELLED by 1234"),
    ],
)
def test_stopped_jobs(fake_gaussian, fake_slurm, tmp_path, monkeypatch, state, message):
    monkeypatch.setenv(MODE_VARIABLE, "idle")
    engine = gaussian(tmp_path / "jobs")
    thread, box = in_thread(lambda: engine.energy(h2()))
    (job,) = fake_slurm.wait_for(1)
    fake_slurm.change(job["id"], status="completed", slurm_state=state)
    thread.join(20)
    assert isinstance(box.get("error"), EngineError)
    assert message in str(box["error"])
    assert f"job {job['id']}" in str(box["error"])


def test_one_status_query_for_many_jobs(
    fake_gaussian, fake_slurm, tmp_path, monkeypatch
):
    monkeypatch.setenv(MODE_VARIABLE, "idle")
    engine = gaussian(tmp_path / "jobs", runner=runner(poll_interval=0.3))
    threads = [
        in_thread(lambda i=i: engine.energy(h2(1.3 + 0.03 * i, f"M{i}")))
        for i in range(10)
    ]
    jobs = fake_slurm.wait_for(10)
    ids = {j["id"] for j in jobs}
    # Let one poll see all ten jobs in the queue.
    first = len(fake_slurm.calls("squeue"))
    while len(fake_slurm.calls("squeue")) < first + 2:
        threading.Event().wait(0.05)
    for job in jobs:
        fake_slurm.start(job["id"])
    for thread, _ in threads:
        thread.join(30)
    assert all(isinstance(box.get("value"), float) for _, box in threads)
    for call in fake_slurm.calls("squeue"):
        # One command for each poll, which names the jobs that are not complete.
        named = set(call[call.index("-j") + 1].split(","))
        assert named <= ids
    assert any(
        set(c[c.index("-j") + 1].split(",")) == ids for c in fake_slurm.calls("squeue")
    )


def test_ctrl_c_while_waiting(fake_gaussian, fake_slurm, tmp_path, monkeypatch):
    monkeypatch.setenv(MODE_VARIABLE, "idle")
    engine = gaussian(tmp_path / "jobs")

    def interrupted(futures):
        fake_slurm.wait_for(2)
        raise KeyboardInterrupt

    monkeypatch.setattr("pyvtst.parallel._wait", interrupted)
    tasks = [lambda: engine.energy(h2(1.4, "A")), lambda: engine.energy(h2(1.6, "B"))]
    with pytest.raises(KeyboardInterrupt):
        run_group(tasks, jobs=2)
    ids = {j["id"] for j in fake_slurm.jobs()}
    cancelled = {i for call in fake_slurm.calls("scancel") for i in call[1:]}
    assert cancelled == ids
    assert all(j["status"] == "removed" for j in fake_slurm.jobs())


def test_cancel_all_stops_waiting_threads(
    fake_gaussian, fake_slurm, tmp_path, monkeypatch
):
    monkeypatch.setenv(MODE_VARIABLE, "idle")
    engine = gaussian(tmp_path / "jobs")
    thread, box = in_thread(lambda: engine.energy(h2()))
    fake_slurm.wait_for(1)
    runners.cancel_all()
    thread.join(10)
    assert isinstance(box.get("error"), KeyboardInterrupt)


@pytest.mark.parametrize(
    ("text", "expected"), [("123\n", "123"), ("456;cluster\n", "456"), ("", None)]
)
def test_parsable_output(text, expected):
    assert parse_parsable(text) == expected


@pytest.mark.parametrize(
    ("state", "kind"),
    [
        ("PENDING", "queued"),
        ("RUNNING", "running"),
        ("COMPLETED", "done"),
        ("FAILED", "done"),
        ("TIMEOUT", "failed"),
        ("CANCELLED by 12", "failed"),
        ("PREEMPTED", "failed"),
        ("BOOT_FAIL", "failed"),
        ("DEADLINE", "failed"),
    ],
)
def test_states(state, kind):
    assert slurm_state(state).kind == kind
