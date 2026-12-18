"""HTCondorRunner against fake HTCondor commands."""

import threading
from pathlib import Path

import pytest

from pyvtst import Molecule
from pyvtst.engines import CachedEngine, GaussianEngine, OrcaEngine
from pyvtst.optimizers import GaussianOptimizer
from pyvtst.ports import EngineError, JobsPendingError
from pyvtst.programs import HTCondorRunner
from pyvtst.programs.htcondor import condor_arguments, driver_description
from pyvtst.programs.runners import Command, Job, Resources
from pyvtst.programs.scheduler import RECORD_NAME
from pyvtst.stores import MemoryStore
from tests.fakes.gaussian import tilted_h3
from tests.fakes.program import python_program
from tests.fakes.scheduler import MODE_VARIABLE, record_of


def runner(**kwargs):
    kwargs.setdefault("poll_interval", 0.05)
    made = HTCondorRunner(**kwargs)
    made.status_grace = 0.3
    return made


def h2(distance=1.5, name="H2"):
    return Molecule(
        ["H", "H"], [[0.0, 0.0, 0.0], [distance, 0.0, 0.0]], name=name, units="bohr"
    )


def gaussian(workdir, **kwargs):
    kwargs.setdefault("runner", runner())
    return GaussianEngine("HF", "STO-3G", workdir=workdir, **kwargs)


def description(fake, index=0):
    return fake.jobs()[index]["description"]


def script(fake, index=0):
    job = fake.jobs()[index]
    return (fake_dir(job) / "job.sh").read_text()


def fake_dir(job):
    return Path(job["dir"])


def in_thread(func):
    """Run ``func`` in a thread; return the thread and its result box."""
    box = {}

    def work():
        try:
            box["value"] = func()
        except BaseException as exc:
            box["error"] = exc

    thread = threading.Thread(target=work)
    thread.start()
    return thread, box


# --- construction ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "name"),
    [
        ({"poll_interval": 0}, "poll_interval"),
        ({"poll_interval": -1}, "poll_interval"),
        ({"queue_timeout": 0}, "queue_timeout"),
        ({"memory_mb": 0}, "memory_mb"),
        ({"memory_mb": 1.5}, "memory_mb"),
        ({"setup": "module load g16"}, "setup"),
        ({"extra": [1]}, "extra"),
        ({"wait": "no"}, "wait"),
        ({"requirements": ""}, "requirements"),
        ({"transfer_files": 1}, "transfer_files"),
    ],
)
def test_bad_arguments(kwargs, name):
    with pytest.raises(ValueError, match=name):
        HTCondorRunner(**kwargs)


def test_missing_scheduler_commands(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="condor_submit"):
        HTCondorRunner()


def test_construction_runs_no_command(fake_htcondor):
    HTCondorRunner()
    assert fake_htcondor.calls() == []


# --- job script and requests -------------------------------------------------------


def test_setup_lines_run_first(fake_htcondor, tmp_path):
    prog = python_program(
        tmp_path / "bin" / "mark",
        "import os\nopen('job.log', 'w').write(os.environ.get('MARK', ''))",
    )
    directory = tmp_path / "jobs" / "0001-mark"
    directory.mkdir(parents=True)
    job = Job(directory, "mark", (Command((str(prog),)),))
    outcome = runner(setup=["export MARK=1"]).run(job)
    assert outcome.statuses == (0,)
    assert (directory / "job.log").read_text() == "1"


def test_hessian_through_htcondor(fake_gaussian, fake_htcondor, tmp_path):
    engine = gaussian(tmp_path / "jobs")
    local = GaussianEngine("HF", "STO-3G")
    mol = tilted_h3()
    result = engine.hessian(mol)
    assert result == pytest.approx(local.hessian(mol))
    assert len(fake_htcondor.calls("condor_submit")) == 1
    text = script(fake_htcondor)
    assert text.index("job.gjf") < text.index("formchk")


def test_file_transfer(fake_gaussian, fake_htcondor, tmp_path):
    engine = gaussian(tmp_path / "jobs")
    engine.gradient(tilted_h3())
    (job,) = fake_htcondor.jobs()
    assert job["transfer"]
    assert job["inputs"] == ["job.gjf"]
    assert (fake_dir(job) / "job.fchk").is_file()


def test_program_failure_on_a_compute_node(
    fake_gaussian, fake_htcondor, tmp_path, monkeypatch
):
    monkeypatch.setenv("FAKE_G16_MODE", "error")
    with pytest.raises(EngineError, match="error termination") as caught:
        gaussian(tmp_path / "jobs").energy(tilted_h3())
    assert "Error termination" in str(caught.value)


def test_gaussian_found_on_the_compute_node(fake_htcondor, tmp_path, monkeypatch):
    monkeypatch.delenv("PYVTST_G16", raising=False)
    monkeypatch.delenv("PYVTST_FORMCHK", raising=False)
    monkeypatch.setenv(MODE_VARIABLE, "idle")
    engine = gaussian(
        tmp_path / "jobs", runner=runner(setup=["module load gaussian"], wait=False)
    )
    with pytest.raises(JobsPendingError):
        engine.energy(h2())
    text = script(fake_htcondor)
    assert "\ng16 job.gjf\n" in text
    assert text.index("module load gaussian") < text.index("g16 job.gjf")


def test_orca_path_on_the_compute_nodes(fake_htcondor, tmp_path, monkeypatch):
    monkeypatch.delenv("PYVTST_ORCA", raising=False)
    monkeypatch.setenv(MODE_VARIABLE, "idle")
    engine = OrcaEngine(
        "HF",
        "3-21G",
        executable="/opt/orca/orca",
        workdir=tmp_path / "jobs",
        runner=runner(wait=False),
    )
    with pytest.raises(JobsPendingError):
        engine.energy(h2())
    assert "/opt/orca/orca job.inp > job.out 2> job.err" in script(fake_htcondor)


def pending_description(fake, engine, monkeypatch):
    monkeypatch.setenv(MODE_VARIABLE, "idle")
    with pytest.raises(JobsPendingError):
        engine.energy(h2())
    return description(fake)


def test_orca_memory_request(fake_orca, fake_htcondor, tmp_path, monkeypatch):
    engine = OrcaEngine(
        "HF",
        "3-21G",
        nprocs=8,
        maxcore=2000,
        workdir=tmp_path / "jobs",
        runner=runner(wait=False),
    )
    sub = pending_description(fake_htcondor, engine, monkeypatch)
    assert sub["request_cpus"] == "8"
    assert sub["request_memory"] == "20000"


def test_gaussian_memory_request(fake_gaussian, fake_htcondor, tmp_path, monkeypatch):
    engine = gaussian(
        tmp_path / "jobs", nprocs=4, memory="4GB", runner=runner(wait=False)
    )
    sub = pending_description(fake_htcondor, engine, monkeypatch)
    assert sub["request_cpus"] == "4"
    assert sub["request_memory"] == "5120"


def test_explicit_memory(fake_gaussian, fake_htcondor, tmp_path, monkeypatch):
    engine = gaussian(tmp_path / "jobs", runner=runner(memory_mb=6000, wait=False))
    sub = pending_description(fake_htcondor, engine, monkeypatch)
    assert sub["request_memory"] == "6000"


def test_wall_time_and_requirements(
    fake_gaussian, fake_htcondor, tmp_path, monkeypatch
):
    engine = gaussian(
        tmp_path / "jobs",
        timeout=90,
        runner=runner(
            requirements='(OpSys == "LINUX")', extra=["+Group = 1"], wait=False
        ),
    )
    sub = pending_description(fake_htcondor, engine, monkeypatch)
    assert sub["periodic_remove"] == (
        "(JobStatus == 2) && (time() - JobCurrentStartDate > 120)"
    )
    assert sub["requirements"] == '(OpSys == "LINUX")'
    assert sub["+group"] == "1"


def test_no_wall_time_without_timeout(
    fake_gaussian, fake_htcondor, tmp_path, monkeypatch
):
    sub = pending_description(
        fake_htcondor,
        gaussian(tmp_path / "jobs", runner=runner(wait=False)),
        monkeypatch,
    )
    assert "periodic_remove" not in sub


def test_shared_file_system(fake_gaussian, fake_htcondor, tmp_path):
    engine = gaussian(tmp_path / "jobs", runner=runner(transfer_files=False))
    engine.energy(h2())
    (job,) = fake_htcondor.jobs()
    assert job["description"]["should_transfer_files"] == "NO"
    assert f"cd {fake_dir(job)}" in script(fake_htcondor)


# --- job states ------------------------------------------------------------------


def test_job_does_not_start(fake_gaussian, fake_htcondor, tmp_path, monkeypatch):
    monkeypatch.setenv(MODE_VARIABLE, "idle")
    engine = gaussian(tmp_path / "jobs", runner=runner(queue_timeout=1))
    with pytest.raises(EngineError, match="did not start within 1 s") as caught:
        engine.energy(h2())
    (job,) = fake_htcondor.jobs()
    assert f"job {job['id']}" in str(caught.value)
    assert job["status"] == "removed"
    assert record_of(fake_dir(job))["state"] == "failed"


def test_held_job(fake_gaussian, fake_htcondor, tmp_path, monkeypatch):
    monkeypatch.setenv(MODE_VARIABLE, "idle")
    engine = gaussian(tmp_path / "jobs")
    thread, box = in_thread(lambda: engine.energy(h2()))
    (job,) = fake_htcondor.wait_for(1)
    fake_htcondor.change(
        job["id"], status="held", hold_reason="Error from slot: memory limit"
    )
    thread.join(20)
    assert isinstance(box.get("error"), EngineError)
    assert "memory limit" in str(box["error"])
    assert f"job {job['id']}" in str(box["error"])
    assert fake_htcondor.job(job["id"])["status"] == "removed"


@pytest.mark.parametrize(
    ("reason", "message"),
    [
        (
            "The job attribute PeriodicRemove expression '...' evaluated to TRUE",
            "stopped at its time limit",
        ),
        ("via condor_rm (by user other)", "removed (via condor_rm"),
    ],
)
def test_removed_job(
    fake_gaussian, fake_htcondor, tmp_path, monkeypatch, reason, message
):
    monkeypatch.setenv(MODE_VARIABLE, "idle")
    engine = gaussian(tmp_path / "jobs")
    thread, box = in_thread(lambda: engine.energy(h2()))
    (job,) = fake_htcondor.wait_for(1)
    fake_htcondor.change(job["id"], status="removed", remove_reason=reason)
    thread.join(20)
    assert isinstance(box.get("error"), EngineError)
    assert message in str(box["error"])
    assert f"job {job['id']}" in str(box["error"])


def test_job_without_status_file(fake_gaussian, fake_htcondor, tmp_path, monkeypatch):
    monkeypatch.setenv(MODE_VARIABLE, "idle")
    engine = gaussian(tmp_path / "jobs")
    thread, box = in_thread(lambda: engine.energy(h2()))
    (job,) = fake_htcondor.wait_for(1)
    fake_htcondor.change(job["id"], status="completed", exit_code=1)
    thread.join(20)
    assert "without writing pyvtst-status" in str(box.get("error"))


def test_failed_job_does_not_stop_the_others(
    fake_gaussian, fake_htcondor, tmp_path, monkeypatch
):
    monkeypatch.setenv(MODE_VARIABLE, "idle")
    engine = gaussian(tmp_path / "jobs")
    first, first_box = in_thread(lambda: engine.energy(h2(1.4, "A")))
    second, second_box = in_thread(lambda: engine.energy(h2(1.6, "B")))
    jobs = fake_htcondor.wait_for(2)
    fake_htcondor.change(jobs[0]["id"], status="held", hold_reason="bad slot")
    fake_htcondor.start(jobs[1]["id"])
    first.join(20)
    second.join(20)
    errors = [b.get("error") for b in (first_box, second_box)]
    values = [b.get("value") for b in (first_box, second_box)]
    assert sum(isinstance(e, EngineError) for e in errors) == 1
    assert sum(isinstance(v, float) for v in values) == 1


def test_one_status_query_for_many_jobs(
    fake_gaussian, fake_htcondor, tmp_path, monkeypatch
):
    monkeypatch.setenv(MODE_VARIABLE, "idle")
    engine = gaussian(tmp_path / "jobs", runner=runner(poll_interval=0.2))
    threads = [
        in_thread(lambda i=i: engine.energy(h2(1.3 + 0.05 * i, f"M{i}")))
        for i in range(5)
    ]
    jobs = fake_htcondor.wait_for(5)
    ids = {j["id"] for j in jobs}
    before = len(fake_htcondor.calls("condor_q"))
    for job in jobs:
        fake_htcondor.start(job["id"])
    for thread, _ in threads:
        thread.join(30)
    assert all(isinstance(box.get("value"), float) for _, box in threads)
    queries = fake_htcondor.calls("condor_q")
    # Each query names every job that the runner still waits for.
    assert any(set(q[1:6]) == ids for q in queries)
    assert len(queries) - before < 5 * 10


def test_scheduler_without_workdir(fake_htcondor):
    with pytest.raises(ValueError, match="workdir"):
        GaussianOptimizer(runner=HTCondorRunner(), executable="/apps/g16")


def test_record_is_written(fake_gaussian, fake_htcondor, tmp_path):
    gaussian(tmp_path / "jobs").energy(h2())
    (job,) = fake_htcondor.jobs()
    record = record_of(fake_dir(job))
    assert record["scheduler"] == "htcondor"
    assert record["identifier"] == job["id"]
    assert record["state"] == "submitted"
    assert len(record["fingerprint"]) == 64
    assert (fake_dir(job) / RECORD_NAME).is_file()


def test_resources_reach_the_job(tmp_path):
    job = Job(tmp_path, "x", (), Resources(cpus=2))
    assert job.resources.cpus == 2


def test_cached_engine_stores_the_result(fake_gaussian, fake_htcondor, tmp_path):
    store = MemoryStore()
    engine = CachedEngine(gaussian(tmp_path / "jobs"), store)
    first = engine.energy(h2())
    assert engine.energy(h2()) == first
    assert len(fake_htcondor.calls("condor_submit")) == 1


def test_condor_arguments_quote_spaces_and_quotes():
    assert condor_arguments(["-m", "a b", "it's", ""]) == "\"'-m' 'a b' 'it''s' ''\""
    assert condor_arguments(['say "x"']) == '"\'say ""x""\'"'


def test_driver_description_lines():
    text = driver_description(
        Path("/venv/bin/python"), ["-m", "pyvtst", "/c/h3.toml"], Path("/c"), "h3"
    )
    lines = text.splitlines()
    assert lines[0] == "universe = local"
    # Path() gives the separator of the platform, as the description does.
    assert f"executable = {Path('/venv/bin/python')}" in lines
    assert "arguments = \"'-m' 'pyvtst' '/c/h3.toml'\"" in lines
    assert f"initialdir = {Path('/c')}" in lines
    assert "getenv = true" in lines
    assert "output = h3-driver.stdout" in lines
    assert "error = h3-driver.stderr" in lines
    assert "log = h3-driver.log" in lines
    assert lines[-1] == "queue"
