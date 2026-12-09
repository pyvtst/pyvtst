"""Job records, attachment after a restart and the no-wait mode."""

import threading
from pathlib import Path

import pytest

from pyvtst import Molecule
from pyvtst.engines import CachedEngine, GaussianEngine, OrcaEngine
from pyvtst.ports import EngineError, JobsPendingError, PendingJob
from pyvtst.programs import HTCondorRunner, SlurmRunner
from pyvtst.programs.runners import Command, Job, Resources
from pyvtst.programs.scheduler import job_fingerprint
from pyvtst.stores import MemoryStore
from tests.fakes.scheduler import MODE_VARIABLE, record_of
from tests.test_reaction import mep_reaction

RUNNERS = {"htcondor": HTCondorRunner, "slurm": SlurmRunner}


@pytest.fixture(params=sorted(RUNNERS))
def scheduler(request):
    """The name of the runner and its fake commands."""
    fake = request.getfixturevalue(f"fake_{request.param}")
    return request.param, fake


def make_runner(name, **kwargs):
    kwargs.setdefault("poll_interval", 0.05)
    runner = RUNNERS[name](**kwargs)
    runner.status_grace = 0.3
    return runner


def h2(distance, name):
    return Molecule(
        ["H", "H"], [[0.0, 0.0, 0.0], [distance, 0.0, 0.0]], name=name, units="bohr"
    )


MOLECULES = [h2(1.3, "A"), h2(1.5, "B"), h2(1.7, "C")]


def gaussian(workdir, runner):
    return GaussianEngine("HF", "STO-3G", workdir=workdir, runner=runner)


def submit_three(name, workdir, monkeypatch):
    """Submit three jobs without a wait; they stay in the queue."""
    monkeypatch.setenv(MODE_VARIABLE, "idle")
    engine = gaussian(workdir, make_runner(name, wait=False))
    pending: list[PendingJob] = []
    for mol in MOLECULES:
        with pytest.raises(JobsPendingError) as caught:
            engine.energy(mol)
        pending.extend(caught.value.jobs)
    monkeypatch.delenv(MODE_VARIABLE)
    return pending


def submissions(fake):
    return len(fake.calls("condor_submit")) + len(fake.calls("sbatch"))


def cancellations(fake):
    return len(fake.calls("condor_rm")) + len(fake.calls("scancel"))


# --- fingerprints ------------------------------------------------------------------


def built_job(tmp_path, name, deck="deck", cpus=1):
    directory = tmp_path / name
    directory.mkdir()
    (directory / "job.gjf").write_text(deck)
    return Job(
        directory,
        "sp-H2",
        (Command(("g16", "job.gjf")),),
        Resources(cpus=cpus, memory_mb=2048),
        inputs=("job.gjf",),
    )


def test_same_job_gives_the_same_fingerprint(tmp_path):
    a = job_fingerprint("htcondor", built_job(tmp_path, "a"))
    b = job_fingerprint("htcondor", built_job(tmp_path, "b"))
    assert a == b


@pytest.mark.parametrize(
    "change", [{"deck": "other"}, {"cpus": 2}], ids=["deck", "nprocs"]
)
def test_different_job_gives_another_fingerprint(tmp_path, change):
    a = job_fingerprint("htcondor", built_job(tmp_path, "a"))
    b = job_fingerprint("htcondor", built_job(tmp_path, "b", **change))
    assert a != b


def test_scheduler_is_part_of_the_fingerprint(tmp_path):
    job = built_job(tmp_path, "a")
    assert job_fingerprint("htcondor", job) != job_fingerprint("slurm", job)


@pytest.mark.parametrize("program", ["gaussian", "orca"])
def test_engine_jobs_give_the_same_fingerprint(
    program, fake_gaussian, fake_orca, fake_htcondor, tmp_path, monkeypatch
):
    monkeypatch.setenv(MODE_VARIABLE, "idle")
    prints: list[str] = []
    for nprocs in (1, 1, 2):
        runner = make_runner("htcondor", wait=False)
        workdir = tmp_path / f"jobs-{len(prints)}"
        engine: GaussianEngine | OrcaEngine
        if program == "gaussian":
            engine = GaussianEngine(
                "HF", "STO-3G", nprocs=nprocs, workdir=workdir, runner=runner
            )
        else:
            engine = OrcaEngine(
                "HF", "STO-3G", nprocs=nprocs, workdir=workdir, runner=runner
            )
        with pytest.raises(JobsPendingError):
            engine.energy(MOLECULES[0])
        (directory,) = workdir.iterdir()
        prints.append(record_of(directory)["fingerprint"])
    assert prints[0] == prints[1]
    assert prints[0] != prints[2]


# --- no-wait mode -------------------------------------------------------------------


def test_submit_and_stop(fake_gaussian, scheduler, tmp_path, monkeypatch):
    name, fake = scheduler
    monkeypatch.setenv(MODE_VARIABLE, "idle")
    engine = gaussian(tmp_path / "jobs", make_runner(name, wait=False))
    with pytest.raises(JobsPendingError) as caught:
        engine.energy(MOLECULES[0])
    (job,) = fake.jobs()
    (pending,) = caught.value.jobs
    assert pending.scheduler == name
    assert pending.identifier == job["id"]
    assert pending.directory == Path(job["dir"])
    assert submissions(fake) == 1


def test_result_after_the_job_finished(fake_gaussian, scheduler, tmp_path, monkeypatch):
    name, fake = scheduler
    (pending,) = submit_three(name, tmp_path / "jobs", monkeypatch)[:1]
    fake.start(pending.identifier)
    fake.wait_until_ended([pending.identifier])  # the other two stay queued
    engine = gaussian(tmp_path / "jobs", make_runner(name, wait=False))
    energy = engine.energy(MOLECULES[0])
    assert energy == pytest.approx(GaussianEngine("HF", "STO-3G").energy(MOLECULES[0]))
    assert submissions(fake) == 3


def test_pending_jobs_are_not_cached_as_failures(
    fake_gaussian, scheduler, tmp_path, monkeypatch
):
    name, fake = scheduler
    monkeypatch.setenv(MODE_VARIABLE, "idle")
    store = MemoryStore()
    workdir = tmp_path / "jobs"
    cached = CachedEngine(gaussian(workdir, make_runner(name, wait=False)), store)
    with pytest.raises(JobsPendingError):
        cached.energy(MOLECULES[0])
    assert list(store.keys()) == []
    fake.start(fake.jobs()[0]["id"])
    fake.wait_until_ended()
    cached = CachedEngine(gaussian(workdir, make_runner(name, wait=False)), store)
    cached.energy(MOLECULES[0])
    assert list(store.keys())
    assert submissions(fake) == 1


def test_no_wait_jobs_stay(fake_gaussian, scheduler, tmp_path, monkeypatch):
    name, fake = scheduler
    submit_three(name, tmp_path / "jobs", monkeypatch)
    assert cancellations(fake) == 0
    assert all(j["status"] == "queued" for j in fake.jobs())


# --- attachment after a restart -------------------------------------------------------


def test_restart_while_jobs_run(fake_gaussian, scheduler, tmp_path, monkeypatch):
    name, fake = scheduler
    pending = submit_three(name, tmp_path / "jobs", monkeypatch)
    engine = gaussian(tmp_path / "jobs", make_runner(name))
    for job in pending:
        fake.start(job.identifier)
    energies = [engine.energy(mol) for mol in MOLECULES]
    local = GaussianEngine("HF", "STO-3G")
    assert energies == pytest.approx([local.energy(m) for m in MOLECULES])
    assert submissions(fake) == 3
    # The new directories with only the input are removed.
    assert len(list((tmp_path / "jobs").iterdir())) == 3


def test_restart_after_the_jobs_finished(
    fake_gaussian, scheduler, tmp_path, monkeypatch
):
    name, fake = scheduler
    for job in submit_three(name, tmp_path / "jobs", monkeypatch):
        fake.start(job.identifier)
    fake.wait_until_ended()
    engine = gaussian(tmp_path / "jobs", make_runner(name))
    for mol in MOLECULES:
        engine.energy(mol)
    assert submissions(fake) == 3


def test_failed_job_is_submitted_again(fake_gaussian, scheduler, tmp_path, monkeypatch):
    name, fake = scheduler
    pending = submit_three(name, tmp_path / "jobs", monkeypatch)
    fake.change(pending[0].identifier, status="removed", remove_reason="by admin")
    for job in pending[1:]:
        fake.start(job.identifier)
    engine = gaussian(tmp_path / "jobs", make_runner(name))
    for mol in MOLECULES:
        engine.energy(mol)
    assert submissions(fake) == 4
    directories = sorted(Path(j["dir"]) for j in fake.jobs())
    assert len(set(directories)) == 4


def test_cancelled_job_is_submitted_again(
    fake_gaussian, scheduler, tmp_path, monkeypatch
):
    name, fake = scheduler
    monkeypatch.setenv(MODE_VARIABLE, "idle")
    runner = make_runner(name)
    engine = gaussian(tmp_path / "jobs", runner)
    box = {}

    def work():
        try:
            engine.energy(MOLECULES[0])
        except KeyboardInterrupt as exc:
            box["error"] = exc

    thread = threading.Thread(target=work)
    thread.start()
    (job,) = fake.wait_for(1)
    runner.cancel()
    thread.join(20)
    assert isinstance(box.get("error"), KeyboardInterrupt)
    assert record_of(Path(job["dir"]))["state"] == "cancelled"
    assert cancellations(fake) == 1
    monkeypatch.delenv(MODE_VARIABLE)
    gaussian(tmp_path / "jobs", make_runner(name)).energy(MOLECULES[0])
    assert submissions(fake) == 2


def test_rejected_log_is_not_reused(fake_orca, scheduler, tmp_path, monkeypatch):
    name, fake = scheduler
    workdir = tmp_path / "jobs"
    monkeypatch.setenv("FAKE_ORCA_MODE", "scf_error")
    with pytest.raises(EngineError, match="error termination"):
        OrcaEngine("HF", "STO-3G", workdir=workdir, runner=make_runner(name)).energy(
            MOLECULES[0]
        )
    (first,) = fake.jobs()
    assert record_of(Path(first["dir"]))["state"] == "failed"
    monkeypatch.delenv("FAKE_ORCA_MODE")
    OrcaEngine("HF", "STO-3G", workdir=workdir, runner=make_runner(name)).energy(
        MOLECULES[0]
    )
    assert submissions(fake) == 2


def test_unreadable_record_is_not_used(fake_gaussian, scheduler, tmp_path, monkeypatch):
    name, fake = scheduler
    (job,) = submit_three(name, tmp_path / "jobs", monkeypatch)[:1]
    (job.directory / "pyvtst-job.json").write_text("{not json")
    gaussian(tmp_path / "jobs", make_runner(name)).energy(MOLECULES[0])
    assert submissions(fake) == 4


# --- cache across runners -------------------------------------------------------------


def test_cache_hit_across_runners(fake_gaussian, fake_htcondor, tmp_path):
    pytest.importorskip("h5py")
    store = str(tmp_path / "store.h5")
    local = GaussianEngine("HF", "STO-3G")
    mep_reaction(local, store=store).optimize()
    remote = gaussian(tmp_path / "jobs", make_runner("htcondor"))
    mep_reaction(remote, store=store).optimize()
    assert submissions(fake_htcondor) == 0
