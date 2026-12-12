from pathlib import Path

from pyvtst.ports import EngineError, JobsPendingError, PendingJob


def test_jobs_and_message(tmp_path):
    job = PendingJob("htcondor", "12.0", tmp_path / "0001-sp")
    error = JobsPendingError([job])
    assert error.jobs == (job,)
    assert job.directory == tmp_path / "0001-sp"
    assert "1 scheduler job is not finished" in str(error)
    assert "again later" in str(error)


def test_plural_and_duplicates_removed():
    a = PendingJob("htcondor", "1", Path("a"))
    b = PendingJob("htcondor", "2", Path("b"))
    error = JobsPendingError([a, b, a])
    assert error.jobs == (a, b)
    assert "2 scheduler jobs are not finished" in str(error)


def test_is_not_an_engine_error():
    error = JobsPendingError([])
    assert isinstance(error, RuntimeError)
    assert not isinstance(error, EngineError)
