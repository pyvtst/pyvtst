import threading
import time
from functools import partial

import pytest

from pyvtst.programs import gaussian, orca
from pyvtst.programs.runners import (
    Command,
    Job,
    JobOutcome,
    LocalRunner,
    Resources,
    Runner,
    cancel_all,
    check_runner,
)
from tests.fakes.program import python_program


def program(tmp_path, name, source):
    return str(python_program(tmp_path / name, source))


def job(tmp_path, *commands, wall_time=None):
    return Job(tmp_path, "test", tuple(commands), Resources(wall_time=wall_time))


def test_commands_run_in_order(tmp_path):
    prog = program(
        tmp_path,
        "add",
        "import sys\nopen('order.txt', 'a').write(sys.argv[1])\nprint(sys.argv[1])",
    )
    outcome = LocalRunner().run(
        job(tmp_path, Command((prog, "a")), Command((prog, "b")))
    )
    assert (tmp_path / "order.txt").read_text() == "ab"
    assert outcome.statuses == (0, 0)
    assert [o.strip() for o in outcome.outputs] == ["a", "b"]
    assert not outcome.timed_out


def test_command_is_skipped_without_its_file(tmp_path):
    prog = program(tmp_path, "mark", "open('ran.txt', 'w').write('x')")
    outcome = LocalRunner().run(job(tmp_path, Command((prog,), requires="needed.dat")))
    assert outcome.statuses == ()
    assert not (tmp_path / "ran.txt").exists()


def test_command_runs_when_its_file_exists(tmp_path):
    (tmp_path / "needed.dat").write_text("x")
    prog = program(tmp_path, "mark", "open('ran.txt', 'w').write('x')")
    outcome = LocalRunner().run(job(tmp_path, Command((prog,), requires="needed.dat")))
    assert outcome.statuses == (0,)
    assert (tmp_path / "ran.txt").exists()


def test_output_goes_to_files(tmp_path):
    prog = program(
        tmp_path, "talk", "import sys\nprint('out')\nprint('err', file=sys.stderr)"
    )
    outcome = LocalRunner().run(
        job(tmp_path, Command((prog,), stdout="o.txt", stderr="e.txt"))
    )
    assert outcome.outputs == ("",)
    assert (tmp_path / "o.txt").read_text().strip() == "out"
    assert (tmp_path / "e.txt").read_text().strip() == "err"


def test_program_that_cannot_start(tmp_path):
    outcome = LocalRunner().run(job(tmp_path, Command((str(tmp_path / "none"),))))
    assert outcome.statuses == (None,)


def test_timeout_stops_the_job(tmp_path):
    slow = program(tmp_path, "slow", "import time\ntime.sleep(30)")
    mark = program(tmp_path, "mark", "open('ran.txt', 'w').write('x')")
    start = time.monotonic()
    outcome = LocalRunner().run(
        job(tmp_path, Command((slow,)), Command((mark,)), wall_time=0.5)
    )
    assert outcome.timed_out
    assert time.monotonic() - start < 10
    assert not (tmp_path / "ran.txt").exists()


def test_cancel_from_another_thread(tmp_path):
    slow = program(
        tmp_path, "slow", "import time\nopen('started', 'w').close()\ntime.sleep(30)"
    )
    mark = program(tmp_path, "mark", "open('ran.txt', 'w').write('x')")
    runner = LocalRunner()
    result: dict[str, object] = {}

    def work():
        try:
            result["outcome"] = runner.run(
                job(tmp_path, Command((slow,)), Command((mark,)))
            )
        except KeyboardInterrupt:
            result["interrupted"] = True

    thread = threading.Thread(target=work)
    thread.start()
    deadline = time.monotonic() + 20
    while not (tmp_path / "started").exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    runner.cancel()
    thread.join(20)
    assert not thread.is_alive()
    assert result.get("interrupted")
    assert not (tmp_path / "ran.txt").exists()


def test_runner_is_usable_after_cancel(tmp_path):
    runner = LocalRunner()
    runner.cancel()
    prog = program(tmp_path, "ok", "print('ok')")
    assert runner.run(job(tmp_path, Command((prog,)))).statuses == (0,)


def test_cancel_all_reaches_every_runner(monkeypatch):
    runners = [LocalRunner(), LocalRunner()]
    cancelled: list[LocalRunner] = []
    for r in runners:
        monkeypatch.setattr(r, "cancel", partial(cancelled.append, r))
    cancel_all()
    assert all(r in cancelled for r in runners)


def test_runner_protocol_and_check():
    assert isinstance(LocalRunner(), Runner)
    runner = LocalRunner()
    assert check_runner(runner) is runner
    with pytest.raises(TypeError, match="runner"):
        check_runner("htcondor")
    assert LocalRunner().needs_workdir is False
    assert LocalRunner().checks_executables is True
    assert repr(LocalRunner()) == "LocalRunner()"


def test_wall_time_used_up_before_a_command(tmp_path):
    mark = program(tmp_path, "mark", "open('ran.txt', 'w').write('x')")
    outcome = LocalRunner().run(job(tmp_path, Command((mark,)), wall_time=1e-9))
    assert outcome.timed_out
    assert outcome.statuses == ()
    assert not (tmp_path / "ran.txt").exists()


class ReasonRunner:
    """A runner whose jobs fail with a scheduler reason."""

    needs_workdir = False
    checks_executables = True

    def run(self, job):
        return JobOutcome((), (), reason="held: memory limit")

    def cancel(self):
        pass


def test_gaussian_reports_the_scheduler_reason(tmp_path):
    settings = gaussian.RunSettings("g16", "formchk", runner=ReasonRunner())
    result = gaussian.run_job(settings, "deck", "sp")
    assert result.failure == "Gaussian job failed: held: memory limit"
    assert result.fchk is None


def test_orca_reports_the_scheduler_reason(tmp_path):
    settings = orca.RunSettings("orca", runner=ReasonRunner())
    result = orca.run_job(settings, "deck", "sp")
    assert result.failure == "ORCA job failed: held: memory limit"


def test_gaussian_memory_that_cannot_be_converted_runs_locally(tmp_path):
    seen = []

    class Recorder(ReasonRunner):
        def run(self, job):
            seen.append(job.resources.memory_mb)
            return super().run(job)

    gaussian.run_job(
        gaussian.RunSettings("g16", "formchk", memory="lots", runner=Recorder()),
        "deck",
        "sp",
    )
    gaussian.run_job(
        gaussian.RunSettings("g16", "formchk", memory="2GB", runner=Recorder()),
        "deck",
        "sp",
    )
    assert seen == [None, 2048]
