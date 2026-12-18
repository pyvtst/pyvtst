"""SIGTERM stops the pyvtst command as Ctrl-C does, with exit code 143."""

import signal
import subprocess
import sys
import threading
from datetime import datetime

import pytest

from pyvtst.inputfile import DEFAULT_REGISTRY, load
from pyvtst.inputfile.build import RunLog, Terminated
from pyvtst.inputfile.cli import _execute_with_sigterm, main
from pyvtst.inputfile.report import render
from tests.fakes.scheduler import MODE_VARIABLE
from tests.inputfile.test_gaussian import GAUSSIAN_INPUT
from tests.inputfile.test_scheduler import submissions, with_scheduler

posix = pytest.mark.skipif(sys.platform == "win32", reason="needs POSIX signals")


def empty_log(write):
    spec = load(write(GAUSSIAN_INPUT))
    return RunLog(spec, DEFAULT_REGISTRY, datetime.now().astimezone())


def test_report_names_sigterm(write):
    log = empty_log(write)
    log.exception = Terminated()
    assert render(log).splitlines()[-1].endswith("terminated by SIGTERM")


@posix
@pytest.mark.skipif(
    threading.current_thread() is not threading.main_thread(),
    reason="a signal handler needs the main thread",
)
def test_handler_is_restored_and_marks_the_cause(write):
    before = signal.getsignal(signal.SIGTERM)
    log = empty_log(write)

    def call():
        try:
            signal.raise_signal(signal.SIGTERM)
        except KeyboardInterrupt as exc:
            log.exception = exc
        return log

    result = _execute_with_sigterm(call)
    assert isinstance(result.exception, Terminated)
    assert signal.getsignal(signal.SIGTERM) is before


@posix
def test_ctrl_c_is_not_terminated(write):
    log = empty_log(write)
    log.exception = KeyboardInterrupt()
    assert not isinstance(_execute_with_sigterm(lambda: log).exception, Terminated)


def test_no_handler_outside_the_main_thread(write):
    before = signal.getsignal(signal.SIGTERM)
    log = empty_log(write)
    seen = []

    def call():
        seen.append(signal.getsignal(signal.SIGTERM))
        return log

    thread = threading.Thread(target=lambda: _execute_with_sigterm(call))
    thread.start()
    thread.join()
    assert seen == [before]


def test_terminated_run_gives_exit_code_143(write, tmp_path, monkeypatch, capsys):
    path = write(GAUSSIAN_INPUT)

    def terminated(spec, registry, *, jobs, wait):
        log = RunLog(spec, registry, datetime.now().astimezone())
        log.exception = Terminated()
        return log

    monkeypatch.setattr("pyvtst.inputfile.cli.execute", terminated)
    assert main([str(path)]) == 143
    assert "terminated by SIGTERM" in capsys.readouterr().err
    report = (tmp_path / "h3.out").read_text()
    assert report.splitlines()[-1].endswith("terminated by SIGTERM")


@posix
def test_sigterm_cancels_the_jobs_and_a_new_run_submits_again(
    write, fake_gaussian, fake_htcondor, monkeypatch, tmp_path
):
    monkeypatch.setenv(MODE_VARIABLE, "idle")
    path = write("jobs = 2\n" + with_scheduler())
    child = subprocess.Popen(
        [sys.executable, "-m", "pyvtst", str(path)],
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        fake_htcondor.wait_for(2)
        child.send_signal(signal.SIGTERM)
        _, err = child.communicate(timeout=60)
    finally:
        child.kill()
    assert child.returncode == 143
    assert "SIGTERM" in err
    jobs = fake_htcondor.jobs()
    removed = {i for call in fake_htcondor.calls("condor_rm") for i in call[1:]}
    assert removed == {j["id"] for j in jobs}
    report = (tmp_path / "h3.out").read_text()
    assert report.splitlines()[-1].endswith("terminated by SIGTERM")

    before = submissions(fake_htcondor)
    monkeypatch.delenv(MODE_VARIABLE)
    assert main([str(path)]) == 0
    assert submissions(fake_htcondor) > before
