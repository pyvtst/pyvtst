"""Shared process code: executable links, separate output files, job directories."""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from pyvtst.programs import process
from tests.fakes.program import python_program

# --- executable links --------------------------------------------------------


def test_symbolic_link_is_followed_when_asked(tmp_path):
    (tmp_path / "real").mkdir()
    real = python_program(tmp_path / "real" / "prog", "")
    link = tmp_path / "prog-link"
    link.symlink_to(real)
    assert process.find_executable(
        "x", "PYVTST_X", "arg", link, resolve_links=True
    ) == str(real.resolve())
    assert process.find_executable("x", "PYVTST_X", "arg", link) == str(link.absolute())


def test_wrapper_script_is_not_resolved(tmp_path):
    wrapper = python_program(tmp_path / "wrapper", "")
    assert process.find_executable(
        "x", "PYVTST_X", "arg", wrapper, resolve_links=True
    ) == str(wrapper.resolve())


def test_environment_variable_and_path_links_are_followed(tmp_path, monkeypatch):
    (tmp_path / "bin").mkdir()
    real = python_program(tmp_path / "bin" / "real-prog", "")
    link = tmp_path / "prog"
    link.symlink_to(real)
    monkeypatch.setenv("PYVTST_X", str(link))
    assert process.find_executable(
        "x", "PYVTST_X", "arg", None, resolve_links=True
    ) == str(real.resolve())
    monkeypatch.delenv("PYVTST_X")
    monkeypatch.setenv("PATH", str(tmp_path))
    # PATH lookup on Windows needs the extension of the real program.
    link2 = tmp_path / ("xprog" + real.suffix)
    link2.symlink_to(real)
    assert process.find_executable(
        "xprog", "PYVTST_X", "arg", None, resolve_links=True
    ) == str(real.resolve())


# --- separate output files ---------------------------------------------------


def test_stdout_and_stderr_go_to_separate_files(tmp_path):
    prog = python_program(
        tmp_path / "prog",
        "import sys\nprint('to stdout')\nprint('to stderr', file=sys.stderr)",
    )
    out, err = tmp_path / "job.out", tmp_path / "job.err"
    status, captured = process.execute(
        [str(prog)],
        tmp_path,
        timeout=None,
        verbose=False,
        stdout_path=out,
        stderr_path=err,
    )
    assert (status, captured) == (0, "")
    assert out.read_text() == "to stdout\n"
    assert err.read_text() == "to stderr\n"


def test_output_file_without_error_file_drops_stderr(tmp_path):
    prog = python_program(
        tmp_path / "prog",
        "import sys\nprint('to stdout')\nprint('noise', file=sys.stderr)",
    )
    out = tmp_path / "job.out"
    process.execute([str(prog)], tmp_path, timeout=None, verbose=False, stdout_path=out)
    assert out.read_text() == "to stdout\n"


def test_captured_output_merges_the_streams(tmp_path):
    prog = python_program(
        tmp_path / "prog",
        "import sys\nprint('a', flush=True)\nprint('b', file=sys.stderr)",
    )
    status, output = process.execute([str(prog)], tmp_path, timeout=None, verbose=False)
    assert status == 0
    assert sorted(output.split()) == ["a", "b"]


def test_program_that_cannot_start_reports_no_status(tmp_path):
    status, output = process.execute(
        [str(tmp_path / "missing")], tmp_path, timeout=None, verbose=False
    )
    assert status is None
    assert output


def test_program_that_cannot_start_is_named(tmp_path, monkeypatch):
    # The Windows error for a file that is not a program gives no file name.
    def refuse(*args, **kwargs):
        raise OSError(8, "Exec format error")

    monkeypatch.setattr(subprocess, "Popen", refuse)
    status, output = process.execute(
        [str(tmp_path / "prog")], tmp_path, timeout=None, verbose=False
    )
    assert status is None
    assert output == f"{tmp_path / 'prog'}: [Errno 8] Exec format error"


def test_timeout_kills_the_process_group(tmp_path):
    marker = tmp_path / "child-alive"
    child = python_program(
        tmp_path / "child",
        "import pathlib, time\ntime.sleep(1.5)\n"
        f"pathlib.Path({str(marker)!r}).write_text('x')",
    )
    parent = python_program(
        tmp_path / "parent",
        f"import subprocess, time\nsubprocess.Popen([{str(child)!r}])\ntime.sleep(60)",
    )
    with pytest.raises(subprocess.TimeoutExpired):
        process.execute([str(parent)], tmp_path, timeout=0.5, verbose=False)
    time.sleep(2.0)
    assert not marker.exists()


# --- job directories ---------------------------------------------------------


def test_taken_directory_moves_to_the_next_number(tmp_path, monkeypatch):
    # Another run took 0001-freq-H2 after this one looked for the last number.
    (tmp_path / "0001-freq-H2").mkdir()
    monkeypatch.setattr(process, "last_number", lambda root: 0)
    assert process.numbered_directory(tmp_path, "freq-H2").name == "0002-freq-H2"


def test_temporary_job_directory_is_removed(tmp_path):
    with process.job_directory(None, "x", prefix="pyvtst-test-") as path:
        assert path.name.startswith("pyvtst-test-")
        assert path.is_dir()
    assert not path.exists()


def held_files(monkeypatch, failures):
    """Make the next ``failures`` removals fail as on Windows, when a stopped
    process still holds a file; count every removal."""
    real = shutil.rmtree
    calls = []

    def rmtree(path):
        calls.append(path)
        if len(calls) <= failures:
            raise PermissionError(32, "being used by another process")
        real(path)

    monkeypatch.setattr(shutil, "rmtree", rmtree)
    monkeypatch.setattr(process, "REMOVE_PAUSE", 0.0)
    return calls


def test_removal_is_tried_again_while_a_file_is_held(tmp_path, monkeypatch):
    calls = held_files(monkeypatch, failures=2)
    (tmp_path / "job").mkdir()
    process.remove_directory(tmp_path / "job")
    assert len(calls) == 3
    assert not (tmp_path / "job").exists()


def test_removal_gives_up_with_a_warning(tmp_path, monkeypatch):
    held_files(monkeypatch, failures=1000)
    monkeypatch.setattr(process, "REMOVE_SECONDS", 0.0)
    (tmp_path / "job").mkdir()
    with pytest.warns(UserWarning, match="cannot remove the job directory"):
        process.remove_directory(tmp_path / "job")
    assert (tmp_path / "job").is_dir()


def test_removal_of_a_missing_directory(tmp_path):
    process.remove_directory(tmp_path / "gone")


def test_error_of_the_job_is_not_hidden_by_the_cleanup(monkeypatch):
    held_files(monkeypatch, failures=1000)
    monkeypatch.setattr(process, "REMOVE_SECONDS", 0.0)
    with (
        pytest.warns(UserWarning, match="cannot remove"),
        pytest.raises(RuntimeError, match="timeout"),
        process.job_directory(None, "x", prefix="pyvtst-test-") as path,
    ):
        raise RuntimeError("timeout")
    monkeypatch.undo()
    shutil.rmtree(path)


def test_kept_job_directories_are_numbered(tmp_path):
    (tmp_path / "0007-old").mkdir()
    with process.job_directory(tmp_path, "a", prefix="p-") as first:
        pass
    with process.job_directory(tmp_path, "b", prefix="p-") as second:
        pass
    assert (first.name, second.name) == ("0008-a", "0009-b")
    assert os.listdir(tmp_path)


class _StandInProcess:
    """Records how it was stopped."""

    pid = -1

    def __init__(self) -> None:
        self.killed = False

    def kill(self) -> None:
        self.killed = True


def test_windows_stops_the_process_tree(monkeypatch):
    # Windows has no process groups, so taskkill stops the process tree.
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("SYSTEMROOT", r"C:\Windows")
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda args, **kwargs: calls.append(args))
    proc = _StandInProcess()
    process._kill(proc)  # type: ignore[arg-type]
    taskkill = str(Path(r"C:\Windows") / "System32" / "taskkill.exe")
    assert calls == [[taskkill, "/F", "/T", "/PID", "-1"]]
    assert proc.killed
