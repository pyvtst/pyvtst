"""Python scripts that run as programs on all platforms, and the record of
their calls."""

import json
import os
import shutil
import sys
from pathlib import Path


def python_program(path: Path, source: str) -> Path:
    """Write ``source`` as a program at ``path`` and return the path to run.

    On POSIX the program is ``path``, with a shebang line for the current
    interpreter. Windows ignores shebang lines, so there ``source`` goes to
    ``<path>.py`` and the returned ``<path>.cmd`` runs it with the current
    interpreter and the given arguments.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        script = path.with_name(path.name + ".py")
        script.write_text(f"{source}\n", encoding="utf-8")
        wrapper = path.with_name(path.name + ".cmd")
        wrapper.write_text(f'@"{sys.executable}" "{script}" %*\n', encoding="utf-8")
        return wrapper
    path.write_text(f"#!{sys.executable}\n{source}\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def record_call(calls: str | os.PathLike[str], value: object) -> None:
    """Add ``value`` as the next call in the directory ``calls``.

    Each call gets its own numbered file, made with an exclusive create, so
    programs that run at the same time lose no call. Appends to one file from
    several processes are not safe on Windows.
    """
    folder = Path(calls)
    folder.mkdir(parents=True, exist_ok=True)
    number = len(list(folder.glob("*.json")))
    while True:
        number += 1
        path = folder / f"{number:06d}.json"
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(value))
        return


def recorded_calls(calls: str | os.PathLike[str]) -> list[object]:
    """Every call in the directory ``calls``, in order."""
    folder = Path(calls)
    if not folder.is_dir():
        return []
    paths = sorted(folder.glob("*.json"))
    return [json.loads(p.read_text(encoding="utf-8")) for p in paths]


def clear_calls(calls: str | os.PathLike[str]) -> None:
    """Forget every recorded call."""
    shutil.rmtree(calls, ignore_errors=True)
