"""Python scripts that run as programs on all platforms."""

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
