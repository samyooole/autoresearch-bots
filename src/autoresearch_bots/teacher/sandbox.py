"""Run a model-written teacher program in a subprocess.

The sandbox is a timeout and a fixed API, not a security boundary. The station
still owns motion and safety. The program gets the standard library, NumPy and
``rua_teacher``.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from ..config import REPOSITORY_ROOT


def run_program(
    program: Path,
    episode_directory: Path,
    *,
    timeout_s: float = 60.0,
    station_url: str = "http://127.0.0.1:8792",
) -> dict[str, object]:
    environment = os.environ.copy()
    environment["AUTORESEARCH_EPISODE_DIR"] = str(episode_directory)
    environment["HEBBIAN_STATION_URL"] = station_url
    existing = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(REPOSITORY_ROOT / "src"), existing] if existing else [str(REPOSITORY_ROOT / "src")]
    )
    try:
        completed = subprocess.run(
            [sys.executable, str(program)],
            cwd=episode_directory,
            env=environment,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        returncode = completed.returncode
        stdout = completed.stdout
        stderr = completed.stderr
        timed_out = False
    except subprocess.TimeoutExpired as error:
        returncode = -1
        stdout = error.stdout or ""
        stderr = error.stderr or ""
        timed_out = True
    (episode_directory / "program.stdout").write_text(stdout)
    (episode_directory / "program.stderr").write_text(stderr)
    return {
        "returncode": returncode,
        "stdout": stdout,
        "stderr": stderr,
        "timed_out": timed_out,
    }
