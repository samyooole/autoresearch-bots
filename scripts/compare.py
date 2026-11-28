"""Run three teachers on the same five pendulum episodes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parent.parent

EPISODES = [
    ("e0", -0.50, 2.0),
    ("e1", -0.55, 2.4),
    ("e2", -0.60, 2.8),
    ("e3", -0.45, 1.8),
    ("e4", -0.58, 3.0),
]


def _run(
    command: list[str], environment: dict[str, str], timeout_s: float = 240.0
) -> tuple[int, str, str]:
    try:
        completed = subprocess.run(
            command,
            cwd=REPOSITORY,
            env=environment,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return completed.returncode, completed.stdout, completed.stderr
    except subprocess.TimeoutExpired as error:
        return -1, error.stdout or "", error.stderr or ""


def _record(directory: Path) -> dict[str, object]:
    try:
        return json.loads((directory / "episode.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {
            "success": False,
            "min_contact_distance_m": None,
            "ball_in_window": None,
            "reason": "missing episode record",
        }


def _environment(extra: dict[str, str] | None = None) -> dict[str, str]:
    environment = os.environ.copy()
    if extra:
        environment.update(extra)
    return environment


def main() -> None:
    root = REPOSITORY / "artifacts" / "comparison" / time.strftime("%Y%m%d-%H%M%S")
    root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    for name, angle, delay in EPISODES:
        episode = root / name
        episode.mkdir(parents=True, exist_ok=True)
        results: dict[str, dict[str, object]] = {}

        constant_directory = episode / "constant"
        constant_directory.mkdir()
        code, out, err = _run(
            [
                str(REPOSITORY / "scripts" / "run_program.sh"),
                "--program",
                str(REPOSITORY / "examples" / "constant_program.py"),
                "--episode-directory",
                str(constant_directory),
            ],
            _environment(
                {
                    "RELEASE_ANGLE": str(angle),
                    "RELEASE_DELAY": str(delay),
                    "DURATION_SECONDS": "8",
                }
            ),
        )
        (constant_directory / "run.log").write_text(f"{out}\n{err}")
        results["constant"] = _record(constant_directory)
        print(
            f"{name} constant success={results['constant'].get('success')}",
            flush=True,
        )

        preposition_directory = episode / "preposition"
        preposition_directory.mkdir()
        code, out, err = _run(
            [str(REPOSITORY / "scripts" / "run_episode.sh")],
            _environment(
                {
                    "LAUNCH": "pendulum",
                    "TEACHER": "pendulum",
                    "RELEASE_ANGLE": str(angle),
                    "RELEASE_DELAY": str(delay),
                    "DURATION_SECONDS": "8",
                    "EPISODE_DIRECTORY": str(preposition_directory),
                }
            ),
        )
        (preposition_directory / "run.log").write_text(f"{out}\n{err}")
        results["preposition"] = _record(preposition_directory)
        print(
            f"{name} preposition success={results['preposition'].get('success')}",
            flush=True,
        )

        llm_directory = episode / "llm"
        llm_directory.mkdir()
        code, out, err = _run(
            [
                sys.executable,
                "-m",
                "autoresearch_bots.teacher.llm_loop",
                "--attempts",
                "1",
                "--release-angle",
                str(angle),
                "--release-delay",
                str(delay),
                "--run-directory",
                str(llm_directory),
                "--seed",
                "1",
            ],
            _environment(),
        )
        (llm_directory / "run.log").write_text(f"{out}\n{err}")
        results["llm"] = _record(llm_directory / "attempt-00")
        print(f"{name} llm success={results['llm'].get('success')}", flush=True)

        rows.append(
            {
                "episode": name,
                "release_angle": angle,
                "release_delay": delay,
                "results": results,
            }
        )

    (root / "comparison.json").write_text(json.dumps(rows, indent=2))
    print("summary", flush=True)
    for row in rows:
        results = row["results"]
        print(
            f"{row['episode']} angle={row['release_angle']} delay={row['release_delay']} "
            f"constant={results['constant'].get('success')} "
            f"preposition={results['preposition'].get('success')} "
            f"llm={results['llm'].get('success')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
