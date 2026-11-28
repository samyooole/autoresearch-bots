"""Run the trained student on held-out episodes."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parent.parent
OUTPUT = REPOSITORY / "artifacts" / "student" / "evaluation.jsonl"

EPISODES = [
    ("h0", -0.52, 2.1),
    ("h1", 0.52, 2.3),
    ("h2", -0.57, 2.7),
    ("h3", 0.57, 2.5),
]


def _read(path: Path) -> dict[str, object] | None:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("")
    rows = []
    for name, angle, delay in EPISODES:
        episode = REPOSITORY / "artifacts" / "student" / "evaluate" / name
        episode.mkdir(parents=True, exist_ok=True)
        environment = os.environ.copy()
        environment.update(
            {
                "RELEASE_ANGLE": str(angle),
                "RELEASE_DELAY": str(delay),
                "DURATION_SECONDS": "12",
            }
        )
        subprocess.run(
            [
                str(REPOSITORY / "scripts" / "run_program.sh"),
                "--program",
                str(REPOSITORY / "examples" / "student_program.py"),
                "--episode-directory",
                str(episode),
            ],
            cwd=REPOSITORY,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        record = _read(episode / "episode.json")
        if record is None:
            print(f"{name}: missing record", flush=True)
            continue
        row = {
            "name": name,
            "angle": angle,
            "delay": delay,
            "success": record.get("success"),
            "contact": record.get("min_contact_distance_m"),
            "ball_in_window": record.get("ball_in_window"),
        }
        rows.append(row)
        with OUTPUT.open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(
            f"{name}: angle={angle} delay={delay} success={row['success']} "
            f"contact={row['contact']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
