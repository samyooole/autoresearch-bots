"""Collect teacher rollouts for the student dataset."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parent.parent
OUTPUT = REPOSITORY / "artifacts" / "student" / "dataset.jsonl"
COLLECT = REPOSITORY / "artifacts" / "student" / "collect"

EPISODES = [
    ("n0", -0.45, 1.8, "negative"),
    ("n1", -0.50, 2.2, "negative"),
    ("n2", -0.55, 2.6, "negative"),
    ("n3", -0.60, 3.0, "negative"),
    ("n4", -0.48, 2.4, "negative"),
    ("n5", -0.58, 2.0, "negative"),
    ("p0", 0.45, 1.8, "positive"),
    ("p1", 0.50, 2.2, "positive"),
    ("p2", 0.55, 2.6, "positive"),
    ("p3", 0.60, 3.0, "positive"),
    ("p4", 0.48, 2.4, "positive"),
    ("p5", 0.58, 2.0, "positive"),
]


def _run(command: list[str], environment: dict[str, str]) -> None:
    completed = subprocess.run(
        command,
        cwd=REPOSITORY,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    return


def _read(path: Path) -> dict[str, object] | None:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    COLLECT.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("")
    for name, angle, delay, side in EPISODES:
        episode = COLLECT / name
        episode.mkdir(parents=True, exist_ok=True)
        environment = os.environ.copy()
        environment.update(
            {
                "RELEASE_ANGLE": str(angle),
                "RELEASE_DELAY": str(delay),
                "DURATION_SECONDS": "12",
            }
        )
        if side == "negative":
            environment.update(
                {
                    "LAUNCH": "pendulum",
                    "TEACHER": "pendulum",
                    "TEACHER_SPEED": "1.0",
                    "EPISODE_DIRECTORY": str(episode),
                }
            )
            _run([str(REPOSITORY / "scripts" / "run_episode.sh")], environment)
        else:
            _run(
                [
                    str(REPOSITORY / "scripts" / "run_program.sh"),
                    "--program",
                    str(REPOSITORY / "examples" / "llm_positive_baseline.py"),
                    "--episode-directory",
                    str(episode),
                ],
                environment,
            )
        observation = _read(episode / "observation.json")
        record = _read(episode / "episode.json")
        target = _read(episode / "target.json")
        if observation is None or record is None:
            print(f"{name}: missing observation or record", flush=True)
            continue
        row = {
            "name": name,
            "side": side,
            "angle": angle,
            "delay": delay,
            "observation": observation,
            "label": (
                target.get("target")
                if target is not None
                else record.get("tool_position_at_min_m")
            ),
            "success": record.get("success"),
            "contact": record.get("min_contact_distance_m"),
            "ball_in_window": record.get("ball_in_window"),
        }
        with OUTPUT.open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(
            f"{name}: success={row['success']} contact={row['contact']}",
            flush=True,
        )
    print(f"dataset: {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
