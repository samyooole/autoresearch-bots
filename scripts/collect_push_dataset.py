"""Collect push teacher decisions for the closed-loop student."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parent.parent
OUTPUT = REPOSITORY / "artifacts" / "student" / "push_dataset.jsonl"
COLLECT = REPOSITORY / "artifacts" / "student" / "push_collect"

EPISODES = [
    ("d0", 0.0, 0.06, "light"),
    ("d1", 0.0, 0.06, "heavy"),
    ("d2", 0.02, 0.07, "light"),
    ("d3", 0.02, 0.07, "heavy"),
]

def _read_json(path: Path) -> dict[str, object] | None:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    COLLECT.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("")
    rows = 0
    for name, block_y, target_y, mass in EPISODES:
        episode = COLLECT / name
        episode.mkdir(parents=True, exist_ok=True)
        environment = os.environ.copy()
        environment.update(
            {
                "BLOCK_START": f"0.2,{block_y},0.02",
                "TARGET": f"0.2,{target_y},0.02",
                "DURATION_SECONDS": "40",
                "HIDDEN_MASS": mass,
            }
        )
        subprocess.run(
            [
                str(REPOSITORY / "scripts" / "run_push_program.sh"),
                "--program",
                str(REPOSITORY / "examples" / "llm_feedback_mass_teacher.py"),
                "--episode-directory",
                str(episode),
            ],
            cwd=REPOSITORY,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        record = _read_json(episode / "episode.json")
        if record is None or not record.get("success"):
            print(f"{name}: failed or missing", flush=True)
            continue
        decisions_path = episode / "decisions.jsonl"
        if not decisions_path.is_file():
            print(f"{name}: no decisions", flush=True)
            continue
        episode_rows = 0
        with decisions_path.open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                row["episode"] = name
                with OUTPUT.open("a") as output:
                    output.write(json.dumps(row) + "\n")
                rows += 1
                episode_rows += 1
        print(
            f"{name}: success distance={record.get('target_distance_m')} "
            f"decisions={episode_rows}",
            flush=True,
        )
    print(f"dataset rows: {rows} at {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
