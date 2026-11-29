"""Run the push student on held-out episodes."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parent.parent
OUTPUT = REPOSITORY / "artifacts" / "student" / "push_evaluation.jsonl"

EPISODES = [
    ("h0", 0.015, 0.065, "light"),
    ("h1", -0.015, 0.045, "heavy"),
    ("h2", 0.025, 0.075, "light"),
]

def _read_json(path: Path) -> dict[str, object] | None:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("")
    for name, block_y, target_y, mass in EPISODES:
        episode = REPOSITORY / "artifacts" / "student" / "push_evaluate" / name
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
                str(REPOSITORY / "examples" / "push_student_program.py"),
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
        if record is None:
            print(f"{name}: missing record", flush=True)
            continue
        row = {
            "name": name,
            "block_y": block_y,
            "target_y": target_y,
            "hidden_mass": mass,
            "success": record.get("success"),
            "target_distance_m": record.get("target_distance_m"),
            "final_block_m": record.get("final_block_m"),
        }
        with OUTPUT.open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(
            f"{name}: block_y={block_y} target_y={target_y} "
            f"mass={mass} success={row['success']} "
            f"distance={row['target_distance_m']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
