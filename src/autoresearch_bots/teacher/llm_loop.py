"""Ask DeepSeek to write a teacher program, run it, and keep the best result."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from openai import OpenAI

from ..config import (
    REPOSITORY_ROOT,
    deepseek_api_key,
    deepseek_base_url,
    deepseek_model_id,
    load_environment,
)
from .prompt import PUSH_SYSTEM_PROMPT, SYSTEM_PROMPT, user_prompt


def _extract_program(text: str) -> str:
    match = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    return (match.group(1) if match else text).strip()


def _read_record(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _program_log(attempt_directory: Path) -> str:
    for name in ("program.log", "run.log"):
        path = attempt_directory / name
        if path.is_file():
            return path.read_text()[-4000:]
    return ""


def _score(item: dict[str, Any]) -> tuple[int, float]:
    result = item["result"]
    success = 1 if result.get("success") else 0
    distance = result.get("target_distance_m")
    if distance is not None:
        return (success, -float(distance))
    contact = result.get("min_contact_distance_m")
    return (
        success,
        -(abs(contact) if contact is not None else 1e9),
    )


def _run_program(
    attempt_directory: Path,
    timeout_s: float,
    *,
    task: str,
    release_angle: float | None,
    release_delay: float | None,
) -> dict[str, Any]:
    program = attempt_directory / "program.py"
    if task == "push":
        command = [
            str(REPOSITORY_ROOT / "scripts" / "run_push_program.sh"),
            "--program",
            str(program),
            "--episode-directory",
            str(attempt_directory),
        ]
        environment = os.environ.copy()
        environment.update({"DURATION_SECONDS": "12"})
    else:
        command = [
            str(REPOSITORY_ROOT / "scripts" / "run_program.sh"),
            "--program",
            str(program),
            "--episode-directory",
            str(attempt_directory),
        ]
        environment = os.environ.copy()
        environment.update(
            {
                "LAUNCH": "pendulum",
                "DURATION_SECONDS": "12",
                "RELEASE_DELAY": f"{release_delay}",
                "RELEASE_ANGLE": f"{release_angle}",
            }
        )
    try:
        completed = subprocess.run(
            command,
            cwd=REPOSITORY_ROOT,
            env=environment,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        (attempt_directory / "run.log").write_text(
            completed.stdout + "\n" + completed.stderr
        )
    except subprocess.TimeoutExpired as error:
        (attempt_directory / "run.log").write_text(
            (error.stdout or "") + "\n" + (error.stderr or "")
        )
    record = _read_record(attempt_directory / "episode.json")
    return record or {
        "success": False,
        "min_contact_distance_m": None,
        "target_distance_m": None,
        "reason": "no episode record",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("pendulum", "push"), default="pendulum")
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--model", default=None)
    parser.add_argument("--run-timeout", type=float, default=120.0)
    parser.add_argument("--release-angle", type=float, default=None)
    parser.add_argument("--release-delay", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--run-directory", type=Path, default=None)
    arguments = parser.parse_args()

    load_environment()
    model = arguments.model or deepseek_model_id()
    client = OpenAI(api_key=deepseek_api_key(), base_url=deepseek_base_url())
    system_prompt = SYSTEM_PROMPT if arguments.task == "pendulum" else PUSH_SYSTEM_PROMPT

    run_id = time.strftime("%Y%m%d-%H%M%S")
    root = (
        arguments.run_directory
        if arguments.run_directory is not None
        else REPOSITORY_ROOT / "artifacts" / "llm-teacher" / run_id
    )
    root.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    rng = random.Random(arguments.seed)

    print(f"model: {model}")
    print(f"task: {arguments.task}")
    print(f"artifacts: {root}")

    for attempt in range(arguments.attempts):
        if arguments.task == "pendulum":
            release_angle = (
                arguments.release_angle
                if arguments.release_angle is not None
                else rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 0.6)
            )
            release_delay = (
                arguments.release_delay
                if arguments.release_delay is not None
                else rng.uniform(1.8, 3.0)
            )
        else:
            release_angle = None
            release_delay = None
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt(attempt, history, arguments.task)},
        ]
        text = ""
        program = ""
        for retry in range(arguments.retries + 1):
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.2,
                max_tokens=arguments.max_tokens,
                reasoning_effort="low",
            )
            text = response.choices[0].message.content or ""
            program = _extract_program(text)
            finish = response.choices[0].finish_reason
            if program:
                break
            print(
                f"attempt {attempt}: empty response (finish={finish}), "
                f"retry {retry + 1} of {arguments.retries}",
                flush=True,
            )

        attempt_directory = root / f"attempt-{attempt:02d}"
        attempt_directory.mkdir(parents=True, exist_ok=True)
        (attempt_directory / "model.txt").write_text(text)
        (attempt_directory / "program.py").write_text(program + "\n")

        if arguments.task == "pendulum":
            print(
                f"attempt {attempt}: angle={release_angle:0.3f} "
                f"delay={release_delay:0.3f} running {attempt_directory.name}"
            )
        else:
            print(f"attempt {attempt}: task=push running {attempt_directory.name}")
        result = _run_program(
            attempt_directory,
            arguments.run_timeout,
            task=arguments.task,
            release_angle=release_angle,
            release_delay=release_delay,
        )
        history.append(
            {
                "attempt": attempt,
                "program": program,
                "result": result,
                "release_angle": release_angle,
                "release_delay": release_delay,
                "program_log": _program_log(attempt_directory),
            }
        )
        if arguments.task == "push":
            print(
                f"attempt {attempt}: success={result.get('success')} "
                f"target_distance={result.get('target_distance_m')}",
                flush=True,
            )
        else:
            print(
                f"attempt {attempt}: success={result.get('success')} "
                f"contact={result.get('min_contact_distance_m')} "
                f"ball_in_window={result.get('ball_in_window')}",
                flush=True,
            )
        if best is None or _score(history[-1]) > _score(best):
            best = history[-1]

    (root / "history.json").write_text(json.dumps(history, indent=2))
    print("summary:")
    for item in history:
        result = item["result"]
        print(
            f"  attempt {item['attempt']}: success={result.get('success')} "
            f"distance={result.get('target_distance_m', result.get('min_contact_distance_m'))}"
        )
    if best is not None:
        (root / "best_program.py").write_text(best["program"] + "\n")
        (root / "best_result.json").write_text(json.dumps(best["result"], indent=2))
        print(f"best attempt: {best['attempt']}")


if __name__ == "__main__":
    main()
