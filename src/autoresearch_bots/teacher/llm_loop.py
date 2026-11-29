"""Ask DeepSeek to write a teacher program, run it on a few episodes, and keep the best."""

from __future__ import annotations

import argparse
import json
import os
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
from .prompt import (
    PUSH_MINIMAL_PROMPT,
    PUSH_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    user_prompt,
)

PUSH_EPISODES = [
    ("t0", 0.0, 0.06),
    ("t1", 0.03, 0.09),
    ("t2", 0.02, 0.07),
]
PENDULUM_EPISODES = [
    ("t0", -0.5, 2.0),
    ("t1", 0.5, 2.4),
    ("t2", -0.6, 2.8),
]


def _extract_program(text: str) -> str:
    match = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    return (match.group(1) if match else text).strip()


def _read_record(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _score(item: dict[str, Any]) -> tuple[int, float]:
    result = item["result"]
    distance = result.get("mean_distance_m")
    return (
        int(result.get("success_count") or 0),
        -(float(distance) if distance is not None else 1e9),
    )


def _run_episodes(
    attempt_directory: Path,
    timeout_s: float,
    *,
    task: str,
    episodes: list[tuple[Any, ...]],
) -> dict[str, Any]:
    program = attempt_directory / "program.py"
    results: list[dict[str, Any]] = []
    logs: list[str] = []
    for index, episode in enumerate(episodes):
        name = str(episode[0])
        episode_directory = attempt_directory / f"episode-{index:02d}"
        episode_directory.mkdir(parents=True, exist_ok=True)
        environment = os.environ.copy()
        environment["DURATION_SECONDS"] = "40"
        if task == "push":
            command = [
                str(REPOSITORY_ROOT / "scripts" / "run_push_program.sh"),
                "--program",
                str(program),
                "--episode-directory",
                str(episode_directory),
            ]
            environment["BLOCK_START"] = f"0.2,{episode[1]},0.02"
            environment["TARGET"] = f"0.2,{episode[2]},0.02"
        else:
            command = [
                str(REPOSITORY_ROOT / "scripts" / "run_program.sh"),
                "--program",
                str(program),
                "--episode-directory",
                str(episode_directory),
            ]
            environment["LAUNCH"] = "pendulum"
            environment["RELEASE_ANGLE"] = str(episode[1])
            environment["RELEASE_DELAY"] = str(episode[2])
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
            (episode_directory / "run.log").write_text(
                completed.stdout + "\n" + completed.stderr
            )
        except subprocess.TimeoutExpired as error:
            (episode_directory / "run.log").write_text(
                (error.stdout or "") + "\n" + (error.stderr or "")
            )
        record = _read_record(episode_directory / "episode.json") or {}
        result = {
            "name": name,
            "success": bool(record.get("success")),
            "target_distance_m": record.get("target_distance_m"),
            "min_contact_distance_m": record.get("min_contact_distance_m"),
            "reason": record.get("reason"),
        }
        results.append(result)
        program_log = episode_directory / "program.log"
        if program_log.is_file():
            logs.append(f"=== {name}\n{program_log.read_text()[-2000:]}")
    success_count = sum(1 for result in results if result["success"])
    distances = [
        float(result["target_distance_m"])
        for result in results
        if result.get("target_distance_m") is not None
    ]
    mean_distance = sum(distances) / len(distances) if distances else None
    return {
        "success": success_count == len(episodes),
        "success_count": success_count,
        "episodes": len(episodes),
        "mean_distance_m": mean_distance,
        "results": results,
        "program_log": "\n".join(logs)[-6000:],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("pendulum", "push"), default="pendulum")
    parser.add_argument("--prompt", choices=("guided", "minimal"), default="guided")
    parser.add_argument("--attempts", type=int, default=2)
    parser.add_argument("--model", default=None)
    parser.add_argument("--run-timeout", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--run-directory", type=Path, default=None)
    arguments = parser.parse_args()

    load_environment()
    model = arguments.model or deepseek_model_id()
    client = OpenAI(api_key=deepseek_api_key(), base_url=deepseek_base_url())
    if arguments.task == "pendulum":
        system_prompt = SYSTEM_PROMPT
    elif arguments.prompt == "minimal":
        system_prompt = PUSH_MINIMAL_PROMPT
    else:
        system_prompt = PUSH_SYSTEM_PROMPT
    episodes = PENDULUM_EPISODES if arguments.task == "pendulum" else PUSH_EPISODES

    run_id = time.strftime("%Y%m%d-%H%M%S")
    root = (
        arguments.run_directory
        if arguments.run_directory is not None
        else REPOSITORY_ROOT / "artifacts" / "llm-teacher" / run_id
    )
    root.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None

    print(f"model: {model}")
    print(f"task: {arguments.task}")
    print(f"prompt: {arguments.prompt}")
    print(f"episodes: {[episode[0] for episode in episodes]}")
    print(f"artifacts: {root}")

    for attempt in range(arguments.attempts):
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
        print(f"attempt {attempt}: task={arguments.task} running {attempt_directory.name}")
        result = _run_episodes(
            attempt_directory,
            arguments.run_timeout,
            task=arguments.task,
            episodes=episodes,
        )
        history.append(
            {
                "attempt": attempt,
                "program": program,
                "result": result,
            }
        )
        print(
            f"attempt {attempt}: success={result['success_count']}/{result['episodes']} "
            f"mean_distance={result['mean_distance_m']}",
            flush=True,
        )
        if best is None or _score(history[-1]) > _score(best):
            best = history[-1]

    (root / "history.json").write_text(json.dumps(history, indent=2))
    if best is not None:
        (root / "best_program.py").write_text(best["program"] + "\n")
        (root / "best_result.json").write_text(json.dumps(best["result"], indent=2))
        print(
            f"best attempt: {best['attempt']} "
            f"({best['result']['success_count']}/{best['result']['episodes']})"
        )


if __name__ == "__main__":
    main()
