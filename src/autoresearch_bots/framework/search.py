"""The multi-episode teacher search."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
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
from ..teacher.prompt import user_prompt
from .task import Task

Propose = Callable[[list[dict[str, str]]], str]


@dataclass
class SearchResult:
    task: str
    root: Path
    best_attempt: int | None
    best_program: str
    best_result: dict[str, Any]
    history: list[dict[str, Any]]


def _extract_program(text: str) -> str:
    match = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    return (match.group(1) if match else text).strip()


def _score(item: dict[str, Any]) -> tuple[int, float]:
    result = item["result"]
    distance = result.get("mean_distance_m")
    return (
        int(result.get("success_count") or 0),
        -(float(distance) if distance is not None else 1e9),
    )


def _default_propose(model: str, max_tokens: int) -> Propose:
    load_environment()
    client = OpenAI(api_key=deepseek_api_key(), base_url=deepseek_base_url())

    def propose(messages: list[dict[str, str]]) -> str:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.2,
            max_tokens=max_tokens,
            reasoning_effort="low",
        )
        return response.choices[0].message.content or ""

    return propose


def search(
    task: Task,
    *,
    prompt: str = "guided",
    attempts: int = 2,
    model: str | None = None,
    max_tokens: int = 32768,
    retries: int = 2,
    timeout_s: float = 180.0,
    run_directory: Path | None = None,
    propose: Propose | None = None,
    verbose: bool = True,
) -> SearchResult:
    model = model or deepseek_model_id()
    system_prompt = (
        task.minimal_prompt
        if prompt == "minimal" and task.minimal_prompt is not None
        else task.system_prompt
    )
    propose = propose or _default_propose(model, max_tokens)
    root = (
        run_directory
        if run_directory is not None
        else REPOSITORY_ROOT
        / "artifacts"
        / "search"
        / task.name
        / time.strftime("%Y%m%d-%H%M%S")
    )
    root.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None

    if verbose:
        print(f"task: {task.name}", flush=True)
        print(f"prompt: {prompt}", flush=True)
        print(f"episodes: {[episode.name for episode in task.episodes]}", flush=True)
        print(f"artifacts: {root}", flush=True)

    for attempt in range(attempts):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt(attempt, history, task.kind)},
        ]
        text = ""
        program = ""
        for retry in range(retries + 1):
            text = propose(messages)
            program = _extract_program(text)
            if program:
                break
            if verbose:
                print(f"attempt {attempt}: empty response, retry {retry + 1}", flush=True)
        print(f"attempt {attempt}: program ready", flush=True)
        attempt_directory = root / f"attempt-{attempt:02d}"
        attempt_directory.mkdir(parents=True, exist_ok=True)
        program_path = attempt_directory / "program.py"
        program_path.write_text(program + "\n")
        (attempt_directory / "model.txt").write_text(text)

        episode_results: list[dict[str, Any]] = []
        distances: list[float] = []
        logs: list[str] = []
        for index, episode in enumerate(task.episodes):
            episode_directory = attempt_directory / f"episode-{index:02d}"
            record = task.run_episode(
                program_path, episode, episode_directory, timeout_s
            )
            episode_results.append(
                {
                    "name": episode.name,
                    "success": bool(record.get("success")),
                    "target_distance_m": record.get("target_distance_m"),
                    "min_contact_distance_m": record.get("min_contact_distance_m"),
                }
            )
            distances.append(task.distance(record))
            log_path = episode_directory / "program.log"
            if log_path.is_file():
                logs.append(f"=== {episode.name}\n{log_path.read_text()[-2000:]}")
        success_count = sum(1 for result in episode_results if result["success"])
        mean_distance = sum(distances) / len(distances) if distances else None
        result = {
            "success": success_count == len(task.episodes),
            "success_count": success_count,
            "episodes": len(task.episodes),
            "mean_distance_m": mean_distance,
            "results": episode_results,
            "program_log": "\n".join(logs)[-6000:],
        }
        history.append({"attempt": attempt, "program": program, "result": result})
        if verbose:
            print(
                f"attempt {attempt}: success={success_count}/{len(task.episodes)} "
                f"mean_distance={mean_distance}",
                flush=True,
            )
        if best is None or _score(history[-1]) > _score(best):
            best = history[-1]

    (root / "history.json").write_text(json.dumps(history, indent=2))
    if best is not None:
        (root / "best_program.py").write_text(best["program"] + "\n")
        (root / "best_result.json").write_text(json.dumps(best["result"], indent=2))
    return SearchResult(
        task=task.name,
        root=root,
        best_attempt=best["attempt"] if best is not None else None,
        best_program=best["program"] if best is not None else "",
        best_result=best["result"] if best is not None else {},
        history=history,
    )
