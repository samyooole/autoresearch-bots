"""The task contract shared by the teacher search and the CLI."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import REPOSITORY_ROOT
from ..teacher.prompt import (
    PUSH_MINIMAL_PROMPT,
    PUSH_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
)


@dataclass(frozen=True)
class Episode:
    name: str
    environment: Mapping[str, str]


RunEpisode = Callable[[Path, Episode, Path, float], dict[str, Any]]
Distance = Callable[[dict[str, Any]], float]


@dataclass(frozen=True)
class Task:
    name: str
    kind: str
    description: str
    system_prompt: str
    minimal_prompt: str | None
    episodes: tuple[Episode, ...]
    run_episode: RunEpisode
    distance: Distance


def _script_runner(script: str, duration_seconds: float) -> RunEpisode:
    def run(
        program: Path, episode: Episode, directory: Path, timeout_s: float
    ) -> dict[str, Any]:
        directory.mkdir(parents=True, exist_ok=True)
        command = [
            str(REPOSITORY_ROOT / "scripts" / script),
            "--program",
            str(program),
            "--episode-directory",
            str(directory),
        ]
        environment = os.environ.copy()
        environment.update(episode.environment)
        environment["DURATION_SECONDS"] = str(duration_seconds)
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
            (directory / "run.log").write_text(
                completed.stdout + "\n" + completed.stderr
            )
        except subprocess.TimeoutExpired as error:
            (directory / "run.log").write_text(
                (error.stdout or "") + "\n" + (error.stderr or "")
            )
        try:
            return json.loads((directory / "episode.json").read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    return run


PENDULUM = Task(
    name="pendulum",
    kind="pendulum",
    description="Meet a ball on a pendulum swing.",
    system_prompt=SYSTEM_PROMPT,
    minimal_prompt=None,
    episodes=(
        Episode(
            "t0",
            {
                "LAUNCH": "pendulum",
                "RELEASE_ANGLE": "-0.5",
                "RELEASE_DELAY": "2.0",
            },
        ),
        Episode(
            "t1",
            {
                "LAUNCH": "pendulum",
                "RELEASE_ANGLE": "0.5",
                "RELEASE_DELAY": "2.4",
            },
        ),
        Episode(
            "t2",
            {
                "LAUNCH": "pendulum",
                "RELEASE_ANGLE": "-0.6",
                "RELEASE_DELAY": "2.8",
            },
        ),
    ),
    run_episode=_script_runner("run_program.sh", 12.0),
    distance=lambda record: (
        abs(float(record["min_contact_distance_m"]))
        if record.get("min_contact_distance_m") is not None
        else 1e9
    ),
)

PUSH = Task(
    name="push",
    kind="push",
    description="Push a block to a target while its mass is hidden.",
    system_prompt=PUSH_SYSTEM_PROMPT,
    minimal_prompt=PUSH_MINIMAL_PROMPT,
    episodes=(
        Episode(
            "t0",
            {
                "BLOCK_START": "0.2,0.0,0.02",
                "TARGET": "0.2,0.06,0.02",
                "HIDDEN_MASS": "light",
            },
        ),
        Episode(
            "t1",
            {
                "BLOCK_START": "0.2,0.03,0.02",
                "TARGET": "0.2,0.09,0.02",
                "HIDDEN_MASS": "heavy",
            },
        ),
        Episode(
            "t2",
            {
                "BLOCK_START": "0.2,0.02,0.02",
                "TARGET": "0.2,0.07,0.02",
                "HIDDEN_MASS": "light",
            },
        ),
    ),
    run_episode=_script_runner("run_push_program.sh", 40.0),
    distance=lambda record: (
        float(record["target_distance_m"])
        if record.get("target_distance_m") is not None
        else 1e9
    ),
)

TASKS: dict[str, Task] = {task.name: task for task in (PENDULUM, PUSH)}
