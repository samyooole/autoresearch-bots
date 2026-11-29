"""The `autoresearch` command."""

from __future__ import annotations

import time
from pathlib import Path

from cyclopts import App

from .search import search as run_search
from .task import TASKS

app = App(
    name="autoresearch",
    help="Task registry, teacher search and episode execution.",
)


def _task(name: str):
    task = TASKS.get(name)
    if task is None:
        raise SystemExit(f"unknown task {name!r}; choose from {sorted(TASKS)}")
    return task


@app.command
def tasks() -> None:
    """List the registered tasks and their episodes."""

    for task in TASKS.values():
        prompts = "guided, minimal" if task.minimal_prompt else "guided"
        episodes = ", ".join(episode.name for episode in task.episodes)
        print(f"{task.name}: {task.description}")
        print(f"  episodes: {episodes}")
        print(f"  prompts: {prompts}")


@app.command
def search(
    task: str,
    *,
    prompt: str = "guided",
    attempts: int = 2,
    max_tokens: int = 32768,
) -> None:
    """Search for a teacher program on the task's episode set."""

    task_object = _task(task)
    if prompt not in ("guided", "minimal"):
        raise SystemExit("prompt must be guided or minimal")
    result = run_search(
        task_object,
        prompt=prompt,
        attempts=attempts,
        max_tokens=max_tokens,
    )
    print(f"best attempt: {result.best_attempt}", flush=True)
    print(f"best success: {result.best_result.get('success_count')}"
          f"/{result.best_result.get('episodes')}", flush=True)
    print(f"best mean distance: {result.best_result.get('mean_distance_m')}",
          flush=True)
    print(f"artifacts: {result.root}", flush=True)


@app.command
def episode(
    task: str,
    *,
    program: Path,
    episode: str = "t0",
    timeout_seconds: float = 180.0,
) -> None:
    """Run one teacher program on one task episode."""

    task_object = _task(task)
    selected = next(
        (item for item in task_object.episodes if item.name == episode), None
    )
    if selected is None:
        raise SystemExit(
            f"unknown episode {episode!r}; choose from "
            f"{[item.name for item in task_object.episodes]}"
        )
    directory = (
        Path("artifacts")
        / "episodes"
        / task_object.name
        / episode
        / time.strftime("%Y%m%d-%H%M%S")
    )
    record = task_object.run_episode(
        program.resolve(), selected, directory.resolve(), timeout_seconds
    )
    print(f"episode: {directory}")
    print(f"success: {record.get('success')}")
    print(f"record: {record}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
