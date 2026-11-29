from __future__ import annotations

import json
from pathlib import Path

from autoresearch_bots.framework.search import search
from autoresearch_bots.framework.task import Episode, Task


def _fake_run(program: Path, episode: Episode, directory: Path, timeout: float) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "program.log").write_text("fake log")
    record = {"success": True, "target_distance_m": 0.01}
    (directory / "episode.json").write_text(json.dumps(record))
    return record


def test_search_runs_task_episodes_and_saves_best(tmp_path: Path) -> None:
    task = Task(
        name="fake",
        kind="push",
        description="fake",
        system_prompt="system",
        minimal_prompt=None,
        episodes=(Episode("e0", {}), Episode("e1", {})),
        run_episode=_fake_run,
        distance=lambda record: float(record["target_distance_m"]),
    )
    result = search(
        task,
        attempts=1,
        propose=lambda messages: "```python\nprint('hi')\n```",
        run_directory=tmp_path,
        verbose=False,
        retries=0,
    )
    assert result.best_attempt == 0
    assert result.best_program == "print('hi')"
    assert result.best_result["success_count"] == 2
    assert (tmp_path / "attempt-00" / "program.py").is_file()
    assert (tmp_path / "attempt-00" / "episode-01" / "episode.json").is_file()
