"""One feature vector from the camera estimate, the arm state and the task."""

from __future__ import annotations

from typing import Any

FEATURE_NAMES = (
    "ball_rel_y",
    "ball_rel_z",
    "side",
    "pivot_y",
    "pivot_z",
    "rod_length",
)

def _vector(value: Any, length: int) -> list[float]:
    if not isinstance(value, list):
        return [0.0] * length
    values = [float(item) for item in value]
    return values[:length] + [0.0] * max(0, length - len(values))


def observation_features(
    estimate: dict[str, Any],
    state: dict[str, Any],
    task: dict[str, Any],
) -> list[float]:
    ball = _vector(estimate.get("position"), 3)
    pivot = _vector(task.get("pendulum_pivot_m"), 3)
    relative = [ball[index] - pivot[index] for index in range(3)]
    side = 1.0 if relative[1] > 0.0 else -1.0
    return [
        relative[1],
        relative[2],
        side,
        pivot[1],
        pivot[2],
        float(task.get("pendulum_length_m") or 0.2),
    ]
