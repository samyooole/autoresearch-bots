"""One feature vector from the camera estimate, the arm state and the task."""

from __future__ import annotations

from typing import Any

FEATURE_NAMES = (
    "ball_x",
    "ball_y",
    "ball_z",
    "velocity_x",
    "velocity_y",
    "velocity_z",
    "tool_x",
    "tool_y",
    "tool_z",
    "joint_1",
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5",
    "pivot_x",
    "pivot_y",
    "pivot_z",
    "ball_rel_x",
    "ball_rel_y",
    "ball_rel_z",
    "side",
    "rod_length",
    "release_delay",
    "time_s",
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
    tool = state.get("tool") or {}
    ball = _vector(estimate.get("position"), 3)
    pivot = _vector(task.get("pendulum_pivot_m"), 3)
    relative = [ball[index] - pivot[index] for index in range(3)]
    side = 1.0 if relative[1] > 0.0 else -1.0
    return [
        *ball,
        *_vector(estimate.get("velocity"), 3),
        *_vector(tool.get("position"), 3),
        *_vector(state.get("joints"), 5),
        *pivot,
        *relative,
        side,
        float(task.get("pendulum_length_m") or 0.2),
        float(task.get("release_delay_s") or 0.0),
        float(task.get("time_s") or 0.0),
    ]
