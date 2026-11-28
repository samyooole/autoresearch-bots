"""Features for the push policy."""

from __future__ import annotations

from typing import Any

FEATURE_NAMES = (
    "block_x",
    "block_y",
    "block_z",
    "target_x",
    "target_y",
    "target_z",
    "tool_x",
    "tool_y",
    "tool_z",
    "error_x",
    "error_y",
)


def _vector(value: Any, length: int) -> list[float]:
    if not isinstance(value, list):
        return [0.0] * length
    values = [float(item) for item in value]
    return values[:length] + [0.0] * max(0, length - len(values))


def push_features(scene: dict[str, Any]) -> list[float]:
    block = _vector(scene.get("block_position_m"), 3)
    target = _vector(scene.get("target_m"), 3)
    tool = _vector(scene.get("tool_position_m"), 3)
    return [
        *block,
        *target,
        *tool,
        block[0] - target[0],
        block[1] - target[1],
    ]
