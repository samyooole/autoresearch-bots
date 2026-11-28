"""Frozen episode metrics for the rolling-ball interception task.

The scorer is deliberately small and independent of the teacher. It records one
number per episode and the context needed to read that number. Do not import the
teacher package from here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict


class EpisodeSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    seed: int
    duration_s: float
    ball_start_m: tuple[float, float, float]
    ball_velocity_m_s: tuple[float, float, float]
    success_distance_m: float


class EpisodeRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    spec: EpisodeSpec
    steps: int
    min_tool_ball_distance_m: float | None
    time_of_min_distance_s: float | None
    tool_position_at_min_m: tuple[float, float, float] | None
    ball_position_at_min_m: tuple[float, float, float] | None
    success: bool
    completed: bool
    reason: str


@dataclass
class InterceptionScorer:
    """Track the closest approach between the tool frame and the ball centre."""

    spec: EpisodeSpec
    steps: int = 0
    _best_distance: float | None = None
    _best_time: float | None = None
    _best_tool: tuple[float, float, float] | None = None
    _best_ball: tuple[float, float, float] | None = None

    def update(
        self,
        time_s: float,
        tool_position_m: tuple[float, float, float],
        ball_position_m: tuple[float, float, float],
    ) -> None:
        self.steps += 1
        distance = _distance(tool_position_m, ball_position_m)
        if self._best_distance is None or distance < self._best_distance:
            self._best_distance = distance
            self._best_time = time_s
            self._best_tool = tool_position_m
            self._best_ball = ball_position_m

    def finish(self, *, reason: str, completed: bool) -> EpisodeRecord:
        success = (
            self._best_distance is not None
            and self._best_distance <= self.spec.success_distance_m
        )
        return EpisodeRecord(
            spec=self.spec,
            steps=self.steps,
            min_tool_ball_distance_m=self._best_distance,
            time_of_min_distance_s=self._best_time,
            tool_position_at_min_m=self._best_tool,
            ball_position_at_min_m=self._best_ball,
            success=success,
            completed=completed,
            reason=reason,
        )


def _distance(
    left: tuple[float, float, float], right: tuple[float, float, float]
) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right, strict=True)))
