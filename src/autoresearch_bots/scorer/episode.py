"""Frozen episode metrics for the rolling-ball interception task.

The scorer is deliberately small and independent of the teacher. It records one
number per episode and the context needed to read that number. Do not import the
teacher package from here.

Success uses the distance between the ball and the gripper fingers, not the tool
frame. The tool frame is the midpoint between the fingers, so a tool-frame
distance understates a real touch. If a caller has no finger distance, the
scorer falls back to the tool-frame distance minus the ball radius.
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
    ball_radius_m: float
    contact_tolerance_m: float
    launch: str = "static"
    release_delay_s: float = 0.0
    intercept_m: tuple[float, float, float] | None = None
    intercept_tolerance_m: float = 0.03
    window_y_m: tuple[float, float] | None = None


class EpisodeRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    spec: EpisodeSpec
    steps: int
    min_center_distance_m: float | None
    min_contact_distance_m: float | None
    time_of_min_contact_s: float | None
    tool_position_at_min_m: tuple[float, float, float] | None
    ball_position_at_min_m: tuple[float, float, float] | None
    tool_at_intercept: bool | None
    ball_in_window: bool | None
    success: bool
    completed: bool
    reason: str


@dataclass
class InterceptionScorer:
    """Track the closest approach between the ball and the gripper."""

    spec: EpisodeSpec
    steps: int = 0
    _best_center: float | None = None
    _best_contact: float | None = None
    _best_time: float | None = None
    _best_tool: tuple[float, float, float] | None = None
    _best_ball: tuple[float, float, float] | None = None

    def update(
        self,
        time_s: float,
        tool_position_m: tuple[float, float, float],
        ball_position_m: tuple[float, float, float],
        contact_distance_m: float | None = None,
    ) -> None:
        self.steps += 1
        if self.spec.window_y_m is not None:
            y = ball_position_m[1]
            if not (self.spec.window_y_m[0] <= y <= self.spec.window_y_m[1]):
                return
        center = _distance(tool_position_m, ball_position_m)
        if self._best_center is None or center < self._best_center:
            self._best_center = center
        contact = (
            contact_distance_m
            if contact_distance_m is not None
            else max(0.0, center - self.spec.ball_radius_m)
        )
        if self._best_contact is None or contact < self._best_contact:
            self._best_contact = contact
            self._best_time = time_s
            self._best_tool = tool_position_m
            self._best_ball = ball_position_m

    def finish(self, *, reason: str, completed: bool) -> EpisodeRecord:
        tool_at_intercept: bool | None = None
        if self.spec.intercept_m is not None and self._best_tool is not None:
            tool_at_intercept = (
                _distance(self._best_tool, self.spec.intercept_m)
                <= self.spec.intercept_tolerance_m
            )
        ball_in_window: bool | None = None
        if self.spec.window_y_m is not None and self._best_ball is not None:
            y = self._best_ball[1]
            ball_in_window = self.spec.window_y_m[0] <= y <= self.spec.window_y_m[1]
        success = (
            self._best_contact is not None
            and self._best_contact <= self.spec.contact_tolerance_m
            and (tool_at_intercept is not False)
            and (ball_in_window is not False)
        )
        return EpisodeRecord(
            spec=self.spec,
            steps=self.steps,
            min_center_distance_m=self._best_center,
            min_contact_distance_m=self._best_contact,
            time_of_min_contact_s=self._best_time,
            tool_position_at_min_m=self._best_tool,
            ball_position_at_min_m=self._best_ball,
            tool_at_intercept=tool_at_intercept,
            ball_in_window=ball_in_window,
            success=success,
            completed=completed,
            reason=reason,
        )


def _distance(
    left: tuple[float, float, float], right: tuple[float, float, float]
) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right, strict=True)))
