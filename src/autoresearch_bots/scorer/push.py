"""Frozen episode metrics for the push task."""

from __future__ import annotations

import math
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict


class PushSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    seed: int
    duration_s: float
    start_block_m: tuple[float, float, float]
    target_m: tuple[float, float, float]
    tolerance_m: float
    hidden_mass_kg: float = 0.03


class PushRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    spec: PushSpec
    steps: int
    start_block_m: tuple[float, float, float]
    final_block_m: tuple[float, float, float]
    target_distance_m: float
    success: bool
    completed: bool
    reason: str


@dataclass
class PushScorer:
    spec: PushSpec
    steps: int = 0
    final_block_m: tuple[float, float, float] | None = None

    def update(
        self,
        time_s: float,
        block_position_m: tuple[float, float, float],
        tool_position_m: tuple[float, float, float],
    ) -> None:
        self.steps += 1
        self.final_block_m = block_position_m

    def finish(self, *, reason: str, completed: bool) -> PushRecord:
        final = self.final_block_m or self.spec.start_block_m
        distance = math.hypot(
            final[0] - self.spec.target_m[0], final[1] - self.spec.target_m[1]
        )
        return PushRecord(
            spec=self.spec,
            steps=self.steps,
            start_block_m=self.spec.start_block_m,
            final_block_m=final,
            target_distance_m=distance,
            success=distance <= self.spec.tolerance_m,
            completed=completed,
            reason=reason,
        )
