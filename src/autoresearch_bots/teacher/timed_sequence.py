"""Timed action-sequence teacher.

The teacher predicts when the ball reaches the intercept line, builds one action
sequence with a timed goal, and submits it. The station compiles the sequence
and executes it. This is open loop: the target is fixed at submission time.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import (
    ActionSequenceMove,
    ActionSequencePoseMovement,
    ArmMode,
    PreviewRefused,
    ProjectedPoseOutcome,
    QuaternionOrientation,
    UnavailableProjection,
)
from hebbian_rua.client.station_client import WorldPositionMeters

from ..config import BALL_STATE_FILE, EPISODE_FILE


def _read_json(path: Path) -> dict[str, object] | None:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


async def _wait_for_ready(path: Path, timeout_s: float) -> dict[str, object]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        state = _read_json(path)
        if state is not None and state.get("ready"):
            return state
        await asyncio.sleep(0.02)
    raise TimeoutError(f"no ready ball state at {path}")


def _intercept(
    ball_position: list[float],
    ball_velocity: list[float],
    intercept_y: float,
) -> tuple[list[float], float]:
    velocity_y = float(ball_velocity[1])
    if velocity_y <= 1e-3:
        return list(ball_position), 0.0
    seconds = (intercept_y - float(ball_position[1])) / velocity_y
    target = [float(ball_position[0]), intercept_y, float(ball_position[2])]
    return target, max(seconds, 0.0)


async def run(
    episode_directory: Path,
    *,
    intercept_y: float,
    speed_radians_per_second: float,
    wait_seconds: float,
) -> None:
    state_path = episode_directory / BALL_STATE_FILE
    episode_path = episode_directory / EPISODE_FILE
    await _wait_for_ready(state_path, timeout_s=30.0)

    async with StationClient() as station:
        arm_name = await station.resolve_arm_name(None)
        arm = station.arm(arm_name)
        async with station.holding_lease("autoresearch timed sequence") as lease:
            moving = lease.arm(arm_name)
            if (await arm.state()).mode != ArmMode.holding:
                enabled = await arm.enable()
                if not enabled.completed:
                    raise SystemExit(f"could not enable the arm: {enabled}")

            # Read once to find the target, then read again just before submission
            # so the arrival time is measured from the sequence's own start.
            state = _read_json(state_path)
            if state is None:
                raise SystemExit("ball state disappeared")
            target, _ = _intercept(
                state["ball_position_m"], state["ball_velocity_m_s"], intercept_y
            )
            preview = await arm.preview_pose(WorldPositionMeters(target))
            if isinstance(preview, PreviewRefused):
                raise SystemExit(f"preview refused: {preview.reason}: {preview.detail}")
            if isinstance(preview.outcome, UnavailableProjection):
                raise SystemExit(f"preview unavailable: {preview.outcome.reason}")
            if not isinstance(preview.outcome, ProjectedPoseOutcome):
                raise SystemExit("unexpected preview outcome")
            orientation = QuaternionOrientation(
                quaternion=preview.outcome.pose.quaternion
            )

            state = _read_json(state_path)
            if state is None:
                raise SystemExit("ball state disappeared")
            target, seconds = _intercept(
                state["ball_position_m"], state["ball_velocity_m_s"], intercept_y
            )
            target_pose = ActionSequencePoseMovement(
                position=target,
                orientation=orientation,
                max_joint_speed=speed_radians_per_second,
            )
            move = ActionSequenceMove(
                goal=target_pose,
                at_seconds=max(seconds, 0.05),
                max_joint_speed=speed_radians_per_second,
            )
            print(
                f"ball {state['ball_position_m']} velocity {state['ball_velocity_m_s']} "
                f"target {target} at_seconds {seconds:0.3f}"
            )
            result = await moving.run_action_sequence([move])
            print(f"sequence phase: {result.phase}")

            deadline = time.monotonic() + wait_seconds
            while time.monotonic() < deadline:
                record = _read_json(episode_path)
                if record is not None:
                    print(json.dumps(record, indent=2))
                    return
                await asyncio.sleep(0.1)
            print(f"no episode record at {episode_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-directory", type=Path, required=True)
    parser.add_argument("--intercept-y", type=float, default=0.0)
    parser.add_argument("--speed-radians-per-second", type=float, default=0.2)
    parser.add_argument("--wait-seconds", type=float, default=30.0)
    arguments = parser.parse_args()
    asyncio.run(
        run(
            arguments.episode_directory,
            intercept_y=arguments.intercept_y,
            speed_radians_per_second=arguments.speed_radians_per_second,
            wait_seconds=arguments.wait_seconds,
        )
    )


if __name__ == "__main__":
    main()
