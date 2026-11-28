"""Hand-written interception baseline.

This is the walking-skeleton teacher. It reads the plant's ground-truth ball
state, predicts the intercept, and sends one pose target through the RUA
station. The LLM teacher replaces this policy later, not the station path.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import (
    ArmMode,
    PreviewRefused,
    ProjectedPoseOutcome,
    QuaternionOrientation,
    UnavailableProjection,
)
from hebbian_rua.client.station_client import (
    JointSpeedRadiansPerSecond,
    WorldPositionMeters,
)

from ..config import BALL_STATE_FILE, EPISODE_FILE


def _read_state(path: Path) -> dict[str, object] | None:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


async def _wait_for_ready(path: Path, timeout_s: float) -> dict[str, object]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        state = _read_state(path)
        if state is not None and state.get("ready"):
            return state
        await asyncio.sleep(0.05)
    raise TimeoutError(f"no ready ball state at {path}")


async def run(
    episode_directory: Path,
    *,
    lead_seconds: float,
    speed_radians_per_second: float,
    wait_seconds: float,
) -> None:
    state_path = episode_directory / BALL_STATE_FILE
    episode_path = episode_directory / EPISODE_FILE
    state = await _wait_for_ready(state_path, timeout_s=30.0)
    ball = state["ball_position_m"]
    velocity = state["ball_velocity_m_s"]
    target = [float(ball[i]) + float(velocity[i]) * lead_seconds for i in range(3)]
    print(f"ball at {ball}, target {target}")

    async with StationClient() as station:
        arm_name = await station.resolve_arm_name(None)
        arm = station.arm(arm_name)
        async with station.holding_lease("autoresearch baseline") as lease:
            moving = lease.arm(arm_name)
            if (await arm.state()).mode != ArmMode.holding:
                enabled = await arm.enable()
                if not enabled.completed:
                    raise SystemExit(f"could not enable the arm: {enabled}")

            preview = await arm.preview_pose(WorldPositionMeters(target))
            if isinstance(preview, PreviewRefused):
                raise SystemExit(f"preview refused: {preview.reason}: {preview.detail}")
            match preview.outcome:
                case ProjectedPoseOutcome(pose=pose, within_tolerance=True):
                    target_orientation: QuaternionOrientation = QuaternionOrientation(
                        quaternion=pose.quaternion
                    )
                case ProjectedPoseOutcome(pose=pose, reason=reason):
                    print(f"preview only found an approximate pose: {reason}")
                    target_orientation = QuaternionOrientation(
                        quaternion=pose.quaternion
                    )
                case UnavailableProjection(reason=reason):
                    raise SystemExit(f"preview unavailable: {reason}")

            result = await moving.move_to_pose(
                WorldPositionMeters(target),
                target_orientation,
                max_joint_speed=JointSpeedRadiansPerSecond(speed_radians_per_second),
            )
            print(f"move outcome: {result.outcome} ({result.detail})")

            deadline = time.monotonic() + wait_seconds
            while time.monotonic() < deadline:
                record = _read_state(episode_path)
                if record is not None:
                    print(json.dumps(record, indent=2))
                    return
                await asyncio.sleep(0.1)
            print(f"no episode record at {episode_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-directory", type=Path, required=True)
    parser.add_argument("--lead-seconds", type=float, default=0.0)
    parser.add_argument("--speed-radians-per-second", type=float, default=0.5)
    parser.add_argument("--wait-seconds", type=float, default=30.0)
    arguments = parser.parse_args()
    asyncio.run(
        run(
            arguments.episode_directory,
            lead_seconds=arguments.lead_seconds,
            speed_radians_per_second=arguments.speed_radians_per_second,
            wait_seconds=arguments.wait_seconds,
        )
    )


if __name__ == "__main__":
    main()
