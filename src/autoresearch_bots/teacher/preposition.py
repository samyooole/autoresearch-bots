"""Pre-position the arm at the intercept and wait for the pendulum.

The plant holds the pendulum at its release angle until the release time. This
teacher moves to the intercept before the release, then holds. The ball swings
through the fingers. This is the simplest teacher for the pendulum launch.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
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


def _parse_target(text: str) -> list[float]:
    values = [float(part) for part in text.split(",")]
    if len(values) != 3:
        raise argparse.ArgumentTypeError("expected x,y,z")
    return values


def _target_from_window(state: dict[str, object]) -> list[float]:
    window = state.get("intercept_window_m")
    if not isinstance(window, dict):
        raise SystemExit("no intercept window in the ball state")
    pivot = window["pivot_m"]
    length = float(window["length_m"])
    y = float(window["y_max"]) - 0.005
    z = float(pivot[2]) - math.sqrt(length**2 - (y - float(pivot[1])) ** 2)
    return [float(window["x"]), y, z]


async def run(
    episode_directory: Path,
    *,
    target: list[float] | None,
    speed_radians_per_second: float,
    wait_seconds: float,
) -> None:
    state_path = episode_directory / BALL_STATE_FILE
    episode_path = episode_directory / EPISODE_FILE
    state = await _wait_for_ready(state_path, timeout_s=30.0)
    if target is None:
        target = _target_from_window(state)

    async with StationClient() as station:
        arm_name = await station.resolve_arm_name(None)
        arm = station.arm(arm_name)
        async with station.holding_lease("autoresearch preposition") as lease:
            moving = lease.arm(arm_name)
            if (await arm.state()).mode != ArmMode.holding:
                enabled = await arm.enable()
                if not enabled.completed:
                    raise SystemExit(f"could not enable the arm: {enabled}")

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
            move = ActionSequenceMove(
                goal=ActionSequencePoseMovement(
                    position=target,
                    orientation=orientation,
                    max_joint_speed=speed_radians_per_second,
                ),
                at_seconds=0.0,
                max_joint_speed=speed_radians_per_second,
            )
            print(f"pre-positioning at {target}")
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
    parser.add_argument("--target", type=_parse_target, default=None)
    parser.add_argument("--speed-radians-per-second", type=float, default=0.2)
    parser.add_argument("--wait-seconds", type=float, default=30.0)
    arguments = parser.parse_args()
    asyncio.run(
        run(
            arguments.episode_directory,
            target=arguments.target,
            speed_radians_per_second=arguments.speed_radians_per_second,
            wait_seconds=arguments.wait_seconds,
        )
    )


if __name__ == "__main__":
    main()
