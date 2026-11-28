"""Small synchronous API for a model-written teacher program.

The program sees only this API, the standard library and NumPy. It never sees
the station client directly, so the safe motion path stays in one place.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any, Self

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import (
    ActionSequenceMove,
    ActionSequencePoseMovement,
    ApproachDirection,
    ArmMode,
    GraspOrientation,
    NamedApproach,
    PreviewRefused,
    ProjectedPoseOutcome,
    QuaternionOrientation,
    UnavailableProjection,
)
from hebbian_rua.client.station_client import WorldPositionMeters

from ..config import BALL_STATE_FILE, CAMERA_CALIBRATION_FILE
from ..perception.ball import detect_red_ball, pixel_to_world


class Robot:
    """One teacher episode against the running station."""

    def __init__(self, station_url: str | None = None) -> None:
        if station_url is not None:
            os.environ["HEBBIAN_STATION_URL"] = station_url
        episode = os.environ.get("AUTORESEARCH_EPISODE_DIR")
        if not episode:
            raise RuntimeError("AUTORESEARCH_EPISODE_DIR is not set")
        self.episode_directory = Path(episode)
        self._loop = asyncio.new_event_loop()
        self._client: Any = None
        self._lease_context: Any = None
        self._lease: Any = None
        self._arm: Any = None
        self._moving: Any = None
        self._previous_estimate: dict[str, Any] | None = None
        self._connect()

    def _run(self, awaitable: Any) -> Any:
        return self._loop.run_until_complete(awaitable)

    def _connect(self) -> None:
        deadline = time.monotonic() + 15.0
        while True:
            try:
                self._client = self._run(StationClient().__aenter__())
                arm_name = self._run(self._client.resolve_arm_name(None))
                break
            except Exception:
                self._client = None
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.2)
        self._arm = self._client.arm(arm_name)
        deadline = time.monotonic() + 15.0
        while True:
            try:
                self._lease_context = self._client.holding_lease("llm teacher")
                self._lease = self._run(self._lease_context.__aenter__())
                break
            except Exception:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.2)
        self._moving = self._lease.arm(arm_name)
        state = self._run(self._arm.state())
        if state.mode != ArmMode.holding:
            enabled = self._run(self._arm.enable())
            if not enabled.completed:
                raise RuntimeError(f"could not enable the arm: {enabled}")

    def close(self) -> None:
        try:
            if self._lease_context is not None:
                self._run(self._lease_context.__aexit__(None, None, None))
        finally:
            if self._client is not None:
                self._run(self._client.__aexit__(None, None, None))
            self._loop.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def ball(self) -> dict[str, Any]:
        """The plant's published ball and launch state."""

        return json.loads((self.episode_directory / BALL_STATE_FILE).read_text())

    def camera(self, name: str = "sim_overview") -> bytes:
        """One JPEG frame from the station camera."""

        frame = self._run(self._client.camera_jpeg(name))
        return frame.jpeg

    def mark_target(self, target: list[float]) -> None:
        """Write the target a teacher program actually commands."""

        (self.episode_directory / "target.json").write_text(
            json.dumps({"target": [float(value) for value in target]}, indent=2)
        )

    def record(self) -> dict[str, Any]:
        """Write the first decision's observation for the student dataset."""

        observation = {
            "estimate": self.estimate(),
            "state": self.state(),
            "task": self.task(),
        }
        (self.episode_directory / "observation.json").write_text(
            json.dumps(observation, indent=2)
        )
        return observation

    def scene(self) -> dict[str, Any]:
        """The push task's plant state. Ground truth for a teacher program."""

        return json.loads(
            (self.episode_directory / "scene_state.json").read_text()
        )

    def task(self) -> dict[str, Any]:
        """The task state. It does not include the ball's ground truth."""

        state = self.ball()
        return {
            "time_s": state.get("time_s"),
            "held": state.get("held"),
            "release_delay_s": state.get("release_delay_s"),
            "pendulum_pivot_m": state.get("pendulum_pivot_m"),
            "pendulum_length_m": state.get("pendulum_length_m"),
        }

    def estimate(self) -> dict[str, Any]:
        """Estimate the ball from the overview camera and the known plane."""

        if os.environ.get("AUTORESEARCH_BALL_SOURCE") == "truth":
            state = self.ball()
            position = state.get("ball_position_m")
            if not isinstance(position, list):
                return {"ok": False, "reason": "no_ball"}
            return {
                "ok": True,
                "position": [float(value) for value in position],
                "velocity": [
                    float(value) for value in state.get("ball_velocity_m_s", [0, 0, 0])
                ],
                "time_s": float(state.get("time_s") or 0.0),
                "pixel": None,
                "pixels": 0,
                "source": "truth",
            }
        calibration = json.loads(
            (self.episode_directory / CAMERA_CALIBRATION_FILE).read_text()
        )
        jpeg = self.camera(calibration.get("station_camera", "sim_overview"))
        detected = detect_red_ball(jpeg)
        if detected is None:
            return {"ok": False, "reason": "no_ball"}
        pixel_u, pixel_v, pixels = detected
        position = pixel_to_world(pixel_u, pixel_v, calibration)
        time_s = float(self.ball().get("time_s") or 0.0)
        velocity = [0.0, 0.0, 0.0]
        if self._previous_estimate is not None:
            previous = self._previous_estimate
            dt = time_s - float(previous["time_s"])
            if dt > 1e-6:
                velocity = [
                    (position[index] - float(previous["position"][index])) / dt
                    for index in range(3)
                ]
        estimate = {
            "ok": True,
            "position": list(position),
            "velocity": velocity,
            "time_s": time_s,
            "pixel": [pixel_u, pixel_v],
            "pixels": pixels,
        }
        self._previous_estimate = estimate
        return estimate

    def state(self) -> dict[str, Any]:
        """The measured arm state and tool pose."""

        state = self._run(self._arm.state())
        tool = None
        if state.tool is not None:
            tool = {
                "position": list(state.tool.position),
                "quaternion": list(state.tool.quaternion),
            }
        return {
            "mode": str(state.mode),
            "joints": list(state.measured_joints),
            "gripper_opening": state.gripper_opening,
            "tool": tool,
        }

    def preview(
        self,
        position: list[float],
        *,
        approach: str | list[float] | None = None,
        jaw_yaw: float = 0.0,
    ) -> dict[str, Any]:
        """Ask the station whether the tool can reach a position.

        ``approach`` is ``"down"``, ``"forward"`` or a world direction. Without
        it, the solver chooses the orientation.
        """

        if approach is None:
            orientation = None
        elif isinstance(approach, str):
            orientation = GraspOrientation(
                approach=NamedApproach(approach), jaw_yaw_radians=jaw_yaw
            )
        else:
            orientation = GraspOrientation(
                approach=ApproachDirection(list(approach)), jaw_yaw_radians=jaw_yaw
            )
        preview = self._run(
            self._arm.preview_pose(WorldPositionMeters(list(position)), orientation)
        )
        if isinstance(preview, PreviewRefused):
            return {"ok": False, "reason": preview.reason, "detail": preview.detail}
        outcome = preview.outcome
        if isinstance(outcome, UnavailableProjection):
            return {"ok": False, "reason": "unavailable", "detail": outcome.reason}
        if not isinstance(outcome, ProjectedPoseOutcome):
            return {"ok": False, "reason": "unexpected_preview"}
        return {
            "ok": True,
            "within_tolerance": outcome.within_tolerance,
            "reason": outcome.reason,
            "position": list(outcome.pose.position),
            "quaternion": list(outcome.pose.quaternion),
            "joints": list(outcome.pose.joints),
        }

    def _record_decision(self, position: list[float], speed: float) -> None:
        scene_path = self.episode_directory / "scene_state.json"
        if not scene_path.exists():
            return
        row = {
            "observation": {"scene": json.loads(scene_path.read_text())},
            "action": {"position": [float(value) for value in position], "speed": speed},
        }
        with (self.episode_directory / "decisions.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")

    def move(
        self,
        position: list[float],
        *,
        at_seconds: float = 0.0,
        speed: float = 0.2,
        approach: str | list[float] | None = None,
        jaw_yaw: float = 0.0,
    ) -> dict[str, Any]:
        """Pre-position at a position. ``at_seconds`` is the earliest arrival."""

        self._record_decision(position, speed)
        preview = self.preview(position, approach=approach, jaw_yaw=jaw_yaw)
        if not preview.get("ok"):
            return preview
        goal = ActionSequencePoseMovement(
            position=list(preview["position"]),
            orientation=QuaternionOrientation(quaternion=preview["quaternion"]),
            max_joint_speed=speed,
        )
        move = ActionSequenceMove(
            goal=goal,
            at_seconds=max(float(at_seconds), 0.0),
            max_joint_speed=speed,
        )
        result = self._run(self._moving.run_action_sequence([move]))
        return {
            "ok": getattr(result.phase, "state", None) == "completed",
            "phase": result.phase.model_dump(mode="json"),
        }
