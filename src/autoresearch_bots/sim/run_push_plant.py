"""Run the MuJoCo plant for one push episode."""

from __future__ import annotations

import os
import sys

if sys.platform == "darwin":
    os.environ.setdefault("MUJOCO_GL", "cgl")

import argparse
import io
import json
import random
from pathlib import Path

from ..config import (
    CAMERA_CALIBRATION_FILE,
    ENVIRONMENT_PUSH_XML,
    EPISODE_FILE,
    PUSH_DURATION_S,
    PUSH_TARGET_M,
    PUSH_TOLERANCE_M,
)
from ..scorer.push import PushScorer, PushSpec
from ._rua_fixture.arm_config import load_station_arms
from ._rua_fixture.camera_server import CAMERA_SOCKET_NAME, CameraServer
from ._rua_fixture.mujoco_runtime import mujoco
from ._rua_fixture.scene import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    WRIST_CAMERA_NAME,
    build_scene,
    command_delay_seconds,
    scene_name,
)
from ._rua_fixture.settings import MujocoSettings
from ._rua_fixture.sim_plant import PlantArm, serve_plants


def _vector(values) -> tuple[float, float, float]:
    return (float(values[0]), float(values[1]), float(values[2]))


def _write_json(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2))
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket-directory", type=Path, required=True)
    parser.add_argument("--episode-directory", type=Path, required=True)
    parser.add_argument("--duration-seconds", type=float, default=PUSH_DURATION_S)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--block-start", default="0.2,0,0.02")
    parser.add_argument("--target", default=",".join(map(str, PUSH_TARGET_M)))
    parser.add_argument("--tolerance", type=float, default=PUSH_TOLERANCE_M)
    parser.add_argument("--record-frames", action="store_true")
    parser.add_argument(
        "--hidden-mass", choices=("light", "heavy", "random"), default="random"
    )
    arguments = parser.parse_args()

    random.seed(arguments.seed)
    arguments.episode_directory.mkdir(parents=True, exist_ok=True)
    configs = load_station_arms(arguments.socket_directory)
    settings = MujocoSettings(environment=ENVIRONMENT_PUSH_XML)
    model, data = build_scene(configs, settings)

    arm, config = next(iter(configs.items()))
    block_mass = (
        random.choice((0.02, 0.04))
        if arguments.hidden_mass == "random"
        else {"light": 0.02, "heavy": 0.04}[arguments.hidden_mass]
    )
    block_id = int(model.body("block").id)
    model.body_mass[block_id] = block_mass
    model.body_inertia[block_id] = [block_mass * 0.04**2 / 6.0] * 3
    block_joint = model.joint("block_free")
    block_qpos = int(block_joint.qposadr[0])
    block_qvel = int(block_joint.dofadr[0])
    tool_body = int(model.body(scene_name(arm, config.tool_link)).id)
    block_parts = [float(part) for part in arguments.block_start.split(",")]
    block_start = (block_parts[0], block_parts[1], block_parts[2])
    target_parts = [float(part) for part in arguments.target.split(",")]
    target = (target_parts[0], target_parts[1], target_parts[2])
    data.qpos[block_qpos : block_qpos + 7] = [*block_start, 1.0, 0.0, 0.0, 0.0]
    data.qvel[block_qvel : block_qvel + 6] = [0.0] * 6
    target_geom = int(model.geom("target").id)
    model.geom_pos[target_geom] = [target[0], target[1], 0.001]
    mujoco.mj_forward(model, data)
    start_block = _vector(data.qpos[block_qpos : block_qpos + 3])

    spec = PushSpec(
        seed=arguments.seed,
        duration_s=arguments.duration_seconds,
        start_block_m=start_block,
        target_m=target,
        tolerance_m=arguments.tolerance,
        hidden_mass_kg=block_mass,
    )
    scorer = PushScorer(spec=spec)
    state_path = arguments.episode_directory / "scene_state.json"
    episode_path = arguments.episode_directory / EPISODE_FILE

    camera_views = {
        "overview": "overview",
        "wrist": scene_name(arm, WRIST_CAMERA_NAME),
    }
    overview_camera_id = int(model.camera("overview").id)
    (arguments.episode_directory / CAMERA_CALIBRATION_FILE).write_text(
        json.dumps(
            {
                "name": "overview",
                "position_m": [float(v) for v in model.cam_pos[overview_camera_id]],
                "quaternion_wxyz": [
                    float(v) for v in model.cam_quat[overview_camera_id]
                ],
                "fovy_degrees": float(model.cam_fovy[overview_camera_id]),
                "width": FRAME_WIDTH,
                "height": FRAME_HEIGHT,
            },
            indent=2,
        )
    )

    frame_directory = arguments.episode_directory / "frames"
    if arguments.record_frames:
        frame_directory.mkdir(parents=True, exist_ok=True)
    frame_index = 0
    next_frame_time = 0.0
    renderer: mujoco.Renderer | None = None

    def render(camera: str) -> bytes:
        nonlocal renderer
        if renderer is None:
            renderer = mujoco.Renderer(model, FRAME_HEIGHT, FRAME_WIDTH)
        renderer.update_scene(data, camera=camera_views[camera])
        encoded = io.BytesIO()
        from PIL import Image

        Image.fromarray(renderer.render()).save(encoded, format="JPEG", quality=85)
        return encoded.getvalue()

    cameras = CameraServer(
        arguments.socket_directory / CAMERA_SOCKET_NAME, sorted(camera_views), render
    )

    scene_joints = [scene_name(arm, name) for name in config.station.joint_names]
    gripper = (
        scene_name(arm, settings.gripper_joint)
        if config.simulation_model.gripper_force_fraction is not None
        else None
    )
    arms = {
        arm: PlantArm(
            joint_names=scene_joints,
            controller_joint_names=config.driven_joints,
            actuator_names=scene_joints,
            gripper_joint=gripper,
            gripper_actuator=gripper,
            effort_per_newton_metre=config.simulation_model.effort_per_newton_metre(
                settings.rated_actuator_force
            ),
            command_delay_seconds=command_delay_seconds(model, arm),
            step_timeout_seconds=(
                config.sim_plant.reply_timeout_seconds if config.sim_plant else 5.0
            ),
        )
    }

    def record_frames() -> None:
        nonlocal frame_index, next_frame_time
        if not arguments.record_frames:
            return
        if float(data.time) < next_frame_time:
            return
        next_frame_time = float(data.time) + 0.2
        image = render("overview")
        (frame_directory / f"overview-{frame_index:05d}.jpg").write_bytes(image)
        frame_index += 1

    def after_step() -> None:
        block_position = _vector(data.qpos[block_qpos : block_qpos + 3])
        block_velocity = _vector(data.qvel[block_qvel : block_qvel + 3])
        tool_position = _vector(data.xpos[tool_body])
        scorer.update(float(data.time), block_position, tool_position)
        _write_json(
            state_path,
            {
                "ready": True,
                "time_s": float(data.time),
                "block_position_m": block_position,
                "block_velocity_m_s": block_velocity,
                "tool_position_m": tool_position,
                "target_m": target,
                "start_block_m": start_block,
            },
        )
        cameras.serve_pending()
        record_frames()

    reason = "duration"
    completed = True
    try:
        serve_plants(
            model,
            data,
            arms,
            arguments.socket_directory,
            after_step=after_step,
            max_seconds=arguments.duration_seconds,
        )
    except (BrokenPipeError, ConnectionError):
        reason = "disconnected"
        completed = False
    finally:
        cameras.close()
        if renderer is not None:
            renderer.close()
        record = scorer.finish(reason=reason, completed=completed)
        _write_json(episode_path, record.model_dump(mode="json"))
        print(json.dumps(record.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
