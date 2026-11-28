"""Run the MuJoCo plant for one interception episode.

The station owns the arm and the control loop. This process supplies physics,
cameras and the ball, and writes the episode record that the teacher reads.
"""

from __future__ import annotations

import argparse
import io
import json
import random
from pathlib import Path

import numpy as np

from ..config import (
    BALL_RADIUS_M,
    BALL_START_M,
    BALL_STATE_FILE,
    BALL_VELOCITY_M_S,
    CONTACT_TOLERANCE_M,
    ENVIRONMENT_XML,
    EPISODE_FILE,
    EPISODE_SECONDS,
)
from ..scorer.episode import EpisodeSpec, InterceptionScorer
from ._rua_fixture.arm_config import load_station_arms
from ._rua_fixture.camera_server import CAMERA_SOCKET_NAME, CameraServer
from ._rua_fixture.mujoco_runtime import mujoco
from ._rua_fixture.scene import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    WRIST_CAMERA_NAME,
    build_scene,
    command_delay_seconds,
    overview_camera,
    scene_name,
)
from ._rua_fixture.settings import MujocoSettings
from ._rua_fixture.sim_plant import PlantArm, serve_plants


def _parse_vector(text: str, length: int) -> tuple[float, ...]:
    values = tuple(float(part) for part in text.split(","))
    if len(values) != length:
        raise argparse.ArgumentTypeError(f"expected {length} comma-separated numbers")
    return values


def _ball_addresses(model: mujoco.MjModel) -> tuple[int, int]:
    joint = model.joint("ball_free")
    return int(joint.qposadr[0]), int(joint.dofadr[0])


def _place_ball(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    position_m: tuple[float, float, float],
    velocity_m_s: tuple[float, float, float],
) -> None:
    qpos, qvel = _ball_addresses(model)
    data.qpos[qpos : qpos + 7] = [*position_m, 1.0, 0.0, 0.0, 0.0]
    data.qvel[qvel : qvel + 6] = [*velocity_m_s, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)


def _vector(values: np.ndarray) -> tuple[float, float, float]:
    return (float(values[0]), float(values[1]), float(values[2]))


def _write_json(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2))
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket-directory", type=Path, required=True)
    parser.add_argument("--episode-directory", type=Path, required=True)
    parser.add_argument("--duration-seconds", type=float, default=EPISODE_SECONDS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ball-start", default=",".join(map(str, BALL_START_M)))
    parser.add_argument("--ball-velocity", default=",".join(map(str, BALL_VELOCITY_M_S)))
    parser.add_argument("--contact-tolerance", type=float, default=CONTACT_TOLERANCE_M)
    parser.add_argument("--viewer", action="store_true")
    arguments = parser.parse_args()

    random.seed(arguments.seed)
    np.random.seed(arguments.seed)

    arguments.episode_directory.mkdir(parents=True, exist_ok=True)
    ball_start = _parse_vector(arguments.ball_start, 3)
    ball_velocity = _parse_vector(arguments.ball_velocity, 3)
    ball_start = (ball_start[0], ball_start[1], max(ball_start[2], BALL_RADIUS_M))

    configs = load_station_arms(arguments.socket_directory)
    settings = MujocoSettings(environment=ENVIRONMENT_XML)
    model, data = build_scene(configs, settings)
    _place_ball(model, data, ball_start, ball_velocity)

    ball_qpos, ball_qvel = _ball_addresses(model)
    ball_geom = int(model.geom("ball_geom").id)
    arm, config = next(iter(configs.items()))
    mesh_ids = {model.mesh(index).name: index for index in range(model.nmesh)}
    # attach_body prefixes the arm's mesh names, so look them up by the scene name.
    finger_meshes = {
        mesh_ids[name]
        for name in (
            scene_name(arm, "fixed_finger"),
            scene_name(arm, "moving_finger"),
            scene_name(arm, "moving_carrier"),
        )
        if name in mesh_ids
    }
    finger_geoms = [
        geom
        for geom in range(model.ngeom)
        if int(model.geom_dataid[geom]) in finger_meshes
    ]
    tool_body = int(model.body(scene_name(arm, config.tool_link)).id)

    spec = EpisodeSpec(
        seed=arguments.seed,
        duration_s=arguments.duration_seconds,
        ball_start_m=ball_start,
        ball_velocity_m_s=ball_velocity,
        ball_radius_m=BALL_RADIUS_M,
        contact_tolerance_m=arguments.contact_tolerance,
    )
    scorer = InterceptionScorer(spec=spec)
    state_path = arguments.episode_directory / BALL_STATE_FILE
    episode_path = arguments.episode_directory / EPISODE_FILE

    camera_views: dict[str, mujoco.MjvCamera | str] = {
        "overview": overview_camera(configs),
        "wrist": scene_name(arm, WRIST_CAMERA_NAME),
    }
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

    arms: dict[str, PlantArm] = {}
    scene_joints = [scene_name(arm, name) for name in config.station.joint_names]
    gripper = (
        scene_name(arm, settings.gripper_joint)
        if config.simulation_model.gripper_force_fraction is not None
        else None
    )
    arms[arm] = PlantArm(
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

    def after_step() -> None:
        tool_position = _vector(data.xpos[tool_body])
        ball_position = _vector(data.qpos[ball_qpos : ball_qpos + 3])
        ball_velocity_now = _vector(data.qvel[ball_qvel : ball_qvel + 3])
        contact_distance = min(
            (
                float(mujoco.mj_geomDistance(model, data, ball_geom, finger, 0.1, None))
                for finger in finger_geoms
            ),
            default=None,
        )
        scorer.update(
            float(data.time), tool_position, ball_position, contact_distance
        )
        _write_json(
            state_path,
            {
                "ready": True,
                "time_s": float(data.time),
                "ball_position_m": ball_position,
                "ball_velocity_m_s": ball_velocity_now,
                "tool_position_m": tool_position,
            },
        )
        cameras.serve_pending()

    viewer_sync = None
    reason = "duration"
    completed = True
    try:
        if arguments.viewer:
            from mujoco import viewer as mujoco_viewer

            with mujoco_viewer.launch_passive(model, data) as window:

                def sync_window() -> None:
                    if not window.is_running():
                        raise RuntimeError("viewer closed")
                    window.sync()

                viewer_sync = sync_window

                def after_step_with_viewer() -> None:
                    after_step()
                    viewer_sync()

                serve_plants(
                    model,
                    data,
                    arms,
                    arguments.socket_directory,
                    after_step=after_step_with_viewer,
                    max_seconds=arguments.duration_seconds,
                )
        else:
            serve_plants(
                model,
                data,
                arms,
                arguments.socket_directory,
                after_step=after_step,
                max_seconds=arguments.duration_seconds,
            )
    except (RuntimeError, BrokenPipeError, ConnectionError):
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
