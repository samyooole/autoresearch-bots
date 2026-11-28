"""Run the MuJoCo plant for one interception episode.

The station owns the arm and the control loop. This process supplies physics,
cameras and the ball, and writes the episode record that the teacher reads.

Two launches are supported:

- ``static``: a free ball with a prescribed start position and velocity.
- ``pendulum``: a ball on a light rod, held at a release angle and then freed.
"""

from __future__ import annotations

import os
import sys

# MuJoCo chooses its GL backend on first import. Use the macOS CGL backend for
# offscreen camera rendering in a headless plant process.
if sys.platform == "darwin":
    os.environ.setdefault("MUJOCO_GL", "cgl")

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
    CAMERA_CALIBRATION_FILE,
    CONTACT_TOLERANCE_M,
    ENVIRONMENT_PENDULUM_XML,
    ENVIRONMENT_STATIC_XML,
    EPISODE_FILE,
    EPISODE_SECONDS,
    PENDULUM_INTERCEPT_M,
    PENDULUM_LENGTH_M,
    PENDULUM_RELEASE_ANGLE_RADIANS,
    PENDULUM_RELEASE_DELAY_S,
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
    scene_name,
)
from ._rua_fixture.settings import MujocoSettings
from ._rua_fixture.sim_plant import PlantArm, serve_plants


def _parse_vector(text: str, length: int) -> tuple[float, ...]:
    values = tuple(float(part) for part in text.split(","))
    if len(values) != length:
        raise argparse.ArgumentTypeError(f"expected {length} comma-separated numbers")
    return values


def _vector(values: np.ndarray) -> tuple[float, float, float]:
    return (float(values[0]), float(values[1]), float(values[2]))


def _write_json(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2))
    temporary.replace(path)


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket-directory", type=Path, required=True)
    parser.add_argument("--episode-directory", type=Path, required=True)
    parser.add_argument("--duration-seconds", type=float, default=EPISODE_SECONDS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--launch", choices=("static", "pendulum"), default="static")
    parser.add_argument("--ball-start", default=",".join(map(str, BALL_START_M)))
    parser.add_argument("--ball-velocity", default=",".join(map(str, BALL_VELOCITY_M_S)))
    parser.add_argument("--release-delay", type=float, default=PENDULUM_RELEASE_DELAY_S)
    parser.add_argument(
        "--release-angle", type=float, default=PENDULUM_RELEASE_ANGLE_RADIANS
    )
    parser.add_argument("--contact-tolerance", type=float, default=CONTACT_TOLERANCE_M)
    parser.add_argument(
        "--release-after-file",
        type=Path,
        default=None,
        help="For the pendulum, hold until this file exists, then wait release_delay.",
    )
    parser.add_argument(
        "--window-min-y",
        type=float,
        default=None,
        help="Override the lower y of the intercept window.",
    )
    parser.add_argument(
        "--window-max-y",
        type=float,
        default=None,
        help="Override the upper y of the intercept window.",
    )
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument(
        "--no-cameras",
        action="store_true",
        help="Do not start the camera server. Use with --viewer to avoid two GL contexts.",
    )
    parser.add_argument(
        "--record-frames",
        action="store_true",
        help="Write overview and wrist JPEGs to <episode>/frames at 10 Hz.",
    )
    arguments = parser.parse_args()

    random.seed(arguments.seed)
    np.random.seed(arguments.seed)

    arguments.episode_directory.mkdir(parents=True, exist_ok=True)
    configs = load_station_arms(arguments.socket_directory)
    environment = (
        ENVIRONMENT_PENDULUM_XML
        if arguments.launch == "pendulum"
        else ENVIRONMENT_STATIC_XML
    )
    settings = MujocoSettings(environment=environment)
    model, data = build_scene(configs, settings)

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

    ball_body: int | None = None
    ball_qpos: int | None = None
    ball_qvel: int | None = None
    hinge_qpos: int | None = None
    hinge_dof: int | None = None
    pendulum_pivot: tuple[float, float, float] | None = None

    if arguments.launch == "static":
        ball_start = _parse_vector(arguments.ball_start, 3)
        ball_velocity = _parse_vector(arguments.ball_velocity, 3)
        ball_start = (ball_start[0], ball_start[1], max(ball_start[2], BALL_RADIUS_M))
        _place_ball(model, data, ball_start, ball_velocity)
        ball_qpos, ball_qvel = _ball_addresses(model)
    else:
        hinge = model.joint("pendulum_hinge")
        hinge_qpos = int(hinge.qposadr[0])
        hinge_dof = int(hinge.dofadr[0])
        ball_body = int(model.body("pendulum_ball").id)
        pendulum_body = int(model.body("pendulum").id)
        pendulum_pivot = _vector(data.xpos[pendulum_body])
        data.qpos[hinge_qpos] = arguments.release_angle
        data.qvel[hinge_dof] = 0.0
        mujoco.mj_kinematics(model, data)
        ball_start = _vector(data.xpos[ball_body])
        ball_velocity = (0.0, 0.0, 0.0)

    window = None
    if arguments.launch == "pendulum":
        if arguments.window_min_y is not None and arguments.window_max_y is not None:
            window = (arguments.window_min_y, arguments.window_max_y)
        else:
            # The ball is released on one side of the pivot and swings down.
            # The window is a 2.5 cm band just off the bottom on the release
            # side of the pivot. The teacher must read the side.
            pivot_y = float(pendulum_pivot[1]) if pendulum_pivot else 0.0
            window = (
                (pivot_y - 0.03, pivot_y - 0.005)
                if arguments.release_angle < 0.0
                else (pivot_y + 0.005, pivot_y + 0.03)
            )
    spec = EpisodeSpec(
        seed=arguments.seed,
        duration_s=arguments.duration_seconds,
        ball_start_m=ball_start,
        ball_velocity_m_s=ball_velocity,
        ball_radius_m=BALL_RADIUS_M,
        contact_tolerance_m=arguments.contact_tolerance,
        launch=arguments.launch,
        release_delay_s=arguments.release_delay,
        window_y_m=window,
    )
    scorer = InterceptionScorer(spec=spec)
    state_path = arguments.episode_directory / BALL_STATE_FILE
    episode_path = arguments.episode_directory / EPISODE_FILE
    trace_path = arguments.episode_directory / "ball_trace.jsonl"
    trace = trace_path.open("w")

    camera_views: dict[str, mujoco.MjvCamera | str] = {
        "overview": "overview",
        "wrist": scene_name(arm, WRIST_CAMERA_NAME),
    }
    overview_camera_id = int(model.camera("overview").id)
    (arguments.episode_directory / CAMERA_CALIBRATION_FILE).write_text(
        json.dumps(
            {
                "name": "overview",
                "position_m": [float(value) for value in model.cam_pos[overview_camera_id]],
                "quaternion_wxyz": [
                    float(value) for value in model.cam_quat[overview_camera_id]
                ],
                "fovy_degrees": float(model.cam_fovy[overview_camera_id]),
                "width": FRAME_WIDTH,
                "height": FRAME_HEIGHT,
                "plane_x_m": 0.2,
            },
            indent=2,
        )
    )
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

    frame_directory = arguments.episode_directory / "frames"
    if arguments.record_frames:
        frame_directory.mkdir(parents=True, exist_ok=True)
    frame_index = 0
    next_frame_time = 0.0

    cameras: CameraServer | None = None
    if not arguments.no_cameras:
        cameras = CameraServer(
            arguments.socket_directory / CAMERA_SOCKET_NAME,
            sorted(camera_views),
            render,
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

    previous_ball_position: tuple[float, float, float] | None = None
    previous_time: float | None = None
    release_trigger_time: float | None = None

    def pendulum_held() -> bool:
        nonlocal release_trigger_time
        if arguments.launch != "pendulum":
            return False
        if arguments.release_after_file is None:
            return float(data.time) < arguments.release_delay
        if not arguments.release_after_file.exists():
            return True
        if release_trigger_time is None:
            release_trigger_time = float(data.time)
        return (float(data.time) - release_trigger_time) < arguments.release_delay

    def ball_state() -> tuple[tuple[float, float, float], tuple[float, float, float], bool]:
        nonlocal previous_ball_position, previous_time
        if arguments.launch == "static":
            assert ball_qpos is not None and ball_qvel is not None
            position = _vector(data.qpos[ball_qpos : ball_qpos + 3])
            velocity = _vector(data.qvel[ball_qvel : ball_qvel + 3])
            return position, velocity, False
        assert ball_body is not None and hinge_qpos is not None and hinge_dof is not None
        held = pendulum_held()
        position = _vector(data.xpos[ball_body])
        if (
            held
            or previous_ball_position is None
            or previous_time is None
            or data.time <= previous_time
        ):
            velocity = (0.0, 0.0, 0.0)
        else:
            dt = float(data.time) - previous_time
            velocity = tuple(
                (position[index] - previous_ball_position[index]) / dt
                for index in range(3)
            )
        previous_ball_position = position
        previous_time = float(data.time)
        return position, velocity, held

    def record_frames() -> None:
        nonlocal frame_index, next_frame_time
        if not arguments.record_frames:
            return
        if float(data.time) < next_frame_time:
            return
        next_frame_time = float(data.time) + 0.1
        for camera in ("overview", "wrist"):
            image = render(camera)
            (frame_directory / f"{camera}-{frame_index:05d}.jpg").write_bytes(image)
        frame_index += 1

    def after_step() -> None:
        if pendulum_held():
            assert hinge_qpos is not None and hinge_dof is not None
            data.qpos[hinge_qpos] = arguments.release_angle
            data.qvel[hinge_dof] = 0.0
            mujoco.mj_kinematics(model, data)

        tool_position = _vector(data.xpos[tool_body])
        ball_position, ball_velocity_now, held = ball_state()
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
        trace.write(
            json.dumps(
                {
                    "time_s": float(data.time),
                    "ball_position_m": ball_position,
                    "ball_velocity_m_s": ball_velocity_now,
                    "tool_position_m": tool_position,
                    "contact_distance_m": contact_distance,
                }
            )
            + "\n"
        )
        trace.flush()
        _write_json(
            state_path,
            {
                "ready": True,
                "launch": arguments.launch,
                "time_s": float(data.time),
                "ball_position_m": ball_position,
                "ball_velocity_m_s": ball_velocity_now,
                "tool_position_m": tool_position,
                "held": held,
                "release_delay_s": arguments.release_delay,
                "release_angle_radians": arguments.release_angle,
                "pendulum_pivot_m": pendulum_pivot,
                "pendulum_length_m": PENDULUM_LENGTH_M,
                "intercept_window_m": (
                    {
                        "x": pendulum_pivot[0] if pendulum_pivot else PENDULUM_INTERCEPT_M[0],
                        "y_min": window[0],
                        "y_max": window[1],
                        "pivot_m": pendulum_pivot,
                        "length_m": PENDULUM_LENGTH_M,
                    }
                    if window is not None
                    else None
                ),
            },
        )
        if cameras is not None:
            cameras.serve_pending()
        record_frames()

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

                def after_step_with_viewer() -> None:
                    after_step()
                    sync_window()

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
        trace.close()
        if cameras is not None:
            cameras.close()
        if renderer is not None:
            renderer.close()
        record = scorer.finish(reason=reason, completed=completed)
        _write_json(episode_path, record.model_dump(mode="json"))
        print(json.dumps(record.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
