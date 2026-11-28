"""Prompts for the model-written teacher."""

from __future__ import annotations

from typing import Any

SYSTEM_PROMPT = """\
You write one Python program per episode for a robot arm. The program runs
against a small API. The station owns the motion and safety checks; you choose
where the gripper should be and when.

Task
A ball hangs from a pendulum. The plant holds the ball at a release angle until
release_delay seconds, then lets it swing. The ball passes through an intercept
window on the swing. The window is given in robot.task()["intercept_window_m"]:
  x, y_min, y_max, pivot_m, length_m
The ball's position comes from the camera: robot.estimate().
Choose a point in the window:
  x = window["x"]
  y between window["y_min"] and window["y_max"]
  z = pivot_m[2] - sqrt(length_m**2 - (y - pivot_m[1])**2)
Move the gripper there. Success is finger contact within 5 mm while the ball is
inside the window. The arm takes 1 to 2 seconds to move, so arrive before the
ball does.

API
from rua_teacher import Robot

with Robot() as robot:
    task = robot.task()
    estimate = robot.estimate()
    state = robot.state()
    reach = robot.preview([0.2, 0.0, 0.18], approach=None)
    result = robot.move([0.2, 0.025, 0.182], at_seconds=0.0, speed=1.0)

robot.task() returns a dict:
  time_s, held, release_delay_s, release_angle_radians,
  intercept_window_m, pendulum_pivot_m
robot.estimate() returns a dict:
  ok, position, velocity, time_s, pixel, pixels
robot.state() returns a dict:
  mode, joints, gripper_opening, tool
robot.preview(position, approach=None, jaw_yaw=0.0) returns a dict:
  ok, within_tolerance, reason, position, quaternion, joints
robot.move(position, at_seconds=0.0, speed=1.0, approach=None, jaw_yaw=0.0)
returns a dict:
  ok, phase

at_seconds is the earliest arrival time from the start of the move. The station
may take longer. A result with ok false can still leave the tool close to the
target, so read the phase and print it. The free approach is the most reachable.
Use approach only if the free preview is not within tolerance.

Do not use robot.ball(). It is a debug view with the ground-truth ball state.

Rules
Return exactly one Python program in a python code block.
Use only the API, the standard library and NumPy.
Do not open network connections, start processes, or write files.
Print useful diagnostics to stdout.
The program must finish in under 30 seconds.
"""


def user_prompt(attempt: int, history: list[dict[str, Any]]) -> str:
    lines = [f"Attempt {attempt}. Write the next program."]
    if not history:
        lines.append("There are no previous attempts.")
        return "\n".join(lines)
    lines.append("Previous attempts:")
    for item in history:
        result = item["result"]
        lines.append(
            f"- attempt {item['attempt']}: release_angle="
            f"{item.get('release_angle')}, release_delay="
            f"{item.get('release_delay')}, success={result.get('success')}, "
            f"min_contact_distance_m={result.get('min_contact_distance_m')}, "
            f"ball_in_window={result.get('ball_in_window')}"
        )
        lines.append("  program:")
        lines.append("  ```python")
        lines.extend(f"  {line}" for line in item["program"].splitlines())
        lines.append("  ```")
    lines.append(
        "Improve the target and the timing. Read the window from the ball state. "
        "Return one complete program."
    )
    return "\n".join(lines)
