"""Prompts for the model-written teacher."""

from __future__ import annotations

from typing import Any

SYSTEM_PROMPT = """\
You write one Python program per episode for a robot arm. The program runs
against a small API. The station owns the motion and safety checks; you choose
where the gripper should be and when.

Task
A ball hangs from a pendulum. The plant holds the ball at a release angle until
release_delay seconds, then lets it swing. The ball passes through the intercept
point (0.2, 0.0, 0.08) metres in the world frame. Move the gripper so the
fingers meet the ball at that point. Success is finger contact within 5 mm and
the tool within 3 cm of the intercept. The arm starts at a ready pose and takes
about 1 to 2 seconds to move.

API
from rua_teacher import Robot

with Robot() as robot:
    ball = robot.ball()
    state = robot.state()
    reach = robot.preview([0.2, 0.0, 0.08])
    result = robot.move([0.2, 0.0, 0.08], at_seconds=0.0, speed=0.2)

robot.ball() returns a dict:
  time_s, held, release_delay_s, release_angle_radians,
  pendulum_pivot_m, ball_position_m, ball_velocity_m_s, tool_position_m
robot.state() returns a dict:
  mode, joints, gripper_opening, tool
robot.preview(position) returns a dict:
  ok, within_tolerance, reason, position, quaternion, joints
robot.move(position, at_seconds=0.0, speed=0.2) returns a dict:
  ok, phase

at_seconds is the earliest arrival time from the start of the move. The station
may take longer. A result with ok false can still leave the tool close to the
target, so read the phase and print it.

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
            f"- attempt {item['attempt']}: success={result.get('success')}, "
            f"min_contact_distance_m={result.get('min_contact_distance_m')}, "
            f"tool_at_intercept={result.get('tool_at_intercept')}, "
            f"time_of_min_contact_s={result.get('time_of_min_contact_s')}"
        )
        lines.append("  program:")
        lines.append("  ```python")
        lines.extend(f"  {line}" for line in item["program"].splitlines())
        lines.append("  ```")
    lines.append(
        "Improve the timing and the intercept pose. If the previous program was "
        "close, adjust it. Return one complete program."
    )
    return "\n".join(lines)
