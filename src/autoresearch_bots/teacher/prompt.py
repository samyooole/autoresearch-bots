"""Prompts for the model-written teacher."""

from __future__ import annotations

from typing import Any

SYSTEM_PROMPT = """\
You write one Python program per episode for a robot arm. The program runs
against a small API. The station owns the motion and safety checks; you choose
where the gripper should be and when.

Task
A ball hangs from a pendulum. The plant holds the ball at a release angle until
release_delay seconds, then lets it swing down toward the bottom. The ball can
be released from either side of the pivot. The intercept window is a 2.5 cm
band just off the bottom, on the side of the pivot where the ball is now. Read
that side from robot.estimate() and the pivot from robot.task(). The camera is
the only source of the ball's position.
Choose a point in the window:
  x = window["x"]
  y between window["y_min"] and window["y_max"]
  z = pivot_m[2] - sqrt(length_m**2 - (y - pivot_m[1])**2)
Move the gripper to that point. Success is finger contact within 5 mm while the
ball is inside the 2.5 cm band on the ball's side. The arm takes 1 to 2 seconds to move, so arrive
before the ball does.

API
from rua_teacher import Robot

with Robot() as robot:
    task = robot.task()
    estimate = robot.estimate()
    pivot = task["pendulum_pivot_m"]
    side = 1.0 if estimate["position"][1] > pivot[1] else -1.0
    y = pivot[1] + side * 0.0175
    length = task["pendulum_length_m"]
    z = pivot[2] - (length**2 - (y - pivot[1])**2) ** 0.5
    reach = robot.preview([pivot[0], y, z], approach=None)
    result = robot.move([pivot[0], y, z], at_seconds=0.0, speed=1.0)

robot.task() returns a dict:
  time_s, held, release_delay_s, pendulum_pivot_m, pendulum_length_m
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


PUSH_SYSTEM_PROMPT = """\
You write one Python program per episode for a robot arm. The task is to push a
4 cm block to a target on a table.

The plant publishes the block, the target and the tool in robot.scene():
  block_position_m, target_m, tool_position_m, time_s, block_velocity_m_s
Use that state to plan. The block is at z = 0.02 and the target is 6 cm away in
+y. The success tolerance is 1.5 cm.

The block mass is hidden. The plant chooses a light or a heavy block and does not
put the mass in robot.scene(). You must probe it:
1. Push the block a small known distance, for example 0.02 m at speed 0.25.
2. Read the block displacement from robot.scene(). The gain is displacement /
   command.
3. Push to the target with command = (target_y - block_y) / gain - 0.016, at
   speed 0.3. The 0.016 m subtraction corrects the push overshoot.

This probe works on both masses. A program that pushes without probing fails on
one of them. A single fast push overshoots. The tool frame is the midpoint
between the fingers. A move can return ok false when the block resists; the
block can still move, so read the result and continue.

API
from rua_teacher import Robot

with Robot() as robot:
    scene = robot.scene()
    state = robot.state()
    reach = robot.preview([0.2, -0.06, 0.03], approach=None)
    result = robot.move([0.2, -0.06, 0.03], at_seconds=0.0, speed=1.0)

robot.scene() returns a dict:
  block_position_m, target_m, tool_position_m, time_s, block_velocity_m_s,
  start_block_m
robot.state() returns a dict:
  mode, joints, gripper_opening, tool
robot.preview(position, approach=None, jaw_yaw=0.0) returns a dict:
  ok, within_tolerance, reason, position, quaternion, joints
robot.move(position, at_seconds=0.0, speed=1.0, approach=None, jaw_yaw=0.0)
returns a dict:
  ok, phase

Rules
Return exactly one Python program in a python code block.
Use only the API, the standard library and NumPy.
Do not open network connections, start processes, or write files.
Print useful diagnostics to stdout.
The program must finish in under 30 seconds.
"""


PUSH_MINIMAL_PROMPT = """\
You write one Python program per episode for a robot arm. The task is to push a
4 cm block to a target on a table.

The plant publishes the block, the target and the tool in robot.scene():
  block_position_m, target_m, tool_position_m, time_s, block_velocity_m_s
The block is at z = 0.02 and the target is 6 cm away in +y. The success
tolerance is 1.5 cm.

The block mass is hidden. The plant chooses a light block or a heavy block and
does not put the mass in robot.scene(). The push behaves differently on the two
masses.

API
from rua_teacher import Robot

with Robot() as robot:
    scene = robot.scene()
    state = robot.state()
    reach = robot.preview([0.2, -0.06, 0.03], approach=None)
    result = robot.move([0.2, -0.06, 0.03], at_seconds=0.0, speed=1.0)

robot.scene() returns a dict:
  block_position_m, target_m, tool_position_m, time_s, block_velocity_m_s,
  start_block_m
robot.state() returns a dict:
  mode, joints, gripper_opening, tool
robot.preview(position, approach=None, jaw_yaw=0.0) returns a dict:
  ok, within_tolerance, reason, position, quaternion, joints
robot.move(position, at_seconds=0.0, speed=1.0, approach=None, jaw_yaw=0.0)
returns a dict:
  ok, phase

Rules
Return exactly one Python program in a python code block.
Use only the API, the standard library and NumPy.
Do not open network connections, start processes, or write files.
Print useful diagnostics to stdout.
The program must finish in under 30 seconds.
"""


def user_prompt(
    attempt: int, history: list[dict[str, Any]], task: str = "pendulum"
) -> str:
    lines = [f"Attempt {attempt}. Write the next program."]
    if not history:
        lines.append("There are no previous attempts.")
        return "\n".join(lines)
    lines.append("Previous attempts:")
    for item in history:
        result = item["result"]
        lines.append(
            f"- attempt {item['attempt']}: "
            f"{result.get('success_count')}/{result.get('episodes')} episodes "
            f"succeeded, mean_distance_m={result.get('mean_distance_m')}"
        )
        for episode in result.get("results", []):
            if task == "push":
                lines.append(
                    f"  {episode['name']}: success={episode['success']}, "
                    f"target_distance_m={episode.get('target_distance_m')}"
                )
            else:
                lines.append(
                    f"  {episode['name']}: success={episode['success']}, "
                    f"min_contact_distance_m={episode.get('min_contact_distance_m')}"
                )
        lines.append("  program:")
        lines.append("  ```python")
        lines.extend(f"  {line}" for line in item["program"].splitlines())
        lines.append("  ```")
        log = result.get("program_log")
        if log:
            lines.append("  program log:")
            lines.append("  ```")
            lines.extend(f"  {line}" for line in log.splitlines()[-60:])
            lines.append("  ```")
    if task == "push":
        lines.append(
            "Make one program that works on all three episodes. Read the block "
            "and target from robot.scene(). Adjust the approach, the push "
            "distance and the speed. Return one complete program."
        )
    else:
        lines.append(
            "Make one program that works on all three episodes. Improve the target "
            "and the timing. Read the window from the ball state. If a move failed, "
            "read the log and try another point in the band, another approach, or a "
            "pre-position move. Return one complete program."
        )
    return "\n".join(lines)
