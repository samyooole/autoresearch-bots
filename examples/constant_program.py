"""Negative control: ignore the window and move to the old fixed point."""

from rua_teacher import Robot

with Robot() as robot:
    result = robot.move([0.2, 0.0, 0.08], at_seconds=0.0, speed=1.0)
    print("move", result)
