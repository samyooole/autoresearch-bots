"""Hand-written teacher program for the API smoke test."""

from rua_teacher import Robot

with Robot() as robot:
    ball = robot.ball()
    print("ball", ball)
    result = robot.move([0.2, 0.0, 0.08], at_seconds=0.0)
    print("move", result)
