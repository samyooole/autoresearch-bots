"""Preview approach directions at the pendulum window."""

import math

from rua_teacher import Robot

PIVOT_Z = 0.38
LENGTH = 0.2
Y = 0.064
Z = PIVOT_Z - math.sqrt(LENGTH**2 - Y**2)

DIRECTIONS = {
    "free": None,
    "down": "down",
    "forward": "forward",
    "+y": [0.0, 1.0, 0.0],
    "-y": [0.0, -1.0, 0.0],
    "+x": [1.0, 0.0, 0.0],
    "-x": [-1.0, 0.0, 0.0],
    "+z": [0.0, 0.0, 1.0],
    "-z": [0.0, 0.0, -1.0],
}

with Robot() as robot:
    for name, direction in DIRECTIONS.items():
        result = robot.preview([0.2, Y, Z], approach=direction)
        print(
            f"{name:8} ok={result.get('ok')} "
            f"within={result.get('within_tolerance')} reason={result.get('reason')}"
        )
