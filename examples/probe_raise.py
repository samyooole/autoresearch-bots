"""Preview raised +y targets in the pendulum window."""

import math

from rua_teacher import Robot

PIVOT_Z = 0.38
LENGTH = 0.2

with Robot() as robot:
    for y in (0.04, 0.05, 0.06, 0.065):
        path_z = PIVOT_Z - math.sqrt(LENGTH**2 - y**2)
        for offset in (0.0, 0.002, 0.004, 0.006):
            z = path_z + offset
            result = robot.preview([0.2, y, z], approach=[0.0, 1.0, 0.0])
            print(
                f"y={y:.3f} z={z:.4f} +y within={result.get('within_tolerance')} "
                f"reason={result.get('reason')}"
            )
