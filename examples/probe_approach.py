"""Preview the pendulum window with and without a fixed approach."""

import math

from rua_teacher import Robot

PIVOT_Z = 0.38
LENGTH = 0.2

with Robot() as robot:
    for y in (0.04, 0.05, 0.06, 0.07):
        z = PIVOT_Z - math.sqrt(LENGTH**2 - y**2)
        free = robot.preview([0.2, y, z])
        down = robot.preview([0.2, y, z], approach="down")
        forward = robot.preview([0.2, y, z], approach="forward")
        print(
            f"y={y:.2f} z={z:.3f} "
            f"free={free.get('within_tolerance')} "
            f"down={down.get('within_tolerance')} "
            f"forward={forward.get('within_tolerance')}"
        )
