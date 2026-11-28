"""Preview points on the pendulum swing plane. No motion."""

import math

from rua_teacher import Robot

PIVOT_Z = 0.38
LENGTH = 0.2

with Robot() as robot:
    for y in (0.0, 0.02, 0.04, 0.06, 0.08, -0.02, -0.04, -0.06):
        z = PIVOT_Z - math.sqrt(LENGTH**2 - y**2)
        result = robot.preview([0.2, y, z])
        print(f"y={y:+.2f} z={z:.3f} ok={result.get('ok')} "
              f"within={result.get('within_tolerance')} reason={result.get('reason')}")
