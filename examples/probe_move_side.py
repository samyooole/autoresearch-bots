"""Move to the positive side target and print the result."""
from rua_teacher import Robot
PIVOT_Z=0.38; L=0.2; y=0.045
z=PIVOT_Z-(L*L-y*y)**0.5
with Robot() as robot:
    print('preview', robot.preview([0.2,y,z]))
    print('move', robot.move([0.2,y,z], at_seconds=0.0, speed=1.0))
    print('state', robot.state())
