"""Preview the two side windows."""
from rua_teacher import Robot
PIVOT_Z=0.38; L=0.2
with Robot() as robot:
    for sign in (1.0,-1.0):
        y=sign*0.045
        z=PIVOT_Z-(L*L-y*y)**0.5
        r=robot.preview([0.2,y,z])
        print('target', [0.2,y,z], 'within', r.get('within_tolerance'), 'reason', r.get('reason'), 'pose', r.get('position'))
