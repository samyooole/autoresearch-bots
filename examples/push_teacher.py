"""Hand-written push teacher: approach, push through the block, retreat."""

from rua_teacher import Robot

with Robot() as robot:
    scene = robot.scene()
    block = scene["block_position_m"]
    target = scene["target_m"]
    print("block", block, "target", target)
    z = block[2] + 0.01
    approach = [block[0], block[1] - 0.06, z]
    push = [block[0], target[1] - 0.01, z]
    retreat = [block[0], target[1], z + 0.06]
    print("approach", robot.move(approach, speed=1.0))
    print("push", robot.move(push, speed=0.3))
    print("retreat", robot.move(retreat, speed=1.0))
