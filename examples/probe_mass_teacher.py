"""Probe the hidden block mass, estimate the push gain, then push to the target."""

import math

from rua_teacher import Robot

PROBE_COMMAND = 0.02


def push_once(robot, block, target_y, speed):
    push_z = block[2] + 0.01
    behind_y = block[1] - 0.04
    robot.move([block[0], behind_y, push_z + 0.06], speed=1.0)
    robot.move([block[0], behind_y, push_z], speed=0.8)
    return robot.move([block[0], target_y, push_z], speed=speed)


with Robot() as robot:
    scene = robot.scene()
    block = scene["block_position_m"]
    target = scene["target_m"]
    start_y = block[1]
    print("start block", block, "target", target)

    push_once(robot, block, start_y + PROBE_COMMAND, speed=0.25)
    robot.move([block[0], block[1] - 0.06, block[2] + 0.08], speed=1.0)

    scene = robot.scene()
    block = scene["block_position_m"]
    measured = block[1] - start_y
    gain = measured / PROBE_COMMAND if PROBE_COMMAND else 1.0
    print("probe measured", measured, "gain", gain)

    desired = target[1] - block[1]
    command = desired / gain if abs(gain) > 0.05 else desired * 2.0
    command = max(command - 0.016, 0.005)
    print("final desired", desired, "command", command)
    push_once(robot, block, block[1] + command, speed=0.3)

    scene = robot.scene()
    block = scene["block_position_m"]
    print("final block", block)
    print("error", math.hypot(block[0] - target[0], block[1] - target[1]))
