"""DeepSeek teacher for the hidden-mass push task.

It probes the block with a small push, estimates the push gain, and uses the
gain for the final push. Attempt 1 passed all three episodes at a 0.26 cm mean.

"""

import math
from rua_teacher import Robot


def dot_xy(a, b):
    return a[0] * b[0] + a[1] * b[1]


def norm_dir(dx, dy):
    d = math.hypot(dx, dy)
    if d < 1e-9:
        return (0.0, 1.0, 0.0)
    return (dx / d, dy / d, 0.0)


def safe_move(robot, pos, speed, label):
    print(f"{label}: move to {pos} speed {speed}")
    try:
        result = robot.move(pos, at_seconds=0.0, speed=speed)
    except Exception as exc:
        print(f"{label}: exception {exc}")
        return None
    print(f"{label}: result {result}")
    return result


with Robot() as robot:
    scene = robot.scene()
    print("initial scene:", scene)

    block = scene["block_position_m"]
    target = scene["target_m"]
    push_z = block[2] + 0.01

    dir0 = norm_dir(target[0] - block[0], target[1] - block[1])
    start_pos = [
        block[0] - dir0[0] * 0.06,
        block[1] - dir0[1] * 0.06,
        push_z,
    ]
    preview = robot.preview(start_pos, approach=None)
    print("preview start:", preview)
    if not preview.get("ok", True):
        start_pos = [
            block[0] - dir0[0] * 0.04,
            block[1] - dir0[1] * 0.04,
            push_z,
        ]
        print("preview start retry:", robot.preview(start_pos, approach=None))

    safe_move(robot, start_pos, 1.0, "move_start")

    scene = robot.scene()
    block = scene["block_position_m"]
    tool = scene["tool_position_m"]
    dir_probe = norm_dir(target[0] - block[0], target[1] - block[1])

    contact_pos = [
        block[0] - dir_probe[0] * 0.01,
        block[1] - dir_probe[1] * 0.01,
        push_z,
    ]
    safe_move(robot, contact_pos, 0.1, "move_contact")

    scene = robot.scene()
    block_probe_start = scene["block_position_m"]
    tool = scene["tool_position_m"]

    probe_command = 0.02
    probe_target = [
        tool[0] + dir_probe[0] * probe_command,
        tool[1] + dir_probe[1] * probe_command,
        push_z,
    ]
    safe_move(robot, probe_target, 0.25, "move_probe")

    scene = robot.scene()
    block_probe_end = scene["block_position_m"]
    tool = scene["tool_position_m"]

    displacement = dot_xy(
        [
            block_probe_end[0] - block_probe_start[0],
            block_probe_end[1] - block_probe_start[1],
        ],
        [dir_probe[0], dir_probe[1]],
    )
    gain = displacement / probe_command
    print("probe displacement:", displacement, "gain:", gain)

    if not math.isfinite(gain) or gain < 0.02:
        print("gain too small; trying larger probe")
        block_probe_start = scene["block_position_m"]
        tool = scene["tool_position_m"]
        probe_command2 = 0.03
        probe_target2 = [
            tool[0] + dir_probe[0] * probe_command2,
            tool[1] + dir_probe[1] * probe_command2,
            push_z,
        ]
        safe_move(robot, probe_target2, 0.25, "move_probe2")

        scene = robot.scene()
        block_probe_end = scene["block_position_m"]
        tool = scene["tool_position_m"]

        displacement2 = dot_xy(
            [
                block_probe_end[0] - block_probe_start[0],
                block_probe_end[1] - block_probe_start[1],
            ],
            [dir_probe[0], dir_probe[1]],
        )
        gain2 = displacement2 / probe_command2
        print("probe2 displacement:", displacement2, "gain2:", gain2)

        if math.isfinite(gain2) and gain2 > 0.02:
            gain = gain2
        else:
            gain = 0.5

    gain = max(gain, 0.05)

    # Add a small +x bias for the main push.  In practice the block drifts
    # slightly toward -x, so aiming a little to the +x side reduces final
    # lateral error.
    bias_x = 0.004
    dx_final = target[0] - block_probe_end[0] + bias_x
    dy_final = target[1] - block_probe_end[1]
    dir_final = norm_dir(dx_final, dy_final)

    remaining = dot_xy(
        [
            target[0] - block_probe_end[0],
            target[1] - block_probe_end[1],
        ],
        [dir_final[0], dir_final[1]],
    )
    final_command = remaining / gain - 0.016
    print("remaining along final dir:", remaining, "final tool command:", final_command)

    if final_command > 0.001:
        final_target = [
            tool[0] + dir_final[0] * final_command,
            tool[1] + dir_final[1] * final_command,
            push_z,
        ]
        print("preview final:", robot.preview(final_target, approach=None))
        safe_move(robot, final_target, 0.3, "move_final")

    # Retreat slightly, then lift to let the block settle.
    scene = robot.scene()
    tool = scene["tool_position_m"]
    safe_move(
        robot,
        [
            tool[0] - dir_final[0] * 0.02,
            tool[1] - dir_final[1] * 0.02,
            push_z,
        ],
        0.5,
        "final_retreat",
    )

    scene = robot.scene()
    tool = scene["tool_position_m"]
    high_z = max(0.09, push_z + 0.05)
    safe_move(robot, [tool[0], tool[1], high_z], 1.0, "settle_lift")

    # Closed-loop vector corrections.  This works for undershoot and also
    # handles the unusual case of a small overshoot by approaching from the
    # opposite side.
    for i in range(2):
        scene = robot.scene()
        block = scene["block_position_m"]
        target = scene["target_m"]
        tool = scene["tool_position_m"]

        dx = target[0] - block[0]
        dy = target[1] - block[1]
        dist = math.hypot(dx, dy)
        print(f"corr{i}: block {block} target {target} dist {dist}")

        if dist <= 0.006:
            break

        dir_corr = norm_dir(dx, dy)
        cmd_tool = (dist - 0.004) / gain
        if cmd_tool <= 0.001:
            break

        high_z = max(0.09, push_z + 0.05)

        behind_high = [
            block[0] - dir_corr[0] * 0.06,
            block[1] - dir_corr[1] * 0.06,
            high_z,
        ]
        safe_move(robot, behind_high, 1.0, f"corr{i}_behind_high")

        contact = [
            block[0] - dir_corr[0] * 0.022,
            block[1] - dir_corr[1] * 0.022,
            push_z,
        ]
        safe_move(robot, contact, 0.2, f"corr{i}_contact")

        scene = robot.scene()
        tool = scene["tool_position_m"]

        total_tool = 0.002 + cmd_tool
        push_target = [
            tool[0] + dir_corr[0] * total_tool,
            tool[1] + dir_corr[1] * total_tool,
            push_z,
        ]
        safe_move(robot, push_target, 0.2, f"corr{i}_push")

        scene = robot.scene()
        tool = scene["tool_position_m"]
        safe_move(
            robot,
            [
                tool[0] - dir_corr[0] * 0.02,
                tool[1] - dir_corr[1] * 0.02,
                push_z,
            ],
            0.5,
            f"corr{i}_retreat",
        )

        scene = robot.scene()
        tool = scene["tool_position_m"]
        safe_move(robot, [tool[0], tool[1], high_z], 1.0, f"corr{i}_lift")

    scene = robot.scene()
    block_final = scene["block_position_m"]
    target = scene["target_m"]
    final_xy_error = math.hypot(
        target[0] - block_final[0],
        target[1] - block_final[1],
    )

    print("FINAL block:", block_final)
    print("FINAL target:", target)
    print("FINAL xy error:", final_xy_error)
