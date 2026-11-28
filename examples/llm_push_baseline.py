"""DeepSeek program for the push task.

It lifts, approaches, pushes, checks the block error, and pushes back when it
overshoots. Saved from attempt 1 of the 2026-11-28 push run.

"""

from rua_teacher import Robot


def vec(d, key):
    return [float(v) for v in d[key]]


def lift_tool(robot, safe_z):
    """Lift straight up at the current tool x,y before moving horizontally."""
    scene = robot.scene()
    tool = vec(scene, "tool_position_m")
    try:
        robot.move([tool[0], tool[1], safe_z], speed=0.8)
    except Exception as e:
        print("lift error:", e)


def push_toward(robot, block, target):
    """Push the block toward target along +y or -y using lift-move-lower-push."""
    bx, by, bz = block
    ty = target[1]
    safe_z = bz + 0.08   # well above the 4 cm block
    push_z = bz + 0.01

    # 1) Lift straight up so we never drag across the block.
    lift_tool(robot, safe_z)

    if by < ty:
        # Push in +y: get behind the block, lower, push.
        behind_y = by - 0.05
        print(f"push +y: behind={behind_y:.3f} -> {ty - 0.005:.3f}")
        try:
            robot.move([bx, behind_y, safe_z], speed=1.0)
            robot.move([bx, behind_y, push_z], speed=0.5)
            r = robot.move([bx, ty - 0.005, push_z], speed=0.3)
            print("  push result:", r)
        except Exception as e:
            print("  push exception:", e)
    else:
        # Push in -y: approach from +y side, lower, push.
        front_y = by + 0.05
        print(f"push -y: front={front_y:.3f} -> {ty + 0.005:.3f}")
        try:
            robot.move([bx, front_y, safe_z], speed=1.0)
            robot.move([bx, front_y, push_z], speed=0.5)
            r = robot.move([bx, ty + 0.005, push_z], speed=0.3)
            print("  push result:", r)
        except Exception as e:
            print("  push exception:", e)


with Robot() as robot:
    scene = robot.scene()
    block = vec(scene, "block_position_m")
    target = vec(scene, "target_m")
    print("initial block:", block)
    print("target:", target)
    print("initial tool:", vec(scene, "tool_position_m"))

    for i in range(5):
        scene = robot.scene()
        block = vec(scene, "block_position_m")
        target = vec(scene, "target_m")
        err_y = block[1] - target[1]
        print(f"\niter {i}: block={block} target={target} err_y={err_y:.4f}")

        if abs(err_y) <= 0.010:
            print("within safe tolerance; stopping pushes.")
            break

        # Re-check whether we need a push at all.
        push_toward(robot, block, target)

    # Final retreat upward.
    scene = robot.scene()
    block = vec(scene, "block_position_m")
    target = vec(scene, "target_m")
    retreat = [block[0], block[1], block[2] + 0.10]
    print("\nretreat to:", retreat)
    try:
        r = robot.move(retreat, speed=1.0)
        print("retreat result:", r)
    except Exception as e:
        print("retreat exception:", e)

    scene = robot.scene()
    block = vec(scene, "block_position_m")
    target = vec(scene, "target_m")
    print("\nDONE. block:", block, "target:", target,
          "err:", [block[k] - target[k] for k in range(3)])
