"""DeepSeek push teacher from the three-episode loop.

Attempt 1 passed all three episodes at a 0.26 cm mean distance.

"""

from rua_teacher import Robot
import math

with Robot() as robot:
    scene = robot.scene()
    print("Initial scene:", scene)

    bx, by, bz = scene["block_position_m"]
    tx, ty, tz = scene["target_m"]

    # Move high behind the block first to avoid knocking it during transit.
    safe_y = by - 0.06
    safe_z = max(bz + 0.08, 0.08)
    print("Safe transit:", [bx, safe_y, safe_z])
    print("Safe result:", robot.move([bx, safe_y, safe_z], at_seconds=0.0, speed=1.0))

    # Approach behind the block at pushing height.
    approach_y = by - 0.06
    approach_z = bz + 0.01
    print("Approach:", [bx, approach_y, approach_z])
    print("Approach result:", robot.move([bx, approach_y, approach_z], at_seconds=0.0, speed=1.0))

    # Empirically, with this pusher geometry, the block ends up roughly
    # 2.25 cm ahead of the commanded tool y-position.  Aim a little short of
    # the target first, then correct if the block resists or undershoots.
    offset_guess = 0.025
    first_push_y = ty - offset_guess
    if first_push_y < by + 0.010:
        first_push_y = by + 0.025

    last_push_y = None

    for attempt in range(4):
        scene = robot.scene()
        bx, by, bz = scene["block_position_m"]
        tx, ty, tz = scene["target_m"]

        err = math.hypot(bx - tx, by - ty)
        print(
            f"Attempt {attempt}: block=({bx:.4f}, {by:.4f}, {bz:.4f}) "
            f"target=({tx:.4f}, {ty:.4f}, {tz:.4f}) err={err:.4f}"
        )

        if err < 0.006:
            print("Block is close enough; stopping pushes.")
            break

        if by > ty + 0.010:
            print("Overshoot detected; stopping pushes.")
            break

        if last_push_y is None:
            cmd_y = first_push_y
        else:
            if by < ty - 0.004:
                shortfall = ty - by
                cmd_y = last_push_y + shortfall * 0.95
            else:
                print("Block is near target in y; no further push needed.")
                break

        # Keep the final commanded push from going too far beyond the target.
        cmd_y = min(cmd_y, ty - 0.010)

        cmd_x = bx
        cmd_z = bz + 0.01
        speed = 0.30 if attempt == 0 else 0.22

        print("Push target:", [cmd_x, cmd_y, cmd_z], "speed:", speed)
        result = robot.move([cmd_x, cmd_y, cmd_z], at_seconds=0.0, speed=speed)
        print("Push result:", result)
        last_push_y = cmd_y

        scene_after = robot.scene()
        bx2, by2, bz2 = scene_after["block_position_m"]
        err_after = math.hypot(bx2 - tx, by2 - ty)
        print(
            f"After push: block=({bx2:.4f}, {by2:.4f}, {bz2:.4f}) "
            f"err={err_after:.4f}"
        )

        if err_after < 0.006:
            print("Block is close enough after push.")
            break
        if by2 > ty + 0.010:
            print("Overshoot after push; stopping.")
            break

    # Retreat upward from the current tool position.
    scene = robot.scene()
    tool = scene["tool_position_m"]
    retreat = [tool[0], tool[1], tool[2] + 0.05]
    print("Retreat:", retreat)
    print("Retreat result:", robot.move(retreat, at_seconds=0.0, speed=1.0))

    print("Finished pushing episode.")
