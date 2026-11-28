"""DeepSeek program for the positive pendulum side.

The fixed hand-written target fails on this side. This program searches
candidate window points, approach directions and jaw yaw until a move
completes. It comes from attempt 1 of the 2026-11-28 run.
"""

import math
from rua_teacher import Robot

with Robot() as robot:
    task = robot.task()
    estimate = robot.estimate()
    state = robot.state()

    print("task:", task)
    print("estimate:", estimate)
    print("state:", state)
    robot.record()

    pivot = task["pendulum_pivot_m"]
    length = float(task["pendulum_length_m"])

    pos = estimate.get("position")
    if pos is None:
        side = 1.0
    else:
        side = 1.0 if pos[1] > pivot[1] else -1.0
    print("side:", side)

    window = task.get("window")
    if window and "y_min" in window and "y_max" in window:
        x = float(window.get("x", pivot[0]))
        y_min = float(window["y_min"])
        y_max = float(window["y_max"])
        if y_min > y_max:
            y_min, y_max = y_max, y_min
    else:
        x = float(pivot[0])
        if side > 0:
            y_min = pivot[1]
            y_max = pivot[1] + 0.025
        else:
            y_min = pivot[1] - 0.025
            y_max = pivot[1]

    print("y range:", y_min, y_max)

    def make_target(y):
        dy = y - pivot[1]
        z = pivot[2] - math.sqrt(max(0.0, length * length - dy * dy))
        return [float(x), float(y), float(z)]

    # Candidate y positions inside the 2.5 cm band, starting with the most reachable.
    y_candidates = []
    for off in (0.024, 0.018, 0.012, 0.005, 0.022, 0.015):
        y = pivot[1] + side * off
        y = min(max(y, y_min), y_max)
        if all(abs(y - yy) > 1e-4 for yy in y_candidates):
            y_candidates.append(y)

    mid = 0.5 * (y_min + y_max)
    if all(abs(mid - yy) > 1e-4 for yy in y_candidates):
        y_candidates.append(mid)

    print("y candidates:", y_candidates)

    # Each entry is (y, approach_kind, jaw_yaw)
    configs = []
    for y in y_candidates[:2]:
        configs.append((y, "none", 0.0))
        configs.append((y, "opp", 0.0))
        configs.append((y, "none", math.pi / 2.0))
    for y in y_candidates[2:4]:
        configs.append((y, "none", 0.0))
        configs.append((y, "opp", 0.0))

    max_moves = 5
    move_count = 0
    success = False

    for y, kind, jaw_yaw in configs:
        if move_count >= max_moves:
            break

        target = make_target(y)

        if kind == "none":
            approach = None
        elif kind == "opp":
            approach = [target[0], target[1] - side * 0.06, target[2]]
        elif kind == "above":
            approach = [target[0], target[1], target[2] + 0.06]
        elif kind == "xplus":
            approach = [target[0] + 0.06, target[1], target[2]]
        elif kind == "xminus":
            approach = [target[0] - 0.06, target[1], target[2]]
        else:
            approach = None

        print("Attempt", move_count + 1, "target:", target,
              "approach:", approach, "jaw_yaw:", jaw_yaw)

        try:
            pv = robot.preview(target, approach=approach, jaw_yaw=jaw_yaw)
        except Exception as exc:
            print("preview exception:", exc)
            continue

        print("preview:", pv)
        if not (pv.get("ok") and pv.get("within_tolerance")):
            print("preview not within tolerance, skipping")
            continue

        try:
            robot.mark_target(target)
            res = robot.move(target, at_seconds=0.0, speed=1.0,
                             approach=approach, jaw_yaw=jaw_yaw)
        except Exception as exc:
            print("move exception:", exc)
            move_count += 1
            continue

        print("move result:", res)
        move_count += 1

        if res.get("ok"):
            success = True
            print("Move succeeded")
            break

    if not success and move_count < max_moves:
        # Fallback: pre-position above the first target, then move down.
        y = y_candidates[0]
        target = make_target(y)
        pre = [target[0], target[1], target[2] + 0.06]

        print("Fallback pre-position:", pre)
        try:
            pv_pre = robot.preview(pre, approach=None, jaw_yaw=0.0)
            print("pre preview:", pv_pre)
            if pv_pre.get("ok") and pv_pre.get("within_tolerance"):
                robot.mark_target(pre)
                res_pre = robot.move(pre, at_seconds=0.0, speed=1.0,
                                     approach=None, jaw_yaw=0.0)
                print("pre move result:", res_pre)
                move_count += 1
        except Exception as exc:
            print("pre-position exception:", exc)

    if not success and move_count < max_moves:
        y = y_candidates[0]
        target = make_target(y)
        print("Fallback final target:", target)
        try:
            res = robot.move(target, at_seconds=0.0, speed=1.0,
                             approach=None, jaw_yaw=0.0)
            print("final move result:", res)
        except Exception as exc:
            print("final move exception:", exc)

    print("Finished. success:", success)
