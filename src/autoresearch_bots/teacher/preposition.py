"""Hand-written teacher: read the camera, choose the ball's side, and wait.

The ball is released on one side and swings down. The window is a 3 cm band on
that side. This teacher uses the same API and motion path as a model program.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from .api import Robot


def _parse_target(text: str) -> list[float]:
    values = [float(part) for part in text.split(",")]
    if len(values) != 3:
        raise argparse.ArgumentTypeError("expected x,y,z")
    return values


def run(
    *,
    target: list[float] | None,
    speed_radians_per_second: float,
) -> None:
    with Robot() as robot:
        task = robot.task()
        if target is None:
            estimate = robot.estimate()
            if not estimate.get("ok"):
                raise SystemExit(f"no ball in the camera: {estimate}")
            pivot = task["pendulum_pivot_m"]
            side = 1.0 if estimate["position"][1] > float(pivot[1]) else -1.0
            length = float(task["pendulum_length_m"])
            y = float(pivot[1]) + side * 0.0175
            z = float(pivot[2]) - math.sqrt(
                length**2 - (y - float(pivot[1])) ** 2
            )
            target = [float(pivot[0]), y, z]
        robot.record()
        robot.mark_target(target)
        print(f"pre-positioning at {target}")
        result = robot.move(
            target, at_seconds=0.0, speed=speed_radians_per_second
        )
        print(f"move result: {result}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-directory", type=Path, default=None)
    parser.add_argument("--target", type=_parse_target, default=None)
    parser.add_argument("--speed-radians-per-second", type=float, default=1.0)
    parser.add_argument("--wait-seconds", type=float, default=30.0)
    arguments = parser.parse_args()
    if arguments.episode_directory is not None:
        import os

        os.environ.setdefault(
            "AUTORESEARCH_EPISODE_DIR", str(arguments.episode_directory)
        )
    run(
        target=arguments.target,
        speed_radians_per_second=arguments.speed_radians_per_second,
    )


if __name__ == "__main__":
    main()
