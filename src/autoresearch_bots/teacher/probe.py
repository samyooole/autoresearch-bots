"""Probe the station's reachable workspace with previews only.

No motion and no lease is needed to preview. Use this to pick a ball position
that the arm can actually reach before running an episode.
"""

from __future__ import annotations

import argparse
import asyncio

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import (
    PreviewRefused,
    ProjectedPoseOutcome,
    UnavailableProjection,
)
from hebbian_rua.client.station_client import WorldPositionMeters


async def run(xs: list[float], zs: list[float], y: float) -> None:
    async with StationClient() as station:
        arm = station.arm(await station.resolve_arm_name(None))
        async with station.holding_lease("reach probe"):
            for z in zs:
                row = []
                for x in xs:
                    preview = await arm.preview_pose(WorldPositionMeters([x, y, z]))
                    if isinstance(preview, PreviewRefused):
                        row.append("R")
                    elif isinstance(preview.outcome, UnavailableProjection):
                        row.append("U")
                    elif isinstance(preview.outcome, ProjectedPoseOutcome):
                        row.append("." if preview.outcome.within_tolerance else "a")
                    else:
                        row.append("?")
                print(f"z={z:0.2f} " + " ".join(row))
            print("x: " + " ".join(f"{x:0.2f}" for x in xs))
            print(". exact  a approximate  R refused  U unavailable")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--y", type=float, default=0.0)
    arguments = parser.parse_args()
    xs = [0.08 + 0.02 * index for index in range(12)]
    zs = [0.02 + 0.02 * index for index in range(12)]
    asyncio.run(run(xs, zs, arguments.y))


if __name__ == "__main__":
    main()
