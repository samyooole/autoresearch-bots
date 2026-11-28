"""Find the red ball in one JPEG and project it onto the pendulum plane."""

from __future__ import annotations

import io
import math
from typing import Any

import numpy as np
from PIL import Image


def _largest_component(mask: np.ndarray) -> tuple[float, float, int] | None:
    """Centroid and size of the largest 4-connected true region."""

    visited = np.zeros_like(mask, dtype=bool)
    best: list[tuple[int, int]] = []
    height, width = mask.shape
    for start_y in range(height):
        row = mask[start_y]
        for start_x in range(width):
            if not row[start_x] or visited[start_y, start_x]:
                continue
            stack = [(start_y, start_x)]
            visited[start_y, start_x] = True
            component: list[tuple[int, int]] = []
            while stack:
                y, x = stack.pop()
                component.append((y, x))
                for next_y, next_x in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if (
                        0 <= next_y < height
                        and 0 <= next_x < width
                        and mask[next_y, next_x]
                        and not visited[next_y, next_x]
                    ):
                        visited[next_y, next_x] = True
                        stack.append((next_y, next_x))
            if len(component) > len(best):
                best = component
    if not best:
        return None
    ys = [point[0] for point in best]
    xs = [point[1] for point in best]
    return float(sum(xs) / len(xs)), float(sum(ys) / len(ys)), len(best)


def detect_red_ball(jpeg: bytes) -> tuple[float, float, int] | None:
    """Return the ball's pixel centroid and area, or None."""

    image = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"), dtype=np.int16)
    red, green, blue = image[:, :, 0], image[:, :, 1], image[:, :, 2]
    mask = (red > 80) & (red > 1.5 * green) & (red > 1.5 * blue)
    component = _largest_component(mask)
    if component is None or component[2] < 30:
        return None
    return component


def _rotation(quaternion_wxyz: list[float]) -> np.ndarray:
    w, x, y, z = quaternion_wxyz
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def pixel_ray(
    u: float, v: float, calibration: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """The camera position and a world-space ray through one pixel."""

    position = np.asarray(calibration["position_m"], dtype=float)
    rotation = _rotation(calibration["quaternion_wxyz"])
    height = float(calibration["height"])
    width = float(calibration["width"])
    fovy = math.radians(float(calibration["fovy_degrees"]))
    focal = height / (2 * math.tan(fovy / 2))
    center_x = width / 2
    center_y = height / 2
    camera_ray = np.array(
        [(u - center_x) / focal, -(v - center_y) / focal, -1.0], dtype=float
    )
    return position, rotation @ camera_ray


def pixel_to_world(
    u: float, v: float, calibration: dict[str, Any]
) -> tuple[float, float, float]:
    """Intersect a pixel ray with the pendant plane x = plane_x_m."""

    position, direction = pixel_ray(u, v, calibration)
    plane_x = float(calibration["plane_x_m"])
    if abs(direction[0]) < 1e-9:
        raise ValueError("the pixel ray is parallel to the pendulum plane")
    distance = (plane_x - position[0]) / direction[0]
    point = position + distance * direction
    return float(point[0]), float(point[1]), float(point[2])


def project_point(
    point: tuple[float, float, float], calibration: dict[str, Any]
) -> tuple[float, float]:
    """Project a world point to a pixel. Used by tests and diagnostics."""

    position = np.asarray(calibration["position_m"], dtype=float)
    rotation = _rotation(calibration["quaternion_wxyz"])
    camera_point = rotation.T @ (np.asarray(point, dtype=float) - position)
    height = float(calibration["height"])
    width = float(calibration["width"])
    fovy = math.radians(float(calibration["fovy_degrees"]))
    focal = height / (2 * math.tan(fovy / 2))
    u = width / 2 + focal * (camera_point[0] / -camera_point[2])
    v = height / 2 - focal * (camera_point[1] / -camera_point[2])
    return float(u), float(v)
