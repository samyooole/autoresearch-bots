from __future__ import annotations

import io

import pytest
from PIL import Image, ImageDraw

from autoresearch_bots.perception.ball import (
    detect_red_ball,
    pixel_to_world,
    project_point,
)

CALIBRATION = {
    "position_m": [0.0, -0.55, 0.55],
    "quaternion_wxyz": [
        0.862610316359824,
        0.47518433799474386,
        -0.08371558964672406,
        -0.1519703493586921,
    ],
    "fovy_degrees": 45.0,
    "width": 640,
    "height": 480,
    "plane_x_m": 0.2,
}


def test_pixel_world_round_trip() -> None:
    point = (0.2, -0.05, 0.19)
    u, v = project_point(point, CALIBRATION)
    back = pixel_to_world(u, v, CALIBRATION)
    assert back == pytest.approx(point, abs=1e-9)


def test_detect_red_ball_finds_largest_blob() -> None:
    image = Image.new("RGB", (640, 480), (20, 30, 40))
    draw = ImageDraw.Draw(image)
    draw.ellipse((300, 220, 340, 260), fill=(220, 50, 40))
    draw.ellipse((100, 100, 110, 110), fill=(200, 40, 30))
    encoded = io.BytesIO()
    image.save(encoded, format="JPEG", quality=95)
    detected = detect_red_ball(encoded.getvalue())
    assert detected is not None
    u, v, pixels = detected
    assert u == pytest.approx(320, abs=2)
    assert v == pytest.approx(240, abs=2)
    assert pixels > 500
