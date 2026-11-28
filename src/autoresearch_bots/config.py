"""Shared paths and defaults for the interception spike."""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = PACKAGE_ROOT.parents[1]
ENVIRONMENT_XML = PACKAGE_ROOT / "sim" / "environment.xml"

# The RUA checkout supplies the SO-101 assets and the pinned MuJoCo model.
RUA_ROOT = Path(os.environ.get("RUA_ROOT", REPOSITORY_ROOT.parent / "rua")).resolve()

# The ball radius keeps the center above the station's surface guard.
BALL_RADIUS_M = 0.03
BALL_START_M = (0.2, 0.0, BALL_RADIUS_M)
BALL_VELOCITY_M_S = (0.0, 0.0, 0.0)

EPISODE_SECONDS = 10.0
CONTACT_TOLERANCE_M = 0.005
STATE_WRITE_HZ = 50.0

BALL_STATE_FILE = "ball_state.json"
EPISODE_FILE = "episode.json"
