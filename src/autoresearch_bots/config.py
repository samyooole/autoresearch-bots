"""Shared paths and defaults for the interception spike."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PACKAGE_ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = PACKAGE_ROOT.parents[1]
ENVIRONMENT_STATIC_XML = PACKAGE_ROOT / "sim" / "environment.xml"
ENVIRONMENT_PENDULUM_XML = PACKAGE_ROOT / "sim" / "environment_pendulum.xml"
ENVIRONMENT_PUSH_XML = PACKAGE_ROOT / "sim" / "environment_push.xml"

# The RUA checkout supplies the SO-101 assets and the pinned MuJoCo model.
RUA_ROOT = Path(os.environ.get("RUA_ROOT", REPOSITORY_ROOT.parent / "rua")).resolve()

# The ball radius keeps the center above the station's surface guard.
BALL_RADIUS_M = 0.03
BALL_START_M = (0.2, 0.0, BALL_RADIUS_M)
BALL_VELOCITY_M_S = (0.0, 0.0, 0.0)

EPISODE_SECONDS = 10.0
PENDULUM_RELEASE_DELAY_S = 3.0
PENDULUM_RELEASE_ANGLE_RADIANS = -0.5
PENDULUM_INTERCEPT_M = (0.2, 0.0, 0.18)
PENDULUM_LENGTH_M = 0.2
PUSH_TARGET_M = (0.2, 0.06, 0.02)
PUSH_TOLERANCE_M = 0.015
PUSH_DURATION_S = 40.0
CONTACT_TOLERANCE_M = 0.005
STATE_WRITE_HZ = 50.0

BALL_STATE_FILE = "ball_state.json"
EPISODE_FILE = "episode.json"
CAMERA_CALIBRATION_FILE = "camera_calibration.json"


def load_environment() -> None:
    """Load this repository's .env, then the RUA checkout's .env as a fallback.

    Existing environment variables win. The second file is only a convenience
    for a checkout that already stores the DeepSeek key.
    """

    load_dotenv(REPOSITORY_ROOT / ".env", override=False)
    load_dotenv(RUA_ROOT / ".env", override=False)


def deepseek_api_key() -> str:
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "DEEPSEEK_API_KEY is not set. Copy .env.example to .env and add the key, "
            "or set the variable in your shell."
        )
    return key


def deepseek_base_url() -> str:
    return os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")


def deepseek_model_id() -> str:
    return os.environ.get("DEEPSEEK_MODEL_ID", "deepseek-flash")
