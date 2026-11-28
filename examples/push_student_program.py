"""Run the closed-loop push student."""

from __future__ import annotations

import math
import os
from pathlib import Path

import joblib

from autoresearch_bots.student.push_features import push_features
from rua_teacher import Robot

DEFAULT_MODEL = (
    Path(__file__).resolve().parents[1] / "artifacts/student/push_student.joblib"
)
bundle = joblib.load(Path(os.environ.get("AUTORESEARCH_PUSH_MODEL", DEFAULT_MODEL)))

with Robot() as robot:
    for step in range(8):
        scene = robot.scene()
        block = scene["block_position_m"]
        target = scene["target_m"]
        error = math.hypot(block[0] - target[0], block[1] - target[1])
        print(f"step {step}: block={block} target={target} error={error:.4f}")
        if error <= 0.01:
            print("close enough")
            break
        features = push_features(scene)
        predicted = bundle["model"].predict(bundle["scaler"].transform([features]))
        in_plane = bundle["label_scaler"].inverse_transform(predicted)[0]
        pose = [float(block[0]), float(in_plane[0]), float(in_plane[1])]
        print("push target", pose)
        print(robot.move(pose, at_seconds=0.0, speed=0.4))
