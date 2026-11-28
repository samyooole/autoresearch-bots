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
        tool = scene["tool_position_m"]
        error = math.hypot(block[0] - target[0], block[1] - target[1])
        print(f"step {step}: block={block} target={target} error={error:.4f}")
        if error <= 0.01:
            print("close enough")
            break
        direction = 1.0 if target[1] > block[1] else -1.0
        safe_z = block[2] + 0.08
        push_z = block[2] + 0.01
        behind_y = block[1] - direction * 0.05
        robot.move([tool[0], tool[1], safe_z], speed=0.8)
        robot.move([block[0], behind_y, safe_z], speed=1.0)
        robot.move([block[0], behind_y, push_z], speed=0.5)
        scene = robot.scene()
        features = push_features(scene)
        predicted = bundle["model"].predict(bundle["scaler"].transform([features]))
        push_y = float(
            bundle["label_scaler"].inverse_transform(
                predicted.reshape(-1, 1)
            )[0][0]
        )
        lower = min(block[1], target[1]) - 0.02
        upper = max(block[1], target[1]) + 0.02
        if not (lower <= push_y <= upper):
            push_y = target[1] + (0.005 if block[1] > target[1] else -0.005)
            print("guard fallback", push_y)
        pose = [float(block[0]), push_y, float(push_z)]
        print("push target", pose)
        print(robot.move(pose, at_seconds=0.0, speed=0.3))
