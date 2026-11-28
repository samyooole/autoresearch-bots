"""Run the trained student on one episode."""

from __future__ import annotations

import os
from pathlib import Path

import joblib

from autoresearch_bots.student.features import observation_features
from rua_teacher import Robot

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "artifacts/student/student.joblib"

model_path = Path(os.environ.get("AUTORESEARCH_STUDENT_MODEL", DEFAULT_MODEL))
bundle = joblib.load(model_path)

with Robot() as robot:
    task = robot.task()
    estimate = robot.estimate()
    state = robot.state()
    features = observation_features(estimate, state, task)
    predicted = bundle["model"].predict(bundle["scaler"].transform([features]))
    if "label_scaler" in bundle:
        in_plane = bundle["label_scaler"].inverse_transform(predicted)[0]
    else:
        in_plane = predicted[0]
    pivot = task["pendulum_pivot_m"]
    target = [float(pivot[0]), float(in_plane[0]), float(in_plane[1])]
    print("estimate", estimate)
    print("target", target)
    result = robot.move([float(value) for value in target], at_seconds=0.0, speed=1.0)
    print("move result", result)
