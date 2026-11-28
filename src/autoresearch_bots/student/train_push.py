"""Train a closed-loop push policy from teacher decisions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from ..config import REPOSITORY_ROOT
from .push_features import FEATURE_NAMES, push_features


def _load_rows(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=REPOSITORY_ROOT / "artifacts" / "student" / "push_dataset.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPOSITORY_ROOT / "artifacts" / "student" / "push_student.joblib",
    )
    arguments = parser.parse_args()

    rows = _load_rows(arguments.dataset)
    if len(rows) < 8:
        raise SystemExit(f"need at least 8 decisions, found {len(rows)}")
    features = np.array(
        [push_features(row["observation"]["scene"]) for row in rows], dtype=float
    )
    labels = np.array(
        [
            [float(row["action"]["position"][1]), float(row["action"]["position"][2])]
            for row in rows
        ],
        dtype=float,
    )
    groups = np.array([row["episode"] for row in rows])
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0)
    train_index, test_index = next(splitter.split(features, labels, groups))
    train_x, test_x = features[train_index], features[test_index]
    train_y, test_y = labels[train_index], labels[test_index]
    scaler = StandardScaler().fit(train_x)
    label_scaler = StandardScaler().fit(train_y)
    model = MLPRegressor(
        hidden_layer_sizes=(32, 32),
        max_iter=5000,
        random_state=0,
        early_stopping=False,
        alpha=1e-3,
    )
    model.fit(scaler.transform(train_x), label_scaler.transform(train_y))
    predicted = label_scaler.inverse_transform(
        model.predict(scaler.transform(test_x))
    )
    mse = float(mean_squared_error(test_y, predicted))
    per_axis = np.sqrt(((test_y - predicted) ** 2).mean(axis=0))
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "scaler": scaler,
            "label_scaler": label_scaler,
            "feature_names": FEATURE_NAMES,
        },
        arguments.output,
    )
    metadata = {
        "rows": len(rows),
        "episodes": len(set(groups)),
        "train_rows": len(train_x),
        "test_rows": len(test_x),
        "test_rmse_m": mse**0.5,
        "per_axis_rmse_m": per_axis.tolist(),
        "label_names": ["target_y", "target_z"],
        "feature_names": list(FEATURE_NAMES),
    }
    (arguments.output.parent / "push_metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
