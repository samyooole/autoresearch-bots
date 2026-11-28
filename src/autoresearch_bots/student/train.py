"""Train a small MLP to predict the contact pose from one observation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from ..config import REPOSITORY_ROOT
from .features import FEATURE_NAMES, observation_features


def _load_rows(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=REPOSITORY_ROOT / "artifacts" / "student" / "dataset.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPOSITORY_ROOT / "artifacts" / "student" / "student.joblib",
    )
    arguments = parser.parse_args()

    rows = _load_rows(arguments.dataset)
    usable = [
        row
        for row in rows
        if row.get("success")
        and row.get("label") is not None
        and row.get("observation") is not None
    ]
    if len(usable) < 4:
        raise SystemExit(
            f"need at least 4 successful rows, found {len(usable)} of {len(rows)}"
        )

    features = np.array(
        [
            observation_features(
                row["observation"]["estimate"],
                row["observation"]["state"],
                row["observation"]["task"],
            )
            for row in usable
        ],
        dtype=float,
    )
    # The target x is the pendulum plane. Learn only the in-plane y and z.
    labels = np.array(
        [[float(row["label"][1]), float(row["label"][2])] for row in usable],
        dtype=float,
    )
    train_x, test_x, train_y, test_y = train_test_split(
        features, labels, test_size=0.25, random_state=0
    )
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
        "rows": len(usable),
        "train_rows": len(train_x),
        "test_rows": len(test_x),
        "test_mse_m2": mse,
        "test_rmse_m": mse**0.5,
        "per_axis_rmse_m": per_axis.tolist(),
        "label_names": ["target_y", "target_z"],
        "feature_names": list(FEATURE_NAMES),
    }
    (arguments.output.parent / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
