"""Native scikit-learn Extra Trees model and artifact metadata."""

from __future__ import annotations

from pathlib import Path

import joblib
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from .data import CLASS_NAMES
from .features import FEATURE_NAMES


def build_model(*, n_estimators: int = 200, n_jobs: int = -1, random_state: int = 42) -> Pipeline:
    return Pipeline([
        ("scaler", RobustScaler()),
        ("classifier", ExtraTreesClassifier(
            n_estimators=n_estimators,
            n_jobs=n_jobs,
            class_weight="balanced",
            random_state=random_state,
            min_samples_leaf=2,
            max_features="sqrt",
        )),
    ])


def save_artifact(path: str | Path, pipeline: Pipeline, *, split: dict, training_points: int) -> None:
    artifact = {
        "pipeline": pipeline,
        "class_names": list(CLASS_NAMES),
        "class_name_to_id": {name: i for i, name in enumerate(CLASS_NAMES)},
        "feature_names": list(FEATURE_NAMES),
        "feature_version": "cfst-geometric-v1",
        "training_points": int(training_points),
        "split": split,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path, compress=3)


def load_artifact(path: str | Path) -> dict:
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or "pipeline" not in artifact:
        raise ValueError(f"{path} is not a CFST pipeline artifact")
    return artifact

