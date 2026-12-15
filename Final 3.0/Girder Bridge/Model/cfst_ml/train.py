"""CLI training/evaluation entry point for the CFST bridge classifier."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from .data import CLASS_NAMES, load_point_cloud
from .features import FEATURE_NAMES, extract_features
from .metrics import save_report, segmentation_report
from .model import build_model, save_artifact

LOG = logging.getLogger("cfst_ml.train")


def spatial_split(xyz: np.ndarray, *, test_fraction: float = 0.25, gap: float = 0.05):
    axis = int(np.argmax(np.ptp(xyz, axis=0)))
    cut = float(np.quantile(xyz[:, axis], 1.0 - test_fraction))
    train = xyz[:, axis] < cut - gap / 2
    test = xyz[:, axis] > cut + gap / 2
    if train.sum() == 0 or test.sum() == 0:
        raise ValueError("Spatial split produced an empty partition; reduce --gap")
    return train, test, {"strategy": "longest-axis-holdout", "axis": "XYZ"[axis],
                         "cut": cut, "gap_metres": gap,
                         "train_points": int(train.sum()), "test_points": int(test.sum())}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Labeled XYZL TXT/CSV, NPY/NPZ, or labeled LAS/LAZ")
    parser.add_argument("--model-out", type=Path, default=Path("artifacts/cfst-extra-trees.joblib"))
    parser.add_argument("--report-out", type=Path, default=Path("artifacts/metrics.json"))
    parser.add_argument("--test-fraction", type=float, default=0.25)
    parser.add_argument("--gap", type=float, default=0.05, help="Excluded spatial gap in coordinate units (metres for this dataset)")
    parser.add_argument("--neighbor-k", type=int, default=48)
    parser.add_argument("--chunk-size", type=int, default=32768)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level.upper()), format="%(levelname)s %(message)s")

    LOG.info("Loading labeled CFST point cloud: %s", args.input)
    xyz, y = load_point_cloud(args.input, labeled=True)
    if y is None:
        raise ValueError("Training requires labels")
    observed = set(np.unique(y).tolist())
    expected = set(range(len(CLASS_NAMES)))
    if observed != expected:
        raise ValueError(f"Expected class IDs {sorted(expected)}, found {sorted(observed)}")
    train_mask, test_mask, split = spatial_split(xyz, test_fraction=args.test_fraction, gap=args.gap)
    if set(np.unique(y[train_mask]).tolist()) != expected:
        raise ValueError("Spatial training partition is missing at least one class; reduce --gap or change --test-fraction")
    LOG.info("Extracting train features (%d points)", train_mask.sum())
    x_train = extract_features(xyz[train_mask], reference_xyz=xyz, chunk_size=args.chunk_size, neighbor_k=args.neighbor_k)
    LOG.info("Extracting validation features (%d points)", test_mask.sum())
    x_test = extract_features(xyz[test_mask], reference_xyz=xyz, chunk_size=args.chunk_size, neighbor_k=args.neighbor_k)
    model = build_model(n_estimators=args.n_estimators)
    LOG.info("Fitting ExtraTreesClassifier (%d estimators)", args.n_estimators)
    model.fit(x_train, y[train_mask])
    predicted = model.predict(x_test)
    report = segmentation_report(y[test_mask], predicted, CLASS_NAMES)
    report["split"] = split
    report["feature_names"] = list(FEATURE_NAMES)
    save_report(args.report_out, report)
    save_artifact(args.model_out, model, split=split, training_points=int(train_mask.sum()))
    LOG.info("Overall accuracy %.4f; mIoU %.4f", report["overall_accuracy"], report["mean_iou"])
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

