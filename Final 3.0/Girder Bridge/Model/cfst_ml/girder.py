"""Train and validate a separate Girder Bridge component model.

This experiment deliberately uses bridge-level separation: real c-bridge1 to
c-bridge4 are training bridges, while real c-bridge5 and s-bridge1 are held
out validation bridges. Augmented c-f-* and s-f-* folders are excluded.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path

import joblib
import numpy as np

from .evaluate import write_confusion_csv, write_predictions_csv, write_visualization
from .features import FEATURE_NAMES, extract_features
from .metrics import segmentation_report
from .model import build_model


CLASS_NAMES = ("girder", "deck", "pier")
LABEL_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}


def load_annotation_folder(folder: Path, max_points_per_file: int, seed: int) -> tuple[np.ndarray, np.ndarray, dict]:
    xyz_parts, label_parts, files_meta = [], [], []
    for path in sorted((folder / "Annotations").glob("*.txt")):
        label_name = path.stem.rsplit("_", 1)[0].lower()
        if label_name not in LABEL_TO_ID:
            continue
        raw = np.loadtxt(path, dtype=np.float32, ndmin=2)
        if raw.ndim != 2 or raw.shape[1] < 3:
            raise ValueError(f"Expected XYZ or XYZRGB rows in {path}")
        points = raw[:, :3]
        if len(points) > max_points_per_file:
            rng = np.random.default_rng(seed + sum(map(ord, path.name)))
            keep = rng.choice(len(points), size=max_points_per_file, replace=False)
            points = points[np.sort(keep)]
        xyz_parts.append(points)
        label_parts.append(np.full(len(points), LABEL_TO_ID[label_name], dtype=np.int8))
        files_meta.append({"file": path.name, "source_points": int(len(raw)), "used_points": int(len(points)), "label": label_name})
    if not xyz_parts:
        raise ValueError(f"No recognized annotation files found in {folder}")
    return np.vstack(xyz_parts), np.concatenate(label_parts), {"bridge": folder.name, "files": files_meta}


def write_per_class_csv(path: Path, report: dict) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["class", "precision", "recall", "f1", "iou", "support"])
        for name, values in report["classes"].items():
            writer.writerow([name, values["precision"], values["recall"], values["f1"], values["iou"], values["support"]])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--max-points-per-file", type=int, default=100_000)
    parser.add_argument("--neighbor-k", type=int, default=48)
    parser.add_argument("--chunk-size", type=int, default=32_768)
    parser.add_argument("--n-estimators", type=int, default=200)
    args = parser.parse_args(argv)
    train_names = ("c-bridge1", "c-bridge2", "c-bridge3", "c-bridge4")
    validation_names = ("c-bridge5", "s-bridge1")
    args.output_root.mkdir(parents=True, exist_ok=True)

    train_xyz, train_y, train_meta = [], [], []
    for index, name in enumerate(train_names):
        xyz, y, meta = load_annotation_folder(args.data_root / name, args.max_points_per_file, 1000 + index)
        print(f"Loaded training bridge {name}: {len(xyz):,} sampled points", flush=True)
        features = extract_features(xyz, reference_xyz=xyz, chunk_size=args.chunk_size, neighbor_k=args.neighbor_k)
        train_xyz.append(xyz)
        train_y.append(y)
        if index == 0:
            train_features = features
        else:
            train_features = np.vstack((train_features, features))
        train_meta.append(meta)
        del xyz, y, features
        gc.collect()
    train_y_all = np.concatenate(train_y)
    model = build_model(n_estimators=args.n_estimators)
    print(f"Fitting Girder Bridge ExtraTrees model on {len(train_y_all):,} points", flush=True)
    model.fit(train_features, train_y_all)
    train_pred = model.predict(train_features).astype(np.int8)
    train_report = segmentation_report(train_y_all, train_pred, CLASS_NAMES)
    del train_features, train_y_all, train_pred, train_xyz, train_y
    gc.collect()

    validation_xyz, validation_y, validation_pred, validation_meta = [], [], [], []
    for index, name in enumerate(validation_names):
        xyz, y, meta = load_annotation_folder(args.data_root / name, args.max_points_per_file, 2000 + index)
        print(f"Loaded validation bridge {name}: {len(xyz):,} sampled points", flush=True)
        features = extract_features(xyz, reference_xyz=xyz, chunk_size=args.chunk_size, neighbor_k=args.neighbor_k)
        pred = model.predict(features).astype(np.int8)
        validation_xyz.append(xyz)
        validation_y.append(y)
        validation_pred.append(pred)
        validation_meta.append(meta)
        del xyz, y, features, pred
        gc.collect()
    xyz_all = np.vstack(validation_xyz)
    y_all = np.concatenate(validation_y)
    pred_all = np.concatenate(validation_pred)
    validation_report = segmentation_report(y_all, pred_all, CLASS_NAMES)
    validation_report.update({"bridges": list(validation_names), "sampling_max_points_per_file": args.max_points_per_file,
                              "feature_names": list(FEATURE_NAMES), "training_bridges": list(train_names),
                              "training_protocol": train_meta, "validation_protocol": validation_meta})
    train_report.update({"bridges": list(train_names), "sampling_max_points_per_file": args.max_points_per_file,
                         "feature_names": list(FEATURE_NAMES), "training_protocol": train_meta})
    (args.output_root / "train-metrics.json").write_text(json.dumps(train_report, indent=2), encoding="utf-8")
    (args.output_root / "validation-metrics.json").write_text(json.dumps(validation_report, indent=2), encoding="utf-8")
    (args.output_root / "metrics.json").write_text(json.dumps(validation_report, indent=2), encoding="utf-8")
    write_confusion_csv(args.output_root / "confusion-matrix.csv", validation_report["confusion_matrix"], CLASS_NAMES)
    write_per_class_csv(args.output_root / "per-class-metrics.csv", validation_report)
    write_predictions_csv(args.output_root / "predictions.csv", xyz_all, y_all, pred_all, CLASS_NAMES)
    np.savez_compressed(args.output_root / "predictions.npz", xyz=xyz_all, actual_id=y_all, predicted_id=pred_all,
                        class_names=np.asarray(CLASS_NAMES), bridges=np.concatenate([
                            np.full(len(x), name) for x, name in zip(validation_xyz, validation_names)]))
    write_visualization(args.output_root / "review.html", xyz_all, y_all, pred_all, "Girder Bridge validation",
                        metrics=validation_report, class_names=CLASS_NAMES)
    artifact = {"pipeline": model, "class_names": list(CLASS_NAMES), "class_name_to_id": LABEL_TO_ID,
                "feature_names": list(FEATURE_NAMES), "feature_version": "cfst-geometric-v1",
                "task": "Girder Bridge component segmentation", "training_bridges": list(train_names),
                "validation_bridges": list(validation_names), "sampling_max_points_per_file": args.max_points_per_file}
    joblib.dump(artifact, args.output_root.parent.parent / "Model" / "girder-extra-trees.joblib", compress=3)
    (args.output_root / "README.md").write_text(
        "# Girder Bridge model evaluation\n\n"
        "Classes: girder, deck, pier. Training uses real c-bridge1 to c-bridge4. "
        "Final validation uses real c-bridge5 and s-bridge1. Augmented c-f-* and s-f-* folders were excluded.\n",
        encoding="utf-8")
    print(json.dumps({"validation_accuracy": validation_report["overall_accuracy"],
                      "validation_mIoU": validation_report["mean_iou"],
                      "validation_macro_f1": validation_report["macro_f1"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

