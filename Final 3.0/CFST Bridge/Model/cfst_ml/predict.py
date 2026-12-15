"""CLI inference entry point for unlabeled CFST bridge point clouds."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .data import load_point_cloud
from .features import extract_features
from .model import load_artifact


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="Unlabeled PTX/TXT/CSV/NPY/NPZ/LAS/LAZ")
    parser.add_argument("--output", type=Path, required=True, help="Output CSV or NPZ")
    parser.add_argument("--neighbor-k", type=int, default=48)
    parser.add_argument("--chunk-size", type=int, default=32768)
    args = parser.parse_args(argv)
    artifact = load_artifact(args.model)
    xyz, _ = load_point_cloud(args.input, labeled=False)
    features = extract_features(xyz, chunk_size=args.chunk_size, neighbor_k=args.neighbor_k)
    pipeline = artifact["pipeline"]
    predicted = pipeline.predict(features).astype(np.int64)
    names = np.asarray(artifact["class_names"], dtype=object)[predicted]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() == ".npz":
        np.savez_compressed(args.output, xyz=xyz, predicted_id=predicted, predicted_label=names)
    else:
        with args.output.open("w", encoding="utf-8", newline="") as stream:
            stream.write("x,y,z,predicted_id,predicted_label\n")
            for point, label_id, label_name in zip(xyz, predicted, names):
                stream.write(f"{point[0]:.7f},{point[1]:.7f},{point[2]:.7f},{label_id},{label_name}\n")
    print(f"Wrote {len(xyz):,} predictions to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

