"""Input/output helpers for the CFST bridge point-cloud formats.

The supplied reference labels are whitespace-delimited ``X Y Z Label`` rows.
Inference additionally accepts PTX, LAS/LAZ, TXT/CSV, and NPY/NPZ files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np


CLASS_NAMES = ("chord", "web", "cross-brace")
CLASS_NAME_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}


def _require_finite(xyz: np.ndarray, labels: np.ndarray | None = None):
    mask = np.isfinite(xyz).all(axis=1)
    if labels is not None:
        mask &= np.isfinite(labels)
    xyz = xyz[mask].astype(np.float32, copy=False)
    return (xyz, labels[mask].astype(np.int64, copy=False)) if labels is not None else xyz


def read_txt(path: Path, labeled: bool | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Read whitespace or comma-delimited XYZ[Label] text/CSV data."""
    delimiter = "," if path.suffix.lower() == ".csv" else None
    raw = np.loadtxt(path, delimiter=delimiter, dtype=np.float64, ndmin=2)
    if raw.shape[1] < 3 or raw.shape[1] > 4:
        raise ValueError(f"{path} must contain 3 or 4 columns, got {raw.shape[1]}")
    has_labels = raw.shape[1] == 4 if labeled is None else labeled
    if has_labels and raw.shape[1] < 4:
        raise ValueError(f"{path} was requested as labeled but has only 3 columns")
    xyz = raw[:, :3]
    labels = raw[:, 3].astype(np.int64) if has_labels else None
    return _require_finite(xyz, labels)


def iter_ptx_xyz(path: Path, chunk_size: int = 200_000) -> Iterator[np.ndarray]:
    """Yield XYZ chunks from one or more PTX scan blocks.

    PTX blocks begin with columns/rows, followed by eight transform/header
    lines, then one XYZ-intensity-RGB row per raster point.
    """
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        while True:
            line = stream.readline()
            if not line:
                return
            if not line.strip():
                continue
            try:
                cols = int(line.strip())
                rows = int(stream.readline().strip())
            except (ValueError, AttributeError) as exc:
                raise ValueError(f"Invalid PTX block header in {path}") from exc
            for _ in range(8):
                if not stream.readline():
                    raise ValueError(f"Truncated PTX header in {path}")
            pending: list[list[float]] = []
            for _ in range(cols * rows):
                row = stream.readline()
                if not row:
                    raise ValueError(f"Truncated PTX point block in {path}")
                values = np.fromstring(row, sep=" ")
                if values.size < 3:
                    continue
                xyz = values[:3]
                if np.isfinite(xyz).all() and not np.allclose(xyz, 0):
                    pending.append(xyz.tolist())
                if len(pending) >= chunk_size:
                    yield np.asarray(pending, dtype=np.float32)
                    pending.clear()
            if pending:
                yield np.asarray(pending, dtype=np.float32)


def read_ptx(path: Path) -> tuple[np.ndarray, None]:
    chunks = list(iter_ptx_xyz(path))
    if not chunks:
        raise ValueError(f"No valid points found in {path}")
    return np.vstack(chunks), None


def read_las(path: Path, labeled: bool | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    try:
        import laspy
    except ImportError as exc:
        raise ImportError("LAS/LAZ input requires laspy") from exc
    with laspy.open(path) as reader:
        xyz_parts, label_parts = [], []
        for points in reader.chunk_iterator(250_000):
            xyz_parts.append(np.column_stack((points.x, points.y, points.z)).astype(np.float32))
            if labeled is not False and hasattr(points, "semantic_label"):
                label_parts.append(np.asarray(points.semantic_label))
    xyz = np.vstack(xyz_parts)
    labels = np.concatenate(label_parts).astype(np.int64) if label_parts and labeled is not False else None
    return _require_finite(xyz, labels)


def load_point_cloud(path: str | Path, labeled: bool | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".txt", ".csv"}:
        return read_txt(path, labeled=labeled)
    if suffix == ".ptx":
        if labeled:
            raise ValueError("PTX has no semantic labels; use ground_truth_labeled.txt for training")
        return read_ptx(path)
    if suffix in {".las", ".laz"}:
        return read_las(path, labeled=labeled)
    if suffix == ".npy":
        raw = np.asarray(np.load(path))
        if raw.ndim != 2 or raw.shape[1] not in (3, 4):
            raise ValueError("NPY input must be an N x 3 or N x 4 array")
        return _require_finite(raw[:, :3], raw[:, 3].astype(np.int64) if raw.shape[1] == 4 else None)
    if suffix == ".npz":
        data = np.load(path)
        xyz = data["xyz"]
        labels = data["labels"] if "labels" in data else None
        return _require_finite(xyz, labels)
    raise ValueError(f"Unsupported point-cloud format: {path.suffix}")

