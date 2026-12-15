"""Vectorized, chunked geometric features for 3-D point clouds."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


FEATURE_NAMES = (
    "x", "y", "z", "normalized_height",
    "normal_x", "normal_y", "normal_z", "linearity", "planarity",
    "scattering", "verticality", "omnivariance", "neighbor_radius",
    "local_z_range",
)


def _local_descriptors(points: np.ndarray, neighbors: np.ndarray, distances: np.ndarray) -> np.ndarray:
    local = points[neighbors]
    centered = local - local.mean(axis=1, keepdims=True)
    covariance = np.einsum("nki,nkj->nij", centered, centered) / max(local.shape[1], 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    l1, l2, l3 = eigenvalues[:, 0], eigenvalues[:, 1], eigenvalues[:, 2]
    scale = np.maximum(l3, 1e-12)
    normals = eigenvectors[:, :, 0]
    linearity = (l3 - l2) / scale
    planarity = (l2 - l1) / scale
    scattering = l1 / scale
    verticality = 1.0 - np.abs(normals[:, 2])
    omnivariance = np.cbrt(np.maximum(l1 * l2 * l3, 0.0))
    return np.column_stack((
        normals, linearity, planarity, scattering, verticality, omnivariance,
        distances[:, -1], np.ptp(local[:, :, 2], axis=1),
    )).astype(np.float32, copy=False)


def extract_features(
    xyz: np.ndarray,
    *,
    reference_xyz: np.ndarray | None = None,
    chunk_size: int = 32_768,
    neighbor_k: int = 48,
) -> np.ndarray:
    """Compute CFST features in bounded query batches.

    ``reference_xyz`` can be the full scan while ``xyz`` is a train/validation
    subset, preserving neighborhood context without recomputing a second tree.
    """
    xyz = np.asarray(xyz, dtype=np.float32)
    reference = xyz if reference_xyz is None else np.asarray(reference_xyz, dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(reference) < 3:
        raise ValueError("xyz and reference_xyz must be N x 3 arrays with at least 3 reference points")
    k = min(max(3, neighbor_k), len(reference))
    tree = cKDTree(reference)
    minimum = reference.min(axis=0)
    extent = np.ptp(reference, axis=0)
    span = np.maximum(extent, 1e-6)
    output = []
    for start in range(0, len(xyz), chunk_size):
        query = xyz[start:start + chunk_size]
        distances, indices = tree.query(query, k=k, workers=-1)
        if k == 1:
            distances = distances[:, None]
            indices = indices[:, None]
        geometric = _local_descriptors(reference, indices, distances)
        # The project notes identify the bridge scans as metric, Z-up data;
        # keep height tied to Z rather than to whichever axis is longest.
        normalized_height = ((query[:, 2] - minimum[2]) / span[2])[:, None]
        coordinates = ((query - minimum) / span).astype(np.float32)
        output.append(np.column_stack((coordinates, normalized_height, geometric)))
    return np.vstack(output).astype(np.float32, copy=False)

