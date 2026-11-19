"""使用 NumPy 处理 (N, 4) 点云，列顺序为 X、Y、Z、强度。"""

import numpy as np
from numpy.typing import ArrayLike

from .kitti import validate_point_cloud


def _as_corner(bound: ArrayLike, name: str) -> np.ndarray:
    corner = np.asarray(bound)
    if corner.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {corner.shape}.")
    if corner.dtype.kind not in "fiu":
        raise TypeError(f"{name} must contain real numbers.")
    if not np.isfinite(corner).all():
        raise ValueError(f"{name} must contain only finite values.")
    return corner


def crop_roi(points: np.ndarray, min_bound: ArrayLike, max_bound: ArrayLike) -> np.ndarray:
    """保留 XYZ 均落在闭区间 [min_bound, max_bound] 内的点。"""
    validate_point_cloud(points, allow_empty=True)
    lower = _as_corner(min_bound, "min_bound")
    upper = _as_corner(max_bound, "max_bound")
    if np.any(lower > upper):
        raise ValueError("min_bound must be less than or equal to max_bound on every axis.")

    xyz = points[:, :3]
    inside = np.all((xyz >= lower) & (xyz <= upper), axis=1)
    return points[inside]


def voxel_downsample(points: np.ndarray, voxel_size: float) -> np.ndarray:
    """按以坐标原点为参考的立方体素分组，返回每个体素的 XYZ 和强度均值。"""
    validate_point_cloud(points, allow_empty=True)
    size = np.asarray(voxel_size)
    if size.ndim != 0 or size.dtype.kind not in "fiu" or not np.isfinite(size) or size <= 0:
        raise ValueError("voxel_size must be a positive, finite real scalar.")

    result_dtype = np.result_type(points.dtype, np.float32)
    if len(points) == 0:
        return np.empty((0, 4), dtype=result_dtype)

    working_dtype = np.result_type(points.dtype, size.dtype, np.float64)
    xyz = points[:, :3].astype(working_dtype, copy=False)
    with np.errstate(over="ignore"):
        voxel_indices = np.floor(xyz / size)
    if np.any((voxel_indices < -(2**63)) | (voxel_indices >= 2**63)):
        raise ValueError("Voxel indices fall outside the int64 range.")
    voxel_indices = voxel_indices.astype(np.int64)

    _, group, counts = np.unique(voxel_indices, axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((len(counts), 4), dtype=working_dtype)
    with np.errstate(over="ignore", invalid="ignore"):
        np.add.at(sums, group, points)
    if not np.isfinite(sums).all():
        raise ValueError("Voxel sums exceed the floating-point range.")
    return (sums / counts[:, None]).astype(result_dtype, copy=False)
