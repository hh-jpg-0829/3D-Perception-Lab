"""使用 NumPy 处理 (N, 4) 点云，列顺序为 X、Y、Z、强度。"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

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


def _roi_less_equal(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """混合类型超出浮点精度时，使用 Python 整数与浮点数的精确比较。"""
    dtype = np.result_type(left, right)
    if dtype.kind == "f":
        limit = 1 << (np.finfo(dtype).nmant + 1)
        for values in (left, right):
            if values.dtype.kind in "iu" and np.any((values < -limit) | (values > limit)):
                # 这个分支中的浮点类型至多有 53 位有效精度，转换为 Python float 无损。
                if left.dtype.kind == "f":
                    left = left.astype(np.float64)
                if right.dtype.kind == "f":
                    right = right.astype(np.float64)
                return left.astype(object) <= right.astype(object)
    return left <= right


def crop_roi_mask(
    points: np.ndarray, min_bound: ArrayLike, max_bound: ArrayLike
) -> NDArray[np.bool_]:
    """对 (N, 4) XYZI 返回 (N,) 布尔掩码。XYZ 闭区间包含两端，索引对应原始行。"""
    validate_point_cloud(points, allow_empty=True)
    lower = _as_corner(min_bound, "min_bound")
    upper = _as_corner(max_bound, "max_bound")
    if not np.all(_roi_less_equal(lower, upper)):
        raise ValueError("min_bound must be less than or equal to max_bound on every axis.")

    xyz = points[:, :3]
    return np.all(_roi_less_equal(lower, xyz) & _roi_less_equal(xyz, upper), axis=1)


def crop_roi(points: np.ndarray, min_bound: ArrayLike, max_bound: ArrayLike) -> np.ndarray:
    """保留 XYZ 均落在闭区间 [min_bound, max_bound] 内的点。"""
    return points[crop_roi_mask(points, min_bound, max_bound)]


def _voxel_indices(xyz: np.ndarray, size: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """按半开格面分配编号，保留大整数坐标里的低位。"""
    coordinates = xyz.astype(dtype, copy=False)
    with np.errstate(over="ignore"):
        cells = np.floor(coordinates / size)
        lower_face = cells * size
        upper_face = (cells + 1) * size
    # 除法可能把格面旁的浮点坐标舍入到整数处。以相邻格面实际值判定归属。
    cells -= coordinates < lower_face
    cells += coordinates >= upper_face

    # 超大格号的相邻浮点格面可能重合，超大整数坐标也可能在转换时丢位。
    # 仅对这些分量使用输入数值的精确整数比，普通传感器坐标保持向量化。
    limit = 1 << np.finfo(dtype).nmant
    needs_exact = np.abs(cells) >= limit
    if xyz.dtype.kind in "iu":
        needs_exact |= (xyz <= -limit) | (xyz >= limit)
    if size.dtype.kind in "iu" and int(size) >= limit:
        needs_exact.fill(True)
    if not np.any(needs_exact):
        return cells.astype(np.int64)

    cells[needs_exact] = 0
    indices = cells.astype(np.int64)
    size_num, size_den = size.item().as_integer_ratio()
    for row, axis in zip(*np.nonzero(needs_exact)):
        num, den = xyz[row, axis].item().as_integer_ratio()
        index = (num * size_den) // (den * size_num)
        if not -(2**63) <= index < 2**63:
            raise ValueError("Voxel indices fall outside the int64 range.")
        indices[row, axis] = index
    return indices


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
    voxel_indices = _voxel_indices(points[:, :3], size, working_dtype)

    _, group, counts = np.unique(voxel_indices, axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((len(counts), 4), dtype=working_dtype)
    with np.errstate(over="ignore", invalid="ignore"):
        np.add.at(sums, group, points)
    if not np.isfinite(sums).all():
        raise ValueError("Voxel sums exceed the floating-point range.")
    return (sums / counts[:, None]).astype(result_dtype, copy=False)
