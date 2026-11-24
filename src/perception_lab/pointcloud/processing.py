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


def _voxel_input(points, voxel_size):
    validate_point_cloud(points, allow_empty=True)
    size = np.asarray(voxel_size)
    if size.ndim != 0 or size.dtype.kind not in "fiu" or not np.isfinite(size) or size <= 0:
        raise ValueError("voxel_size must be a positive, finite real scalar.")

    result_dtype = np.result_type(points.dtype, np.float32)
    working_dtype = np.result_type(points.dtype, size.dtype, np.float64)
    indices = _voxel_indices(points[:, :3], size, working_dtype)
    return indices, result_dtype, working_dtype


def _reference_means(points, indices, result_dtype, working_dtype):
    _, group, counts = np.unique(indices, axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((len(counts), 4), dtype=working_dtype)
    with np.errstate(over="ignore", invalid="ignore"):
        np.add.at(sums, group, points)
    if not np.isfinite(sums).all():
        raise ValueError("Voxel sums exceed the floating-point range.")
    return (sums / counts[:, None]).astype(result_dtype, copy=False), group


def voxel_downsample_reference(points: np.ndarray, voxel_size: float) -> np.ndarray:
    """使用原来的三列分组和输入顺序累加，供等价性和性能对照。"""
    return _reference_means(points, *_voxel_input(points, voxel_size))[0]


def _packed_keys(indices):
    # 用 Python 整数检查三个跨度的乘积，再在 int64 内做混合进制编码。
    columns = indices.T
    minima = [int(c.min()) for c in columns]
    widths = [int(c.max()) - lo + 1 for c, lo in zip(columns, minima)]
    if widths[0] * widths[1] * widths[2] > np.iinfo(np.int64).max:
        return None
    key = columns[0] - minima[0]
    for axis in (1, 2):
        key *= widths[axis]
        key += columns[axis] - minima[axis]
    return key


def _exact_block_sums(points, largest_group, working_dtype):
    """Check whether every possible group sum is exact in the accumulator dtype."""
    precision = np.finfo(working_dtype).nmant + 1
    growth = (int(largest_group) - 1).bit_length()
    if points.dtype.kind in "iu":
        peak = max(abs(int(points.min())), abs(int(points.max())))
        return peak.bit_length() + growth <= precision
    source_precision = np.finfo(points.dtype).nmant + 1
    if source_precision + growth > precision:
        return False
    # A common binary unit for every addend bounds the width of any partial sum.
    magnitude = np.abs(points)
    low = np.min(magnitude, where=magnitude != 0, initial=np.inf)
    if not np.isfinite(low):
        return True
    _, low_exp = np.frexp(low)
    _, high_exp = np.frexp(magnitude.max())
    return int(high_exp) - int(low_exp) + source_precision + growth <= precision


def _downsample(points, voxel_size, *, return_inverse):
    indices, result_dtype, working_dtype = _voxel_input(points, voxel_size)
    if not len(points):
        return np.empty((0, 4), dtype=result_dtype), np.empty(0, dtype=np.intp)
    keys = _packed_keys(indices)
    if keys is None:
        return _reference_means(points, indices, result_dtype, working_dtype)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    starts = np.r_[0, np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1]
    counts = np.diff(np.r_[starts, len(points)])
    ordered = points[order].astype(working_dtype, copy=False)
    exact = _exact_block_sums(points, counts.max(), working_dtype)
    group_sorted = None
    if return_inverse or not exact:
        group_sorted = np.repeat(np.arange(len(starts)), counts)
    with np.errstate(over="ignore", invalid="ignore"):
        if exact:
            sums = np.add.reduceat(ordered, starts, axis=0)
        else:
            # 保留旧 API 对抵消、溢出等不精确求和的逐点累加次序。
            sums = np.zeros((len(starts), 4), dtype=working_dtype)
            np.add.at(sums, group_sorted, ordered)
    if not np.isfinite(sums).all():
        raise ValueError("Voxel sums exceed the floating-point range.")
    inverse = None
    if return_inverse:
        inverse = np.empty(len(points), dtype=np.intp)
        inverse[order] = group_sorted
    return (sums / counts[:, None]).astype(result_dtype, copy=False), inverse


def voxel_downsample(points: np.ndarray, voxel_size: float) -> np.ndarray:
    """按原点对齐的立方体素返回 XYZ 与强度均值，维持原字典序。"""
    return _downsample(points, voxel_size, return_inverse=False)[0]


def voxel_downsample_with_inverse(points: np.ndarray, voxel_size: float):
    """同时返回每个原始输入行所属的输出体素下标。"""
    return _downsample(points, voxel_size, return_inverse=True)
