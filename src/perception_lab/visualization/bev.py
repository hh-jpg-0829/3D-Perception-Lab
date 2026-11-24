"""将点云的 X、Y 坐标映射到鸟瞰网格的列和行。"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from perception_lab.pointcloud import validate_point_cloud


def _as_interval(bounds: ArrayLike, name: str) -> np.ndarray:
    interval = np.asarray(bounds)
    if interval.shape != (2,):
        raise ValueError(f"{name} must have shape (2,), got {interval.shape}.")
    if interval.dtype.kind not in "fiu" or not np.isfinite(interval).all():
        raise ValueError(f"{name} must contain finite real numbers.")
    if interval[0] >= interval[1]:
        raise ValueError(f"{name} must have a lower bound smaller than its upper bound.")
    return interval


def _as_working_float(values: np.ndarray, dtype: np.dtype) -> np.ndarray:
    converted = values.astype(dtype, copy=False)
    if values.dtype.kind in "iu" and values.itemsize * 8 > np.finfo(dtype).nmant + 1:
        # int64 转成 float64 时可能丢掉一位，导致上界附近的点被误筛。
        with np.errstate(invalid="ignore", over="ignore"):
            if not np.array_equal(converted.astype(values.dtype), values):
                raise ValueError("Integer coordinates or parameters lose precision in the working dtype.")
    return converted


def map_points_to_bev(
    points: np.ndarray,
    x_range: ArrayLike,
    y_range: ArrayLike,
    resolution: float,
) -> tuple[NDArray[np.intp], NDArray[np.bool_], tuple[int, int]]:
    """返回 (行列索引, 原始点掩码, 网格 shape)。

    输入点云为 (N, 4)，XY 范围为半开区间，分辨率与 XY 使用相同单位。
    行沿 +Y 增长，列沿 +X 增长。索引保留有效点在输入中的顺序。
    """
    validate_point_cloud(points, allow_empty=True)
    x_limits = _as_interval(x_range, "x_range")
    y_limits = _as_interval(y_range, "y_range")
    size = np.asarray(resolution)
    if size.ndim != 0 or size.dtype.kind not in "fiu" or not np.isfinite(size) or size <= 0:
        raise ValueError("resolution must be a positive, finite real scalar.")

    dtype = np.result_type(points.dtype, x_limits.dtype, y_limits.dtype, size.dtype, np.float64)
    x_limits = _as_working_float(x_limits, dtype)
    y_limits = _as_working_float(y_limits, dtype)
    lower = np.array([x_limits[0], y_limits[0]])
    upper = np.array([x_limits[1], y_limits[1]])
    size = _as_working_float(size, dtype)
    if np.any(lower >= upper):
        raise ValueError("XY ranges are too narrow for the working precision.")

    with np.errstate(over="ignore"):
        span = upper - lower
        grid_xy = np.maximum(1, np.ceil(span / size))
        # 用实际格面修正浮点除法在整数附近产生的额外格或缺格。
        grid_xy += lower + grid_xy * size < upper
        grid_xy -= (grid_xy > 1) & (lower + (grid_xy - 1) * size >= upper)
    index_limit = 1 << (np.iinfo(np.intp).bits - 1)
    if np.any(~np.isfinite(grid_xy) | (grid_xy >= index_limit)):
        raise ValueError("BEV grid dimensions exceed the integer indexing range.")
    # 若一个格长小于坐标间距，连续的格面可能重合。全宽过大时格号也会舍入。
    spacing = np.maximum(np.nextafter(lower, upper) - lower, upper - np.nextafter(upper, lower))
    if np.any(((span > size) & (size < spacing)) | (grid_xy > 2 ** (np.finfo(dtype).nmant + 1))):
        raise ValueError("BEV grid faces cannot be distinguished at the working precision.")
    grid_xy = grid_xy.astype(np.intp)

    xy = _as_working_float(points[:, :2], dtype)
    valid = np.all((xy >= lower) & (xy < upper), axis=1)
    inside = xy[valid]
    cells_xy = np.floor((inside - lower) / size).astype(np.intp)

    # 比较相邻格面，修正偏移量减法使格面附近取整偏一格的情况。
    next_cell = inside >= lower + (cells_xy + 1) * size
    cells_xy -= inside < lower + cells_xy * size
    cells_xy += next_cell
    np.clip(cells_xy, 0, grid_xy - 1, out=cells_xy)

    width, height = map(int, grid_xy)
    return cells_xy[:, ::-1].copy(), valid, (height, width)
