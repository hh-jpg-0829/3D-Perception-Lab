"""用 BEV 行列索引聚合点属性。"""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _validate_grid(indices: ArrayLike, grid_shape: tuple[int, int]) -> tuple[np.ndarray, tuple[int, int]]:
    cells = np.asarray(indices)
    shape = np.asarray(grid_shape)
    if cells.ndim != 2 or cells.shape[1] != 2 or cells.dtype.kind not in "iu":
        raise ValueError("indices must be an integer array of shape (N, 2).")
    if shape.shape != (2,) or shape.dtype.kind not in "iu" or np.any(shape <= 0):
        raise ValueError("grid_shape must contain two positive integers.")
    if np.any(cells < 0) or np.any(cells >= shape):
        raise ValueError("indices contain a row or column outside grid_shape.")
    return cells, (int(shape[0]), int(shape[1]))


def _validate_values(values: ArrayLike, count: int, name: str) -> NDArray[np.float64]:
    data = np.asarray(values)
    if data.shape != (count,) or data.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a real array of shape ({count},).")
    with np.errstate(over="ignore"):
        data = data.astype(np.float64, copy=False)
    if not np.isfinite(data).all():
        raise ValueError(f"{name} must contain only finite values representable as float64.")
    return data


def _point_counts(cells: np.ndarray, shape: tuple[int, int]) -> NDArray[np.int64]:
    counts = np.zeros(shape, dtype=np.int64)
    np.add.at(counts, (cells[:, 0], cells[:, 1]), 1)
    return counts


def bev_height_grid(
    indices: ArrayLike, heights: ArrayLike, grid_shape: tuple[int, int]
) -> NDArray[np.float64]:
    """计算各格的最大 Z，空格返回 NaN。"""
    cells, shape = _validate_grid(indices, grid_shape)
    z = _validate_values(heights, len(cells), "heights")
    grid = np.full(shape, -np.inf)
    np.maximum.at(grid, (cells[:, 0], cells[:, 1]), z)
    grid[np.isneginf(grid)] = np.nan
    return grid


def bev_intensity_grid(
    indices: ArrayLike, intensities: ArrayLike, grid_shape: tuple[int, int]
) -> NDArray[np.float64]:
    """计算各格的算术平均强度，空格返回 NaN。"""
    cells, shape = _validate_grid(indices, grid_shape)
    values = _validate_values(intensities, len(cells), "intensities")
    cell_index = (cells[:, 0], cells[:, 1])
    sums = np.zeros(shape, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        np.add.at(sums, cell_index, values)
    if not np.isfinite(sums).all():
        raise ValueError("Intensity sums exceed the float64 range.")
    counts = _point_counts(cells, shape)
    mean = np.full(shape, np.nan)
    return np.divide(sums, counts, out=mean, where=counts > 0)


def bev_density_grid(indices: ArrayLike, grid_shape: tuple[int, int]) -> NDArray[np.int64]:
    """统计每格的原始点数，空格为零。"""
    cells, shape = _validate_grid(indices, grid_shape)
    return _point_counts(cells, shape)
