"""读取 KITTI Velodyne 的 (x, y, z, intensity) 二进制记录。"""

from os import PathLike, fstat
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

_KITTI_DTYPE = np.dtype("<f4")
_VALUES_PER_POINT = 4


def load_kitti_bin(file_path: str | PathLike[str]) -> NDArray[np.float32]:
    """以小端 float32 读取一帧点云，返回通过校验的 (N, 4) 数组。"""
    path = Path(file_path)
    bytes_per_point = _KITTI_DTYPE.itemsize * _VALUES_PER_POINT

    with path.open("rb") as stream:
        byte_count = fstat(stream.fileno()).st_size
        if byte_count % bytes_per_point:
            raise ValueError(
                f"{path}: invalid file length {byte_count} bytes. "
                f"Expected a multiple of {bytes_per_point} (4 float32 per point)."
            )
        values = np.fromfile(stream, dtype=_KITTI_DTYPE)
        if values.nbytes != byte_count:
            raise ValueError(f"{path}: file length changed during read.")

    points = values.reshape(-1, _VALUES_PER_POINT)
    validate_point_cloud(points)
    return points


def load_semantickitti_label(
    file_path: str | PathLike[str], *, expected_points: int | None = None
) -> NDArray[np.uint32]:
    """Read SemanticKITTI uint32 labels in scan row order and return the low 16 semantic bits."""
    path = Path(file_path)
    with path.open("rb") as stream:
        size = fstat(stream.fileno()).st_size
        if not size or size % 4:
            raise ValueError(f"{path}: expected a nonempty array of 4-byte labels.")
        if expected_points is not None and size // 4 != expected_points:
            raise ValueError(f"{path}: {size // 4} labels for {expected_points} original scan points.")
        labels = np.fromfile(stream, dtype="<u4")
        if labels.nbytes != size:
            raise ValueError(f"{path}: file length changed during read.")
    return labels & np.uint32(0xFFFF)


def validate_point_cloud(points: np.ndarray, *, allow_empty: bool = False) -> None:
    """检查点云的形状、类型和有限值，默认要求至少包含一个点。"""
    if not isinstance(points, np.ndarray):
        raise TypeError("Point cloud must be a NumPy array.")
    if points.ndim != 2 or points.shape[1] != _VALUES_PER_POINT:
        raise ValueError(f"Expected point cloud shape (N, 4), got {points.shape}.")
    if points.shape[0] == 0 and not allow_empty:
        raise ValueError("Point cloud is empty.")
    if points.dtype.kind not in "fiu":
        raise TypeError(f"Point cloud must have a real numeric dtype, got {points.dtype}.")
    if not np.isfinite(points).all():
        raise ValueError("Point cloud contains NaN or Inf.")


def get_point_cloud_info(points: np.ndarray) -> dict[str, object]:
    """返回点数、shape、dtype，以及四个通道各自的 (最小值, 最大值)。"""
    validate_point_cloud(points)
    minima = points.min(axis=0)
    maxima = points.max(axis=0)

    return {
        "num_points": points.shape[0],
        "shape": points.shape,
        "dtype": str(points.dtype),
        "x_range": (minima[0].item(), maxima[0].item()),
        "y_range": (minima[1].item(), maxima[1].item()),
        "z_range": (minima[2].item(), maxima[2].item()),
        "intensity_range": (minima[3].item(), maxima[3].item()),
    }
