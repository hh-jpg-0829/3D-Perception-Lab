"""右手系中从 A 到 B 的齐次刚体变换，采用列向量数学约定。"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .transforms import _as_points


def _finite_real(values: ArrayLike, name: str) -> NDArray[np.float64]:
    array = np.asarray(values)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numbers")
    array = np.asarray(array, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def _check_rotation(rotation: NDArray[np.float64]) -> None:
    if rotation.shape != (3, 3):
        raise ValueError("rotation must have shape (3, 3)")
    # 允许 float32 旋转矩阵的舍入误差。
    with np.errstate(over="ignore", invalid="ignore"):
        orthogonal = np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-6)
    if not orthogonal or not np.isclose(np.linalg.det(rotation), 1.0, rtol=0, atol=1e-6):
        raise ValueError("rotation must be orthogonal and have determinant +1")


def make_homogeneous_transform(rotation: ArrayLike, translation: ArrayLike) -> NDArray[np.float64]:
    """从 (3, 3) 的 R 和 (3,) 的 t 构造 T_B_from_A，满足 p_B = R @ p_A + t。"""
    rotation = _finite_real(rotation, "rotation")
    _check_rotation(rotation)
    translation = _finite_real(translation, "translation")
    if translation.shape != (3,):
        raise ValueError("translation must have shape (3,)")
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def _as_rigid_transform(transform: ArrayLike) -> NDArray[np.float64]:
    transform = _finite_real(transform, "transform")
    if transform.shape != (4, 4):
        raise ValueError("transform must have shape (4, 4)")
    if not np.array_equal(transform[3], [0, 0, 0, 1]):
        raise ValueError("transform must have bottom row [0, 0, 0, 1]")
    _check_rotation(transform[:3, :3])
    return transform


def invert_homogeneous_transform(transform: ArrayLike) -> NDArray[np.float64]:
    """以闭式公式将 (4, 4) 的 T_B_from_A 求逆为 float64 的 T_A_from_B。"""
    matrix = _as_rigid_transform(transform)
    inverse = np.eye(4, dtype=np.float64)
    inverse[:3, :3] = matrix[:3, :3].T
    with np.errstate(over="raise", invalid="raise"):
        try:
            inverse[:3, 3] = -(inverse[:3, :3] @ matrix[:3, 3])
        except FloatingPointError as error:
            raise ValueError("inverse translation exceeds the float64 range") from error
    return inverse


def apply_homogeneous_transform(points: ArrayLike, transform: ArrayLike) -> NDArray[np.float64]:
    """将 A 系 (3,) 或 (N, 3) XYZ 点变换到 B 系，保持输入 shape，返回 float64。"""
    transform = _as_rigid_transform(transform)

    points = _as_points(_finite_real(points, "points"))
    ones = np.ones((*points.shape[:-1], 1))
    homogeneous_points = np.concatenate((points, ones), axis=-1)
    # 每行是一个 [x, y, z, 1]。只求 T 的前三行对应的输出，末项恒为 1。
    with np.errstate(over="raise", invalid="raise"):
        try:
            return homogeneous_points @ transform[:3, :].T
        except FloatingPointError as error:
            raise ValueError("transformed coordinates exceed the float64 range") from error
