"""右手坐标系中的三维点变换，角度单位为弧度。

调用方提供的旋转矩阵应满足 R.T @ R = I 且 det(R) = 1。
函数检查数组形状，旋转矩阵的数学性质由调用方保证。
"""

from math import cos, sin

import numpy as np
from numpy.typing import ArrayLike, NDArray


def rotation_x(angle_rad: float) -> NDArray[np.float64]:
    """返回绕正 X 轴旋转 angle_rad 弧度的 (3, 3) 矩阵。"""
    cosine, sine = cos(angle_rad), sin(angle_rad)
    return np.array([
        [1, 0, 0],
        [0, cosine, -sine],
        [0, sine, cosine],
    ])


def rotation_y(angle_rad: float) -> NDArray[np.float64]:
    """返回绕正 Y 轴旋转 angle_rad 弧度的 (3, 3) 矩阵。"""
    cosine, sine = cos(angle_rad), sin(angle_rad)
    return np.array([
        [cosine, 0, sine],
        [0, 1, 0],
        [-sine, 0, cosine],
    ])


def rotation_z(angle_rad: float) -> NDArray[np.float64]:
    """返回绕正 Z 轴旋转 angle_rad 弧度的 (3, 3) 矩阵。"""
    cosine, sine = cos(angle_rad), sin(angle_rad)
    return np.array([
        [cosine, -sine, 0],
        [sine, cosine, 0],
        [0, 0, 1],
    ])


def _as_points(points: ArrayLike) -> NDArray[np.float64]:
    point_array = np.asarray(points, dtype=np.float64)
    if point_array.ndim not in (1, 2) or point_array.shape[-1] != 3:
        raise ValueError(f"points 的形状应为 (3,) 或 (N, 3)，实际为 {point_array.shape}")
    return point_array


def _as_rotation(rotation: ArrayLike) -> NDArray[np.float64]:
    rotation_matrix = np.asarray(rotation, dtype=np.float64)
    if rotation_matrix.shape != (3, 3):
        raise ValueError(f"rotation 的形状应为 (3, 3)，实际为 {rotation_matrix.shape}")
    return rotation_matrix


def rotate_points(points: ArrayLike, rotation: ArrayLike) -> NDArray[np.float64]:
    """旋转一个 (3,) 点或多个 (N, 3) 点，保持输入形状。"""
    point_array = _as_points(points)
    rotation_matrix = _as_rotation(rotation)
    return point_array @ rotation_matrix.T


def _as_translation(translation: ArrayLike) -> NDArray[np.float64]:
    translation_vector = np.asarray(translation, dtype=np.float64)
    if translation_vector.shape != (3,):
        raise ValueError(f"translation 的形状应为 (3,)，实际为 {translation_vector.shape}")
    return translation_vector


def translate_points(points: ArrayLike, translation: ArrayLike) -> NDArray[np.float64]:
    """给每个点加同一个 (3,) 平移向量，保持输入形状。"""
    point_array = _as_points(points)
    translation_vector = _as_translation(translation)
    return point_array + translation_vector


def transform_points(
    points: ArrayLike, rotation: ArrayLike, translation: ArrayLike
) -> NDArray[np.float64]:
    """先绕原点旋转，再平移，保持点数组的输入形状。"""
    rotated_points = rotate_points(points, rotation)
    return translate_points(rotated_points, translation)


def invert_transform(
    rotation: ArrayLike, translation: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """返回可传给 transform_points 的逆旋转矩阵和逆平移向量。"""
    inverse_rotation = _as_rotation(rotation).T.copy()
    translation_vector = _as_translation(translation)
    inverse_translation = -(inverse_rotation @ translation_vector)
    return inverse_rotation, inverse_translation
