"""用三点 RANSAC 拟合 XYZ 点集中的主导平面。"""

import numpy as np
from numpy.typing import NDArray


_MIN_EDGE_LENGTH = 1e-12  # 与 XYZ 使用相同的长度单位。
_MIN_NORMALIZED_AREA = 1e-10
_MAX_LOCAL_ROUNDS = 3


def _sample_plane(sample: np.ndarray) -> np.ndarray | None:
    # 固定浮点运算顺序，使临界值的判定也与三个顶点的排列无关。
    p, q, r = sample[np.lexsort(sample.T[::-1])]
    with np.errstate(over="ignore", invalid="ignore"):
        u, v, w = q - p, r - p, r - q
        lengths = np.hypot.reduce([u, v, w], axis=1)
    if not np.isfinite(lengths).all() or lengths.min() <= _MIN_EDGE_LENGTH:
        return None
    longest = lengths.max()
    # ||(u/L) × (v/L)|| = ||u × v|| / L²，避免大边长的平方溢出。
    normal = np.cross(u / longest, v / longest)
    area = np.linalg.norm(normal)
    if not np.isfinite(area) or area <= _MIN_NORMALIZED_AREA:
        return None
    normal /= area
    with np.errstate(over="ignore", invalid="ignore"):
        offset = -normal @ p
    return np.append(normal, offset) if np.isfinite(offset) else None


def _consensus(
    xyz: np.ndarray, plane: np.ndarray, threshold: float, *, minimum_count: int = 0
) -> tuple[tuple[int, float], NDArray[np.bool_]]:
    """候选票数低于 minimum_count 时，用 -inf 占位，跳过无须比较的 RMSE。"""
    with np.errstate(over="ignore", invalid="ignore"):
        distance = xyz @ plane[:3]
        distance += plane[3]
        np.abs(distance, out=distance)
        # 在接近 float64 上限时，先按 2 的幂缩放再求和，允许中间项相消。
        overflow = ~np.isfinite(distance)
        if np.any(overflow):
            distance[overflow] = 4 * np.abs((xyz[overflow] * 0.25) @ plane[:3] + plane[3] * 0.25)
    mask = distance <= threshold
    count = int(np.count_nonzero(mask))
    if count == 0 or count < minimum_count:
        return (count, -np.inf), mask
    residuals = distance[mask]
    peak = residuals.max()
    # 先缩放再计算 RMSE，避免对大的有限距离直接平方。
    rmse = float(peak * np.sqrt(np.mean((residuals / peak) ** 2))) if peak else 0.0
    return (count, -rmse), mask


def _least_squares_plane(support: np.ndarray) -> np.ndarray | None:
    # 将坐标移至内点附近并缩放，求最小奇异值的右奇异向量作单位法向量。
    try:
        with np.errstate(over="raise", invalid="raise"):
            origin = support[0]
            local = support - origin
            scale = np.max(np.abs(local))
            if scale == 0:
                return None
            local /= scale
            center = local.mean(axis=0)
            _, singular_values, axes = np.linalg.svd(local - center, full_matrices=False)
            if singular_values[1] <= np.finfo(float).eps * singular_values[0]:
                return None
            normal = axes[-1]
            offset = -normal @ (origin + center * scale)
    except (FloatingPointError, np.linalg.LinAlgError):
        return None
    return np.append(normal, offset) if np.isfinite(offset) else None


def fit_plane_ransac(
    xyz: np.ndarray, *, distance_threshold: float, max_iterations: int = 100, seed: int = 0
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """返回单位法向量平面 [a,b,c,d] 和与输入逐行对齐的几何内点掩码。

    xyz 为 (N,3) 的实坐标，N >= 3。阈值与 XYZ 单位相同，包含等号。
    max_iterations 是三点采样次数，退化采样也计入预算。seed 固定采样顺序。
    支持任意平面朝向。法向量绝对值最大的分量取正，以固定参数的符号。
    最短边须超过 1e-12 个坐标单位，双倍面积 / 最长边² 须超过 1e-10。
    依次最大化内点数、最小化内点 RMSE。每个刷新原始采样纪录的候选至多局部精化三轮，
    全局单独保存精化后的最佳模型。
    """
    points = np.asarray(xyz)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
        raise ValueError("xyz must have shape (N, 3) with at least three points.")
    if points.dtype.kind not in "fiu":
        raise ValueError("xyz must contain real coordinates.")
    with np.errstate(over="ignore", invalid="ignore"):
        points = np.ascontiguousarray(points, dtype=np.float64)
    if not np.isfinite(points).all():
        raise ValueError("xyz must contain finite float64 coordinates.")
    threshold = np.asarray(distance_threshold)
    if (threshold.ndim != 0 or threshold.dtype.kind not in "fiu"
            or not np.isfinite(threshold) or threshold <= 0):
        raise ValueError("distance_threshold must be a positive finite distance.")
    integer_types = (int, np.integer)
    if (not isinstance(max_iterations, integer_types) or isinstance(max_iterations, bool)
            or max_iterations < 1):
        raise ValueError("max_iterations must be a positive integer.")
    if not isinstance(seed, integer_types) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")

    rng = np.random.default_rng(seed)
    best_sample_score = (0, -np.inf)
    best_score = (0, -np.inf)
    best_plane = None
    best_mask = None
    for _ in range(max_iterations):
        plane = _sample_plane(points[rng.choice(len(points), size=3, replace=False)])
        if plane is None:
            continue
        score, mask = _consensus(
            points, plane, distance_threshold, minimum_count=best_sample_score[0]
        )
        if score[0] < 3 or score <= best_sample_score:
            continue
        best_sample_score = score
        for _ in range(_MAX_LOCAL_ROUNDS):
            refined = _least_squares_plane(points[mask])
            if refined is None:
                break
            refined_score, refined_mask = _consensus(
                points, refined, distance_threshold, minimum_count=score[0]
            )
            if refined_score <= score:
                break
            same_support = np.array_equal(refined_mask, mask)
            plane, mask, score = refined, refined_mask, refined_score
            if same_support:
                break
        if score > best_score:
            best_plane, best_mask, best_score = plane, mask, score

    if best_plane is None:
        raise ValueError("No stable plane found within the sampling budget.")
    if best_plane[np.argmax(np.abs(best_plane[:3]))] < 0:
        best_plane = -best_plane
    return best_plane, best_mask
