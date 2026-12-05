"""KITTI Velodyne 坐标中的单平面与纵向三段地面分割。长度单位为米。"""

from dataclasses import dataclass
from math import cos, radians
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import NDArray

from .plane import _MAX_LOCAL_ROUNDS, _consensus, _least_squares_plane, _sample_plane
from .processing import voxel_downsample


@dataclass(frozen=True)
class GroundConfig:
    """地面几何先验与采样预算；max_tilt_deg 的单位为度。"""

    distance_threshold: float = 0.10
    max_iterations: int = 100
    seed_z_max: float = -1.0
    max_tilt_deg: float = 15.0
    min_height: float = -2.3
    max_height: float = -1.2
    min_support: int = 30
    max_boundary_jump: float = 0.25
    x_edges: tuple[float, float, float, float] = (-10.0, 5.0, 20.0, 35.0)
    fit_voxel_size: float | None = None

    def __post_init__(self):
        edges = np.asarray(self.x_edges)
        if (edges.shape != (4,) or edges.dtype.kind not in "fiu" or not np.isfinite(edges).all()
                or not np.all(edges[1:] > edges[:-1])):
            raise ValueError("x_edges requires four finite, strictly increasing coordinates.")
        object.__setattr__(self, "x_edges", tuple(float(x) for x in edges))
        if self.fit_voxel_size is not None:
            size = np.asarray(self.fit_voxel_size)
            if size.ndim or size.dtype.kind not in "fiu" or not np.isfinite(size) or size <= 0:
                raise ValueError("fit_voxel_size must be None or a positive finite voxel size in metres.")
        for name in ("distance_threshold", "seed_z_max", "max_tilt_deg",
                     "min_height", "max_height", "max_boundary_jump"):
            value = np.asarray(getattr(self, name))
            if value.ndim or value.dtype.kind not in "fiu" or not np.isfinite(value):
                raise ValueError(f"{name} must be a finite real scalar.")
        if self.distance_threshold <= 0 or self.max_boundary_jump < 0:
            raise ValueError("Require positive distance_threshold and nonnegative max_boundary_jump.")
        if self.min_height > self.max_height or not 0 <= self.max_tilt_deg < 90:
            raise ValueError("Invalid ground height interval or tilt angle.")
        for name, minimum in (("min_support", 3), ("max_iterations", 1)):
            value = getattr(self, name)
            if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}.")


class GroundSegment(NamedTuple):
    """按近、中、远顺序，记录该段最终使用的平面及其来源。"""

    plane: NDArray[np.float64] | None
    source: Literal["local", "previous", "global", "none"]


def _inputs(xyz, seed):
    points = np.asarray(xyz)
    if points.ndim != 2 or points.shape[1] != 3 or points.dtype.kind not in "fiu":
        raise ValueError("xyz must have shape (N, 3) and real coordinates.")
    with np.errstate(over="ignore", invalid="ignore"):
        points = np.ascontiguousarray(points, dtype=np.float64)
    if not np.isfinite(points).all():
        raise ValueError("xyz must contain finite float64 coordinates.")
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    return points


def _height(plane, x):
    # ax + by + cz + d = 0 at (x, 0); 仅在法向通过倾角检验后调用。
    return -(plane[0] * x + plane[3]) / plane[2]


def _fit(points, config, rng, reference_x, boundary_x=None, previous=None):
    minimum_vertical = cos(radians(config.max_tilt_deg))

    def eligible(plane):
        if plane is None or abs(plane[2]) < minimum_vertical:
            return False
        if not config.min_height <= _height(plane, reference_x) <= config.max_height:
            return False
        if previous is not None:
            jump = _height(plane, boundary_x) - _height(previous, boundary_x)
            return abs(jump) <= config.max_boundary_jump
        return True

    best_plane = None
    best_mask = np.zeros(len(points), dtype=bool)
    if len(points) < config.min_support:
        return best_plane, best_mask
    pool = points[points[:, 2] <= config.seed_z_max]
    if len(pool) < 3:
        pool = points

    raw_record = best_score = (0, -np.inf)
    for _ in range(config.max_iterations):
        candidate = _sample_plane(pool[rng.choice(len(pool), size=3, replace=False)])
        if not eligible(candidate):
            continue
        score, mask = _consensus(points, candidate, config.distance_threshold, minimum_count=raw_record[0])
        if score[0] < config.min_support or score <= raw_record:
            continue
        raw_record = score
        for _ in range(_MAX_LOCAL_ROUNDS):
            refined = _least_squares_plane(points[mask])
            if not eligible(refined):
                break
            updated_score, updated_mask = _consensus(
                points, refined, config.distance_threshold, minimum_count=score[0]
            )
            if updated_score <= score:
                break
            same_support = np.array_equal(mask, updated_mask)
            candidate, mask, score = refined, updated_mask, updated_score
            if same_support:
                break
        if score > best_score:
            best_score, best_mask = score, mask
            best_plane = candidate if candidate[2] > 0 else -candidate
    return best_plane, best_mask


def _voxel_xyz(xyz, size):
    # The shared XYZI voxel API averages each feature independently. Intensity is unused here.
    xyzi = np.empty((len(xyz), 4), dtype=xyz.dtype)
    xyzi[:, :3] = xyz
    xyzi[:, 3] = 0
    return np.ascontiguousarray(voxel_downsample(xyzi, size)[:, :3], dtype=np.float64)


def segment_ground_single(xyz, *, config=GroundConfig(), seed=0):
    """对已有 ROI 的 (N,3) XYZ 拟合；返回 float64 (4,) 平面和 bool (N,) 掩码。

    仅三点抽样使用低高度种子池。可选体素模式用质心计票和精化，最后在原行判定。
    平面为单位法向 [a,b,c,d]，法向朝上。无合法模型时返回 None 与全 False。
    """
    points = _inputs(xyz, seed)
    fitting = points if config.fit_voxel_size is None else _voxel_xyz(np.asarray(xyz), config.fit_voxel_size)
    plane, mask = _fit(fitting, config, np.random.default_rng(seed), reference_x=0.0)
    if config.fit_voxel_size is not None:
        mask = (np.zeros(len(points), dtype=bool) if plane is None
                else _consensus(points, plane, config.distance_threshold)[1])
    return plane, mask


def segment_ground_piecewise(xyz, *, config=GroundConfig(), seed=0):
    """沿 X 分段拟合，返回三个 GroundSegment 和逐原始行对齐的 bool (N,) 掩码。

    x_edges 定义三个区间，最后一个右端闭合。区段以外的行保留 False。
    可选体素拟合先按原始 X 分段，每段独立求质心，最终在原始行判定。
    第一段含车辆原点时在原点评估高度，其余情况使用各段中点。
    稀疏段或无合法模型的段优先沿用前段平面；前段无平面时尝试全 ROI 基线。
    继承的平面也要满足本段中心高度与边界约束，但无需在稀疏段重新获得 min_support 票。
    """
    points = _inputs(xyz, seed)
    x = points[:, 0]
    result = np.zeros(len(points), dtype=bool)
    segments = []
    previous = global_plane = None
    global_checked = False
    streams = np.random.SeedSequence(seed).spawn(3)
    edges = config.x_edges
    near_reference = 0.0 if edges[0] <= 0 <= edges[1] else (0.5*edges[0] + 0.5*edges[1])
    voxelized = config.fit_voxel_size is not None
    rows_by_segment = [(x >= left) & ((x <= right) if i == 2 else (x < right))
                       for i, (left, right) in enumerate(zip(edges, edges[1:]))]
    centroids = ([_voxel_xyz(np.asarray(xyz)[rows], config.fit_voxel_size) for rows in rows_by_segment]
                 if voxelized else None)
    for index, rows in enumerate(rows_by_segment):
        left, right = edges[index:index+2]
        reference = near_reference if index == 0 else (0.5*left + 0.5*right)
        local = points[rows]
        fitting = local if centroids is None else centroids[index]
        plane, local_mask = _fit(fitting, config, np.random.default_rng(streams[index]),
                                 reference, boundary_x=left, previous=previous)
        source = "local"
        if plane is None:
            plane, source = previous, "previous"
            if plane is None:
                if not global_checked:
                    whole_roi = (points[(x >= edges[0]) & (x <= edges[-1])] if centroids is None
                                 else np.concatenate(centroids, axis=0))
                    global_plane, _ = _fit(whole_roi, config, np.random.default_rng(seed), near_reference)
                    global_checked = True
                plane, source = global_plane, "global"
            if plane is None or not config.min_height <= _height(plane, reference) <= config.max_height:
                plane, source = None, "none"
        if plane is not None:
            if voxelized or source != "local":
                _, local_mask = _consensus(local, plane, config.distance_threshold)
            result[rows] = local_mask
        segments.append(GroundSegment(plane, source))
        previous = plane
    return tuple(segments), result
