"""非地面体素质心的欧氏 DBSCAN 与轴对齐几何包围盒。"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def _xyz(value):
    points = np.asarray(value)
    if points.ndim != 2 or points.shape[1] != 3 or points.dtype.kind not in "fiu":
        raise ValueError("xyz must have shape (N, 3) and real coordinates.")
    with np.errstate(over="ignore"):
        points = np.ascontiguousarray(points, dtype=np.float64)
    if not np.isfinite(points).all():
        raise ValueError("xyz must contain finite float64 coordinates.")
    return points


def _positive_integer(value, name):
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


def dbscan(xyz, *, eps=0.6, min_samples=5) -> NDArray[np.int64]:
    """返回对齐输入行的簇 ID，噪声为 -1；eps 是闭邻域半径（米），计数含自身。

    先以核心点之间的边求连通分量，再添加边界点。一个边界点可达多个簇时，
    归入最早出现核心点的簇。用于体素化后的 XYZ；核心图的空间开销取决于
    半径内核心点对数，高密度、未经体素化的数据在最坏情况下可达 O(N²)。
    """
    points = _xyz(xyz)
    _positive_integer(min_samples, "min_samples")
    radius = np.asarray(eps)
    if radius.ndim or radius.dtype.kind not in "fiu" or not np.isfinite(radius) or radius <= 0:
        raise ValueError("eps must be a positive finite radius.")
    radius = float(radius)
    labels = np.full(len(points), -1, dtype=np.int64)
    if len(points) < min_samples:
        return labels
    tree = cKDTree(points)
    counts = tree.query_ball_point(points, radius, return_length=True)
    core_rows = np.flatnonzero(counts >= min_samples)
    if not len(core_rows):
        return labels

    core_tree = cKDTree(points[core_rows])
    pairs = core_tree.query_pairs(radius, output_type="ndarray")
    graph = csr_matrix((np.ones(len(pairs), dtype=bool), (pairs[:, 0], pairs[:, 1])),
                       shape=(len(core_rows), len(core_rows)))
    n_clusters, components = connected_components(graph, directed=False)
    # 给每个连通分量确定可复现的编号，第一行核心点属于簇 0。
    first_rows = np.full(n_clusters, len(points))
    np.minimum.at(first_rows, components, core_rows)
    ids = np.empty(n_clusters, dtype=np.int64)
    ids[np.argsort(first_rows)] = np.arange(n_clusters)
    core_ids = ids[components]
    labels[core_rows] = core_ids

    border_rows = np.flatnonzero(counts < min_samples)
    neighbors = core_tree.query_ball_point(points[border_rows], radius, return_sorted=False)
    for row, nearby_core in zip(border_rows, neighbors, strict=True):
        if nearby_core:
            labels[row] = core_ids[nearby_core].min()
    return labels


@dataclass(frozen=True)
class ClusterAABB:
    """一个保留簇的统计，count 计体素质心，坐标与尺寸均为三维米制数组。"""

    cluster_id: int
    count: int
    centroid: NDArray[np.float64]
    minimum: NDArray[np.float64]
    maximum: NDArray[np.float64]
    size: NDArray[np.float64]


def cluster_aabbs(xyz, labels, *, min_points=8, min_size=(0.10, 0.10, 0.15),
                  max_size=(20.0, 20.0, 5.0)) -> tuple[ClusterAABB, ...]:
    """按簇 ID 汇总体素质心，逐轴闭区间筛选尺寸，返回按 ID 排序的 AABB。

    输入为同一批 (N,3) XYZ 与 (N,) 整型标签；阈值只应用于包围盒。
    聚类标签保留原始 ID，以便逐点回填和单独统计噪声。
    """
    points = _xyz(xyz)
    groups = np.asarray(labels)
    if groups.shape != (len(points),) or groups.dtype.kind not in "iu" or np.any(groups < -1):
        raise ValueError("labels must be an aligned integer (N,) array containing IDs or -1.")
    _positive_integer(min_points, "min_points")
    low, high = np.asarray(min_size), np.asarray(max_size)
    if any(b.shape != (3,) or b.dtype.kind not in "fiu" or not np.isfinite(b).all()
           for b in (low, high)) or np.any(low < 0) or np.any(high < low):
        raise ValueError("Expect ordered nonnegative finite (3,) size bounds.")

    kept = np.flatnonzero(groups >= 0)
    if not len(kept):
        return ()
    rows = kept[np.argsort(groups[kept], kind="stable")]
    sorted_points = points[rows]
    ids, starts, counts = np.unique(groups[rows], return_index=True, return_counts=True)
    minimum = np.minimum.reduceat(sorted_points, starts, axis=0)
    maximum = np.maximum.reduceat(sorted_points, starts, axis=0)
    size = maximum - minimum
    centers = np.add.reduceat(sorted_points, starts, axis=0) / counts[:, None]
    valid = (counts >= min_points) & np.all((size >= low) & (size <= high), axis=1)
    return tuple(ClusterAABB(int(ids[i]), int(counts[i]), centers[i], minimum[i], maximum[i], size[i])
                 for i in np.flatnonzero(valid))
