from collections import deque

import numpy as np
import pytest

from perception_lab.pointcloud.clustering import cluster_aabbs, dbscan


def on_x(x):
    return np.column_stack((x, np.zeros((len(x), 2))))


def test_closed_radius_counts_self_and_exactly_touching_neighbor():
    three = on_x([0.0, 1.0, np.nextafter(2.0, np.inf)])
    result = dbscan(three, eps=1, min_samples=2)
    np.testing.assert_array_equal(result, [0, 0, -1])
    assert result.dtype == np.int64
    np.testing.assert_array_equal(dbscan(three, eps=1, min_samples=1), [0, 0, 1])


def test_noncore_bridge_never_merges_two_dense_components():
    xyz = on_x([-2.1] * 4 + [-1.2, -0.35, 0.35, 1.2] + [2.1] * 4)
    np.testing.assert_array_equal(dbscan(xyz, eps=1.0, min_samples=5), [0] * 6 + [1] * 6)


def test_shared_border_goes_to_component_with_earliest_core():
    # 第一行是两簇都可达的边界点。右侧簇的核心点先出现在输入中。
    xyz = on_x([0, 1.8, -1.8, 1.8, -1.8, 1.8, -1.8, 1.8, -1.8, 0.9, -0.9, 10])
    xyz.setflags(write=False)
    np.testing.assert_array_equal(dbscan(xyz, eps=1, min_samples=5),
                                  [0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, -1])


def test_one_core_can_support_a_cluster_entirely_of_border_neighbors():
    xyz = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 0]])
    np.testing.assert_array_equal(dbscan(xyz, eps=1, min_samples=5), np.zeros(5, dtype=np.int64))


def brute_force_dbscan(points, eps, min_samples):
    distances = np.linalg.norm(points[:, None] - points[None, :], axis=2)
    neighbors = [np.flatnonzero(row <= eps) for row in distances]
    labels = np.full(len(points), -1, dtype=np.int64)
    visited = np.zeros(len(points), dtype=bool)
    cluster = 0
    for start in range(len(points)):
        if visited[start]:
            continue
        visited[start] = True
        if len(neighbors[start]) < min_samples:
            continue
        labels[start] = cluster
        queue = deque(neighbors[start])
        while queue:
            i = queue.popleft()
            if not visited[i]:
                visited[i] = True
                if len(neighbors[i]) >= min_samples:
                    queue.extend(neighbors[i])
            if labels[i] == -1:
                labels[i] = cluster
        cluster += 1
    return labels


@pytest.mark.parametrize("min_samples", [1, 3, 7])
def test_differential_against_seed_expansion(min_samples):
    rng = np.random.default_rng(88)
    cloud = np.vstack([rng.normal(0, 0.45, (80, 3)), rng.normal(1, 0.55, (85, 3)),
                       rng.uniform(-4, 4, (15, 3))])
    for eps in (0.20, 0.47, 0.80):
        expected = brute_force_dbscan(cloud, eps, min_samples)
        np.testing.assert_array_equal(dbscan(cloud, eps=eps, min_samples=min_samples), expected)


def test_summary_groups_unsorted_ids_ignores_noise_and_keeps_box_limits_inclusive():
    xyz = np.array([[1, 2, 3], [20, 10, 0], [3, 4, 5], [-1, 8, -2],
                    [10, 10, 10], [21, 12, 5], [19, 9, 0]], dtype=np.float32)
    labels = np.array([9, 2, 9, -1, 3, 2, 2])
    labels.setflags(write=False)
    # 9 and 2 pass min count; only 9 meets all maximum dimensions.
    filtered = cluster_aabbs(xyz, labels, min_points=2, min_size=(2, 2, 2), max_size=(2, 2, 2))
    assert len(filtered) == 1
    box = filtered[0]
    assert box.cluster_id == 9 and box.count == 2
    np.testing.assert_array_equal(box.centroid, [2, 3, 4])
    np.testing.assert_array_equal(box.minimum, [1, 2, 3])
    np.testing.assert_array_equal(box.maximum, [3, 4, 5])
    np.testing.assert_array_equal(box.size, [2, 2, 2])
    boxes = cluster_aabbs(xyz, labels, min_points=2, min_size=(0, 0, 0), max_size=(20, 20, 5))
    assert [b.cluster_id for b in boxes] == [2, 9]
    assert boxes[0].centroid.dtype == np.float64


def test_empty_and_noise_are_valid():
    xyz = np.empty((0, 3))
    labels = dbscan(xyz)
    assert labels.shape == (0,) and cluster_aabbs(xyz, labels) == ()
    sparse = on_x(np.arange(7) * 3)
    labels = dbscan(sparse)
    assert (labels == -1).all() and cluster_aabbs(sparse, labels) == ()


@pytest.mark.parametrize("options", [
    {"eps": 0}, {"eps": np.nan}, {"eps": "0.6"}, {"min_samples": 0}, {"min_samples": True},
])
def test_invalid_clustering_options(options):
    with pytest.raises(ValueError):
        dbscan(np.zeros((5, 3)), **options)


@pytest.mark.parametrize("bad", [np.ones((2, 4)), np.full((4, 3), np.nan), np.ones(3)])
def test_invalid_xyz(bad):
    with pytest.raises(ValueError):
        dbscan(bad)


def test_invalid_labels_and_box_size_raise():
    xyz = np.ones((3, 3))
    for labels in ([0, 1], [0, 1, -2], [0.0, 0.5, 1.0]):
        with pytest.raises(ValueError):
            cluster_aabbs(xyz, labels)
    for kwargs in ({"min_points": 0}, {"min_size": [2, 3]}, {"max_size": [1, -1, 2]}):
        with pytest.raises(ValueError):
            cluster_aabbs(xyz, [0, 0, 0], **kwargs)
