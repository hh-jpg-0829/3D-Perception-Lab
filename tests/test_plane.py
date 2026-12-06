from itertools import permutations
import warnings

import numpy as np
import pytest

from perception_lab.pointcloud.plane import _consensus, fit_plane_ransac


def test_sloping_plane_with_known_outliers_and_read_only_input():
    x, y = np.meshgrid(np.arange(-2, 3), np.arange(-2, 3))
    surface = np.column_stack((x.ravel(), y.ravel(), (2 * x - y + 3).ravel()))
    points = np.vstack((surface, [[0, 0, 0], [1, 1, 20]])).astype(np.float32)
    points.setflags(write=False)
    plane, mask = fit_plane_ransac(points, distance_threshold=1e-6, seed=17)
    np.testing.assert_allclose(plane, np.array([2, -1, -1, 3]) / np.sqrt(6), atol=1e-12)
    np.testing.assert_array_equal(mask, [True] * len(surface) + [False, False])
    assert plane.shape == (4,) and plane.dtype == np.float64
    assert mask.shape == (len(points),) and mask.dtype == np.bool_


def test_three_points_define_a_vertical_plane():
    points = np.array([[2, 0, 0], [2, 1, 0], [2, 0, 1]])
    plane, mask = fit_plane_ransac(points, distance_threshold=0.001, max_iterations=1)
    np.testing.assert_allclose(plane, [1, 0, 0, -2], atol=1e-12)
    assert mask.all()


def test_points_exactly_at_threshold_count_on_both_sides():
    surface = [[x, y, 0] for x in (-2, 2) for y in (-2, 2)] * 5
    points = np.array(surface + [[0, 0, 0.125], [0, 0, -0.125], [0, 0, 1]])
    plane, mask = fit_plane_ransac(points, distance_threshold=0.125)
    np.testing.assert_allclose(plane, [0, 0, 1, 0], atol=1e-12)
    np.testing.assert_array_equal(mask, [True] * 22 + [False])


def test_consensus_skips_rmse_only_below_required_count_and_keeps_overflow_recovery():
    # 前两个点积项相加时溢出；加上平面偏移后，真实距离仍在阈值内。
    xyz = np.array([[1.3e308, 1.3e308, 0], [0, 0, 0]])
    plane = np.array([1 / np.sqrt(2), 1 / np.sqrt(2), 0, -1.3e308])
    score, mask = _consensus(xyz, plane, 0.6e308)
    tied, tied_mask = _consensus(xyz, plane, 0.6e308, minimum_count=1)
    lower, lower_mask = _consensus(xyz, plane, 0.6e308, minimum_count=2)
    assert tied == score
    assert score[0] == 1
    assert score[1] == pytest.approx(-(np.sqrt(2) - 1) * 1.3e308)
    assert lower == (1, -np.inf)
    for actual in (mask, tied_mask, lower_mask):
        np.testing.assert_array_equal(actual, [True, False])


def test_noisy_plane_recovers_orientation_and_repeats_with_same_seed():
    rng = np.random.default_rng(912)
    xy = rng.uniform(-5, 5, size=(200, 2))
    z = 0.1 * xy[:, 0] - 0.15 * xy[:, 1] - 1.5 + rng.normal(0, 0.008, len(xy))
    points = np.column_stack((xy, z))
    points[::4, 2] += 1
    settings = dict(distance_threshold=0.05, seed=4)
    plane, mask = fit_plane_ransac(points, **settings)
    repeat_plane, repeat_mask = fit_plane_ransac(points, **settings)
    true_normal = np.array([-0.1, 0.15, 1])
    true_normal /= np.linalg.norm(true_normal)
    assert np.dot(plane[:3], true_normal) > np.cos(np.deg2rad(0.2))
    np.testing.assert_array_equal(mask, np.arange(200) % 4 != 0)
    np.testing.assert_array_equal(mask, np.abs(points @ plane[:3] + plane[3]) <= 0.05)
    np.testing.assert_array_equal(repeat_plane, plane)
    np.testing.assert_array_equal(repeat_mask, mask)


@pytest.mark.parametrize("points", [np.ones((8, 3)), [[0, 0, 0], [2, 4, -2], [3, 6, -3]]])
def test_degenerate_samples_exhaust_the_budget(points):
    with pytest.raises(ValueError, match="No stable plane"):
        fit_plane_ransac(points, distance_threshold=0.1, max_iterations=7)


@pytest.mark.parametrize("points", [
    np.empty((0, 3)), np.ones((2, 3)), np.ones((5, 4)), np.ones(3),
    [[0, 0, 0], [1, 0, np.nan], [0, 1, 0]], np.full((3, 3), np.inf), np.eye(3) * 1j,
])
def test_invalid_xyz(points):
    with pytest.raises(ValueError, match="xyz"):
        fit_plane_ransac(points, distance_threshold=0.1)


@pytest.mark.parametrize(("key", "value"), [
    ("distance_threshold", 0), ("distance_threshold", np.inf), ("distance_threshold", True),
    ("max_iterations", 0), ("max_iterations", 1.5), ("max_iterations", True), ("seed", -1),
])
def test_invalid_settings(key, value):
    options = {"distance_threshold": 0.1, key: value}
    with pytest.raises(ValueError, match=key):
        fit_plane_ransac(np.eye(3), **options)


@pytest.mark.parametrize("triangle", [
    [[10, 0, 0], [0, 0, 0], [10, 0, 1e-12]],          # 审核 M1 的极短边
    [[0, 0, 0], [4e-13, 0, 0], [0, 4e-13, 0]],        # 形状良好、绝对边长过短
    [[0, 0, 0], [10, 0, 0], [5, 1e-10, 0]],           # 各边足够长、归一化面积过小
])
def test_degenerate_triangle_rejected_in_every_vertex_order(triangle):
    for ordered in permutations(triangle):
        with pytest.raises(ValueError, match="No stable plane"):
            fit_plane_ransac(ordered, distance_threshold=1e-6, max_iterations=1)


@pytest.mark.parametrize("edge", [1e-11, 1.0, 1e200])
def test_well_shaped_triangle_recovers_same_plane_in_every_vertex_order(edge):
    triangle = [[0, 0, 2], [edge, 0, 2], [0, edge, 2]]
    for ordered in permutations(triangle):
        plane, mask = fit_plane_ransac(ordered, distance_threshold=0.01, max_iterations=1)
        np.testing.assert_allclose(plane, [0, 0, 1, -2], atol=1e-12)
        assert mask.all()


@pytest.mark.parametrize("triangle", [
    [[1e308, 1e308, 0], [-1e308, 1e308, 0], [1e308, -1e308, 0]],
    [[0, 0, 0], [1, 0, 0], [0, np.nan, 0]],
    [[0, 0, 0], [1, 0, 0], [0, np.inf, 0]],
])
def test_unrepresentable_edges_and_nonfinite_input_raise_without_warnings(triangle):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ValueError):
            fit_plane_ransac(triangle, distance_threshold=1.0, max_iterations=5)


def test_equal_support_selects_orthogonal_least_squares_even_when_mae_is_worse():
    xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.5, 0.5, 0],
                    [0.2, 0.3, 0], [0.3, 0.2, 0], [0.4, 0.4, 0.08]])
    plane, mask = fit_plane_ransac(xyz, distance_threshold=0.1, max_iterations=50, seed=0)
    residuals = np.abs(xyz @ plane[:3] + plane[3])
    reference_rms = np.linalg.svd(xyz - xyz.mean(axis=0), compute_uv=False)[-1] / np.sqrt(len(xyz))
    assert mask.all()
    assert np.sqrt(np.mean(residuals ** 2)) == pytest.approx(reference_rms, abs=1e-12)
    assert residuals.mean() > np.abs(xyz[:, 2]).mean()


def test_local_optimization_accepts_three_improvements_and_stops_at_the_limit():
    # 四角对称，SVD 平面始终水平，高度等于该组内点的平均 Z。
    corners = [(-2, -2), (-2, 2), (2, -2), (2, 2)]
    layers = [(0.00, 1), (0.09, 3), (0.16, 2), (0.19, 2), (0.21, 3), (0.25, 4)]
    xyz = np.array([[x, y, z] for z, repeat in layers for _ in range(repeat) for x, y in corners])
    # 固定种子的唯一样本是 z=0 的三个角点。内点数应按 16→24→32→40 增长。
    plane, mask = fit_plane_ransac(xyz, distance_threshold=0.1, max_iterations=1, seed=17506)
    np.testing.assert_allclose(plane, [0, 0, 1, -0.12125], atol=1e-12)
    assert mask.sum() == 40
    np.testing.assert_array_equal(mask, (xyz[:, 2] >= 0.09) & (xyz[:, 2] <= 0.21))


def test_refinement_keeps_more_inliers_even_when_smaller_set_has_lower_rmse():
    corners = [(-2, -2), (-2, 2), (2, -2), (2, 2)]
    layers = [(0.00, 1), (-0.1, 1), (0.09, 13)]
    xyz = np.array([[x, y, z] for z, repeat in layers for _ in range(repeat) for x, y in corners])
    # 仍为 60 个点，此种子从 z=0 抽取。精化会丢失 z=-0.1 的四个支持点。
    plane, mask = fit_plane_ransac(xyz, distance_threshold=0.1, max_iterations=1, seed=17506)
    assert mask.all()
    np.testing.assert_allclose(plane, [0, 0, 1, 0], atol=1e-12)


def test_each_new_best_triggers_local_optimization_and_stable_fits_stop_early(monkeypatch):
    lower = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]
    upper = [[0, 0, 1], [3, 0, 1], [0, 3, 1], [3, 3, 1], [1, 1, 1], [2, 1, 1]]
    calls = []
    original_svd = np.linalg.svd

    def record_svd(centered, **kwargs):
        calls.append(len(centered))
        return original_svd(centered, **kwargs)

    monkeypatch.setattr(np.linalg, "svd", record_svd)
    # 两次抽样依次命中下层与上层，各层均为一个零残差水平面。
    plane, mask = fit_plane_ransac(lower + upper, distance_threshold=1e-6,
                                  max_iterations=2, seed=184)
    assert calls == [4, 6]
    np.testing.assert_allclose(plane, [0, 0, 1, -1], atol=1e-12)
    np.testing.assert_array_equal(mask, [False] * 4 + [True] * 6)


def test_previous_refinement_does_not_block_a_better_raw_sample_from_refinement():
    corners = [(-2, -2), (-2, 2), (2, -2), (2, 2)]
    layers = [(0, 3), (0.09, 1), (0.119, 2), (10, 4), (10.09, 1), (10.116, 4)]
    xyz = np.array([[x, y, z] for z, repeat in layers for _ in range(repeat) for x, y in corners])
    # 原始两次抽样分别命中 z=0 和 z=10，获得 16、20 票。
    # 第一个模型局部精化到 24 票。第二个也要获得精化机会，它能覆盖全部 36 个上层点。
    plane, mask = fit_plane_ransac(xyz, distance_threshold=0.1, max_iterations=2, seed=98949)
    expected = xyz[:, 2] >= 10
    assert expected.sum() == 36
    np.testing.assert_array_equal(mask, expected)
    np.testing.assert_allclose(plane, [0, 0, 1, -xyz[expected, 2].mean()], atol=1e-12)
