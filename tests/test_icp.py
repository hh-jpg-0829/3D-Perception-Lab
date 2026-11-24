"""Synthetic ICP geometry, observability and status contracts."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from perception_lab.pointcloud.icp import _rigid_increment, icp_point_to_point


def known_transform():
    result = np.eye(4)
    result[:3, :3] = Rotation.from_rotvec([0.012, -0.025, 0.038]).as_matrix()
    result[:3, 3] = [0.09, -0.04, 0.06]
    return result


def apply(transform, points):
    return points @ transform[:3, :3].T + transform[:3, 3]


def test_known_current_to_previous_transform_with_gated_outliers_and_no_mutation():
    rng = np.random.default_rng(7)
    current = rng.uniform(-4, 4, (150, 3)).astype(np.float32)
    truth = known_transform()
    previous = apply(truth, current)
    rng.shuffle(previous)
    current = np.vstack((current, np.full((10, 3), 100, dtype=np.float32)))
    current.setflags(write=False)
    previous.setflags(write=False)
    pose, info = icp_point_to_point(current, previous, max_dist=0.55)
    assert pose.dtype == np.float64
    np.testing.assert_allclose(pose, truth, atol=1e-12)
    assert info["usable"] and info["converged"] and info["status"] == "converged"
    assert info["correspondences"] == 150
    assert info["fitness"] == pytest.approx(150 / 160)
    assert info["rmse"] < 1e-12


def test_initial_pose_is_left_composed_not_overwritten():
    source = np.random.default_rng(11).normal(size=(100, 3))
    guess = np.eye(4)
    guess[:3, :3] = Rotation.from_rotvec([0, 0, 0.7]).as_matrix()
    guess[:3, 3] = [8, 1, 0]
    truth = known_transform() @ guess
    target = apply(truth, source)
    guess.setflags(write=False)
    pose, info = icp_point_to_point(source, target, guess, max_dist=0.8)
    assert info["usable"]
    np.testing.assert_allclose(pose, truth, atol=1e-10)
    _, no_init = icp_point_to_point(source, target, max_dist=0.8)
    assert no_init["status"] == "insufficient_pairs"


def test_planar_noncollinear_matches_constrain_proper_rotation():
    xy = np.array([[0, 0], [0, 2], [1, 0], [2, 0], [1.5, 1.5], [2.5, 2.5]])
    points = np.column_stack((xy, np.zeros(len(xy))))
    truth = known_transform()
    pose, info = icp_point_to_point(points, apply(truth, points), max_dist=0.3)
    assert info["status"] == "converged"
    np.testing.assert_allclose(pose, truth, atol=1e-12)


def test_mirrored_pair_solution_rotates_without_reflection():
    source = np.random.default_rng(20).normal(size=(60, 3)) * [3.0, 2.0, 0.4]
    target = source * [-1, 1, 1] + [2, 4, 1]
    transform = _rigid_increment(source, target)
    assert np.linalg.det(transform[:3, :3]) == pytest.approx(1)
    np.testing.assert_allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-12)
    # For a reflection, the optimal proper rotation leaves 4 * sigma_min squared error.
    covariance = (source - source.mean(0)).T @ (target - target.mean(0))
    sigma_min = np.linalg.svd(covariance, compute_uv=False)[-1]
    assert np.sum((apply(transform, source) - target) ** 2) == pytest.approx(4 * sigma_min)


@pytest.mark.parametrize("target,source", [
    (np.empty((0, 3)), np.ones((8, 3))), (np.ones((8, 3)), np.empty((0, 3))),
    (np.zeros((8, 3)), np.full((8, 3), 10)),
])
def test_zero_correspondences_cannot_advance_odometry(target, source):
    pose, info = icp_point_to_point(source, target)
    np.testing.assert_array_equal(pose, np.eye(4))
    assert info == {"status": "insufficient_pairs", "usable": False, "converged": False,
                    "iterations": 0, "correspondences": 0, "fitness": 0.0, "rmse": None}


@pytest.mark.parametrize("points", [np.zeros((10, 3)), np.arange(30).reshape(10, 3)])
def test_repeated_or_collinear_pairs_are_unobservable_even_at_zero_residual(points):
    _, info = icp_point_to_point(points, points)
    assert info["status"] == "degenerate" and not info["usable"]
    assert info["fitness"] == 1 and info["rmse"] == 0


def test_max_dist_includes_boundary_and_excludes_next_representable_value():
    xy = np.array([[0, 0], [0, 4], [4, 0], [4, 4], [8, 0], [8, 8]])
    points = np.column_stack((xy, np.zeros(len(xy))))
    for z, expected_count in [(1.0, 6), (np.nextafter(1.0, np.inf), 0)]:
        target = points + [0, 0, z]
        pose, info = icp_point_to_point(points, target, max_dist=1.0)
        assert info["correspondences"] == expected_count
        if expected_count:
            np.testing.assert_allclose(pose[:3, 3], [0, 0, 1], atol=1e-12)


def test_iteration_limited_pose_usable_and_reports_recomputed_nearest_rmse():
    rng = np.random.default_rng(27)
    source = rng.normal(size=(50, 3))
    target = apply(known_transform(), source) + rng.normal(0, 0.01, source.shape)
    pose, info = icp_point_to_point(source, target, max_iterations=1)
    assert info["status"] == "max_iterations" and info["usable"] and not info["converged"]
    assert info["iterations"] == 1
    dists = np.linalg.norm(apply(pose, source)[:, None] - target[None, :], axis=2).min(axis=1)
    good = dists <= 1.25
    assert info["rmse"] == pytest.approx(np.sqrt(np.mean(dists[good] ** 2)))
    assert info["correspondences"] == np.count_nonzero(good)


@pytest.mark.parametrize("kwargs", [
    {"source": np.ones((3, 4))}, {"target": [[0, np.nan, 0]]}, {"target": [["1", "1", "1"]]},
    {"init_transform": np.diag([-1, 1, 1, 1])}, {"init_transform": np.eye(3)},
    {"max_dist": 0}, {"max_dist": np.inf}, {"translation_tol": -1},
    {"rotation_tol": None}, {"rmse_tol": np.nan}, {"max_iterations": True}, {"min_pairs": 2},
])
def test_invalid_cloud_transform_or_configuration_rejected(kwargs):
    args = {"source": np.eye(3), "target": np.eye(3), **kwargs}
    with pytest.raises(ValueError):
        icp_point_to_point(**args)
