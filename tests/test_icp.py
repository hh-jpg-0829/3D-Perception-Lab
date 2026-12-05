"""Synthetic ICP geometry, observability and status contracts."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from perception_lab.pointcloud.icp import (
    _rigid_increment, estimate_normals, icp_point_to_plane, icp_point_to_point,
)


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


def plane_scene():
    """Finite patches on a ground plane and two vertical perpendicular walls."""
    a, b = np.meshgrid(np.linspace(-1.4, 1.4, 17), np.linspace(-1.4, 1.4, 17))
    a, b = a.ravel(), b.ravel()
    ground = np.column_stack((a, b, np.full_like(a, -2.0)))
    wall_x = np.column_stack((np.full_like(a, 4.0), a, b))
    wall_y = np.column_stack((a, np.full_like(a, 4.0), b))
    return np.vstack((ground, wall_x, wall_y)), np.repeat(np.eye(3)[[2,0,1]], len(a), axis=0)


def test_pca_recovers_three_surface_normals():
    xyz, truth = plane_scene()
    xyz.setflags(write=False)
    normals, valid = estimate_normals(xyz, k=10)
    assert normals.dtype == np.float64 and normals.shape == xyz.shape
    assert valid.dtype == np.bool_ and valid.shape == (len(xyz),)
    assert valid.mean() > .95  # slightly anisotropic boundary neighbourhoods may be rejected
    np.testing.assert_allclose(abs((normals[valid] * truth[valid]).sum(axis=1)), 1, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(normals[valid], axis=1), 1, atol=1e-12)


@pytest.mark.parametrize("points,k", [
    (np.empty((0,3)),10), (np.eye(3),10), (np.zeros((10,3)),10),
    (np.arange(30).reshape(10,3),10), (np.vstack((np.eye(3),-np.eye(3))),6),
])
def test_pca_excludes_unsupported_linear_and_isotropic_neighborhoods(points, k):
    normals, valid = estimate_normals(points,k=k,min_planarity=0)
    assert not np.any(valid) and not np.any(normals)


@pytest.mark.parametrize("omega,translation", [
    ([.008,-.01,.018],[.04,-.02,.035]), ([.13,-.12,.22],[.56,-.32,.43]),
])
def test_point_plane_recovers_three_surface_transform_from_identity(omega, translation):
    target, _ = plane_scene()
    expected = np.eye(4)
    expected[:3,:3] = Rotation.from_rotvec(omega).as_matrix()
    expected[:3,3] = translation
    source = (target - expected[:3,3]) @ expected[:3,:3]
    source.setflags(write=False)
    target.setflags(write=False)
    pose, info = icp_point_to_plane(source,target)
    assert info["converged"] and info["usable"]
    assert info["point_to_plane_rmse"] < 1e-10 and info["fitness"] == 1.0
    np.testing.assert_allclose(pose,expected,rtol=0,atol=1e-10)
    np.testing.assert_allclose(pose[:3,:3].T @ pose[:3,:3], np.eye(3), atol=1e-13,rtol=0)
    assert np.linalg.det(pose[:3,:3]) == pytest.approx(1,abs=1e-13)


def test_normals_sign_and_invalid_nearest_target_do_not_change_solution():
    target, normals = plane_scene()
    transform = known_transform()
    current = (target-transform[:3,3]) @ transform[:3,:3]
    normal_sign = np.random.default_rng(37).choice([-1.,1.],len(normals))[:,None]
    signed = normals * normal_sign
    stacked = np.vstack((target,current))
    spec = (np.vstack((signed,np.zeros_like(signed))), np.repeat([True,False],len(target)))
    # The invalid targets coincide with the source before the first update.
    ref, clean_info = icp_point_to_plane(current,target,target_normals=normals)
    actual, info = icp_point_to_plane(current,stacked,target_normals=spec)
    assert info["converged"] and info["iterations"] == clean_info["iterations"]
    np.testing.assert_allclose(actual,ref,atol=1e-13,rtol=0)
    np.testing.assert_allclose(ref,transform,atol=1e-10)


def test_single_plane_cannot_determine_tangent_slip_even_with_large_damping():
    target, normals = plane_scene()
    floor = normals[:,2] == 1
    initial = np.eye(4)
    initial[:2,3] = [.35,.40]
    initial.setflags(write=False)
    pose, info = icp_point_to_plane(target[floor],target[floor],initial,
                                    target_normals=normals[floor],damping=1.)
    assert (info["status"],info["usable"],info["iterations"]) == ("ill_conditioned",False,0)
    assert info["point_to_plane_rmse"] == 0 and info["fitness"] == 1
    np.testing.assert_array_equal(pose,initial)


def test_nearly_parallel_normals_are_rejected_before_regularization():
    xyz = np.random.default_rng(23).uniform(-2,2,(70,3))
    normals = np.column_stack((1e-6*xyz[:,:2],np.ones(len(xyz))))
    _, info = icp_point_to_plane(xyz,xyz,target_normals=normals,damping=1)
    assert info["status"] == "ill_conditioned" and not info["usable"]


@pytest.mark.parametrize("scenario", ["no_overlap","no_valid_normals","empty_source","too_few"])
def test_point_plane_insufficient_pairs_not_usable(scenario):
    target, normals = plane_scene()
    source = target.copy()
    if scenario == "no_overlap":
        source += 100
    elif scenario == "no_valid_normals":
        normals[:] = 0
    elif scenario == "empty_source":
        source = source[:0]
    else:
        source = source[:4]
    pose, info = icp_point_to_plane(source,target,target_normals=normals)
    assert info["status"] == "insufficient_pairs" and not info["usable"]
    assert info["correspondences"] == (4 if scenario == "too_few" else 0)
    np.testing.assert_array_equal(pose,np.eye(4))


def test_plane_distance_gate_is_closed():
    xy = np.array([[0,0],[0,4],[4,0],[4,4],[8,0],[8,8]])
    points = np.column_stack((xy,np.zeros(len(xy))))
    normals = np.tile([0,0,1],(len(points),1))
    for z,count in ((1.0,6),(np.nextafter(1.,np.inf),0)):
        _,info = icp_point_to_plane(points,points+[0,0,z],target_normals=normals,max_dist=1.)
        assert info["correspondences"] == count


def test_point_plane_limited_iteration_reports_final_normal_residuals():
    target, normals = plane_scene()
    pose = known_transform()
    src = (target-pose[:3,3]) @ pose[:3,:3]
    fitted, info = icp_point_to_plane(src,target,target_normals=normals,max_iterations=1)
    final = apply(fitted,src)
    # The patches are separated; all neighbours of a source row lie on its own plane.
    normal_rms = np.sqrt(np.mean(np.sum((target-final)*normals,axis=1)**2))
    assert info["status"] == "max_iterations" and info["usable"] and not info["converged"]
    assert info["point_to_plane_rmse"] == pytest.approx(normal_rms,abs=1e-13)
    np.testing.assert_allclose(fitted[:3,:3].T @ fitted[:3,:3],np.eye(3),atol=1e-13)


@pytest.mark.parametrize("kwargs", [
    {"k":2}, {"k":3.5}, {"min_planarity":-1}, {"min_planarity":1.01},
])
def test_normal_estimation_settings_validated(kwargs):
    with pytest.raises(ValueError):
        estimate_normals(np.eye(3),**kwargs)


@pytest.mark.parametrize("kwargs", [
    {"damping":-1}, {"min_pairs":5}, {"max_iterations":0}, {"rotation_tol":None},
    {"target_normals":(np.eye(3),np.ones(3))}, {"target_normals":np.zeros((2,3))},
])
def test_point_plane_settings_and_normals_validated(kwargs):
    with pytest.raises(ValueError):
        icp_point_to_plane(np.eye(3),np.eye(3),**kwargs)
