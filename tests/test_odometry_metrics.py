"""Synthetic, analytically checkable tests for trajectory evaluation."""

import numpy as np
import pytest

from perception_lab.evaluation.odometry import error_stats, evaluate_segment, lidar_reference
from perception_lab.geometry import make_homogeneous_transform, rotation_x, rotation_z


def poses_at(xyz):
    trajectory = np.tile(np.eye(4), (len(xyz), 1, 1))
    trajectory[:, :3, 3] = xyz
    return trajectory


@pytest.mark.parametrize("layout", ["homogeneous", "kitti", "flat"])
def test_camera_window_to_lidar_includes_start_heading_and_sensor_lever_arm(layout):
    # The sensor is displaced 2 m in cam0 X and has a +90 degree yaw.
    # A +90 degree in-place camera turn moves the lidar origin (-2,+2) in the
    # initial camera, i.e. (+2,+2) in the initial lidar axes.
    tr = make_homogeneous_transform(rotation_z(np.pi / 2), [2, 0, 0])
    world_from_start = make_homogeneous_transform(rotation_x(-0.4), [7, 11, -3])
    turn = make_homogeneous_transform(rotation_z(np.pi / 2), [0, 0, 0])
    poses = np.stack((world_from_start, world_from_start @ turn))
    expected = make_homogeneous_transform(rotation_z(np.pi / 2), [2, 2, 0])
    if layout == "kitti":
        poses, tr = poses[:, :3], tr[:3]
    if layout == "flat":
        poses, tr = poses[:, :3].reshape(-1, 12), tr[:3].reshape(-1)
    poses.setflags(write=False)
    result = lidar_reference(poses, tr)
    np.testing.assert_array_equal(result[0], np.eye(4))
    np.testing.assert_allclose(result[1], expected, atol=1e-14)


def test_first_alignment_removes_arbitrary_world_frames_including_roll():
    track = poses_at([[0, 0, 0], [1, 0, 0], [2, 1, 0], [3, 1, 2]])
    track[2, :3, :3] = rotation_x(0.2)
    world_a = make_homogeneous_transform(rotation_x(0.6), [75, -54, 1])
    world_b = make_homogeneous_transform(rotation_z(1.2), [-98, 0, 32])
    scores = evaluate_segment(world_a @ track, world_b @ track)
    np.testing.assert_allclose(scores["ate_first"], 0, atol=2e-14)
    np.testing.assert_allclose(scores["ate_se3"], 0, atol=2e-14)
    np.testing.assert_allclose(scores["rpe"][1]["translation"], 0, atol=2e-14)
    np.testing.assert_allclose(scores["rpe"][1]["rotation"], 0, atol=2e-14)
    assert scores["reference_length_m"] == pytest.approx(1 + np.sqrt(2) + np.sqrt(5))


def test_no_scale_umeyama_keeps_factor_two_drift_on_a_bent_track():
    reference = poses_at([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    estimate = reference.copy()
    estimate[:, :3, 3] *= 2.0
    scores = evaluate_segment(estimate, reference)
    np.testing.assert_allclose(scores["ate_first"], [0, 1, np.sqrt(2), 1])
    np.testing.assert_allclose(scores["ate_se3"], np.sqrt(0.5))
    np.testing.assert_allclose(scores["se3_alignment"][:3, :3], np.eye(3))
    np.testing.assert_allclose(scores["se3_alignment"][:3, 3], [-0.5, -0.5, 0])


def test_fit_rotates_positions_without_changing_per_frame_headings_or_rpe():
    reference = poses_at([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 1]])
    estimate = reference.copy()
    estimate[:, :3, 3] = reference[:, :3, 3] @ rotation_z(np.pi / 2).T
    scores = evaluate_segment(estimate, reference)
    np.testing.assert_allclose(scores["ate_se3"], 0, atol=1e-14)
    assert np.max(scores["ate_first"]) > 1
    assert scores["rpe"][1]["translation"][0] == pytest.approx(np.sqrt(2))
    np.testing.assert_allclose(scores["rpe"][1]["rotation"], 0)


def test_rigid_alignment_cannot_reflect_an_asymmetric_tetrahedron():
    reference = poses_at([[0, 0, 0], [4, 0, 0], [0, 2, 0], [0, 0, 1]])
    mirrored = reference.copy()
    mirrored[:, 0, 3] *= -1
    result = evaluate_segment(mirrored, reference)
    assert np.linalg.det(result["se3_alignment"][:3, :3]) == pytest.approx(1)
    assert np.max(result["ate_se3"]) > 0.1


@pytest.mark.parametrize("length", [1, 2, 12])
def test_straight_track_cannot_determine_full_alignment_but_has_correct_rpe_counts(length):
    reference = poses_at(np.column_stack([np.arange(length), np.zeros((length, 2))]))
    estimate = reference.copy()
    estimate[:, 0, 3] *= 1.25
    scores = evaluate_segment(estimate, reference)
    assert scores["se3_alignment"] is scores["ate_se3"] is None
    for d in (1, 5, 10):
        errors = scores["rpe"][d]["translation"]
        assert errors.shape == (max(length - d, 0),)
        np.testing.assert_allclose(errors, 0.25 * d)


@pytest.mark.parametrize("angle_deg", [1e-7, 45, 179.999999, 180, -179])
def test_rpe_stationary_origin_returns_unsigned_rotation_in_degrees(angle_deg):
    reference = poses_at([[0, 0, 0], [0, 0, 0]])
    estimate = reference.copy()
    estimate[1, :3, :3] = rotation_z(np.deg2rad(angle_deg))
    errors = evaluate_segment(estimate, reference)["rpe"][1]
    assert errors["translation"][0] == 0
    assert errors["rotation"][0] == pytest.approx(abs(angle_deg), abs=1e-12)


def test_rotation_changes_relative_translation_even_when_world_positions_coincide():
    reference = poses_at([[0, 0, 0], [1, 0, 0], [2, 0, 0]])
    estimate = reference.copy()
    estimate[1:, :3, :3] = rotation_z(np.pi / 2)
    scores = evaluate_segment(estimate, reference, gaps=(1, 2))
    np.testing.assert_allclose(scores["ate_first"], 0)
    np.testing.assert_allclose(scores["rpe"][1]["translation"], [0, np.sqrt(2)])
    np.testing.assert_allclose(scores["rpe"][1]["rotation"], [90, 0])
    np.testing.assert_allclose(scores["rpe"][2]["rotation"], [90])


def test_failure_splits_two_segments_without_borrowing_reference_to_bridge_the_gap():
    reference = poses_at([[2, 0, 0], [3, 0, 0], [4, 0, 0], [5, 0, 0]])
    first = evaluate_segment(poses_at([[0, 0, 0], [1, 0, 0]]), reference[:2])
    second = evaluate_segment(poses_at([[0, 0, 0], [2, 0, 0]]), reference[2:])
    np.testing.assert_array_equal(first["rpe"][1]["translation"], [0])
    np.testing.assert_array_equal(second["rpe"][1]["translation"], [1])
    assert first["reference_length_m"] + second["reference_length_m"] == 2


def test_summary_denominators_and_linear_quantile():
    assert error_stats(None) == error_stats([])
    assert error_stats([]) == dict(count=0, mean=None, median=None, p95=None, rmse=None, max=None)
    assert error_stats([0, 2]) == pytest.approx(
        dict(count=2, mean=1, median=1, p95=1.9, rmse=np.sqrt(2), max=2))
    with pytest.raises(ValueError):
        error_stats([np.nan, 1.0])


@pytest.mark.parametrize("problem", ["empty", "nonfinite", "bad_shape", "reflection", "bottom", "length"])
def test_invalid_pose_inputs_rejected(problem):
    poses = poses_at([[0, 0, 0], [1, 0, 0]])
    other = poses.copy()
    if problem == "empty":
        other = other[:0]
    elif problem == "nonfinite":
        other[1, 0, 3] = np.inf
    elif problem == "bad_shape":
        other = np.zeros((3, 3))
    elif problem == "reflection":
        other[0, 0, 0] = -1
    elif problem == "bottom":
        other[1, 3, 0] = 2
    elif problem == "length":
        other = other[:1]
    with pytest.raises(ValueError):
        evaluate_segment(poses, other)


@pytest.mark.parametrize("gaps", [(0,), (1, 1), (True,), (2.5,)])
def test_rpe_gap_validation(gaps):
    poses = poses_at([[0, 0, 0]])
    with pytest.raises(ValueError, match="gaps"):
        evaluate_segment(poses, poses, gaps=gaps)
