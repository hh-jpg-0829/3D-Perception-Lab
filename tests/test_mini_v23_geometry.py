"""Synthetic nuScenes ego-frame obstacle supervision and recovery-height regression."""

import numpy as np

from perception_lab.world_model.mini_geometry import GRID, cells, clearance_free, lidar_features, radar_features
from scripts.mini_v23_gate import synthetic_shadow


def test_car_blocks_ground_ray_and_shadow_remains_unknown():
    assert all(synthetic_shadow(None).values())


def test_obstacle_slab_and_recovery_heights_have_different_support():
    # The point below the BEV band is still a valid 3-D reconstruction reference.
    xyz = np.array([[4., 0., -.5], [5., 0., .29], [6., 0., .3],
                    [7., 0., 3.499], [8., 0., 3.5], [9., 0., -.51]])
    assert cells(xyz)[0].tolist() == [0, 1, 2, 3]
    rows, ij = cells(xyz, z_bounds=GRID.z)
    assert rows.tolist() == [2, 3]
    radar = np.array([[4., 2., 0., 20., 1., 0.]])
    assert radar_features(radar)[0].sum() == 1
    p = np.column_stack([xyz, np.ones(len(xyz))])
    features, _ = lidar_features(p, np.eye(4), 1, None)
    assert features[0].sum() == len(ij)
    np.testing.assert_array_equal(features[0, ij[:, 0], ij[:, 1]], [1., 1.])
    np.testing.assert_array_equal(features[3] > 0, features[0].astype(bool))


def test_reject_self_echo_about_emitting_sensor_not_anchor_origin():
    pose = np.eye(4)
    pose[:3, 3] = [12.2, 2.6, 1.84]
    p = np.array([[.01, 0., 0., 1.], [1.499, 0., 0., 1.],
                  [1.5, 0., 0., 1.], [6., 0., -.9, 1.]])
    snapshot = p.copy()
    features, _ = lidar_features(p, pose, 1, None)
    np.testing.assert_array_equal(p, snapshot)
    assert features[0].sum() == 2
    assert features[0, 48, 90] == 0
    assert features[0, 54, 90] == 1


def test_lower_layers_are_evidence_and_hits_take_precedence():
    occ = np.array([[False, False, False, True]])
    seen = np.array([[[True, False, False], [True, True, False],
                      [False, False, True], [True, True, True]]])
    np.testing.assert_array_equal(clearance_free(occ, seen), [[True, True, False, False]])
    np.testing.assert_array_equal(clearance_free(occ, seen, "both_lower_two"), [[False, True, False, False]])
