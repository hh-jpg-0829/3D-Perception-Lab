"""Synthetic physical counterexamples for KITTI-coordinate ground segmentation."""

from dataclasses import replace

import numpy as np
import pytest

from perception_lab.pointcloud.ground import GroundConfig, segment_ground_piecewise, segment_ground_single


def surface(x_values, y_values, height):
    x, y = np.meshgrid(x_values, y_values)
    return np.column_stack((x.ravel(), y.ravel(), np.broadcast_to(height(x, y), x.shape).ravel()))


METHODS = [segment_ground_single, segment_ground_piecewise]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("size", [None, 0.25])
def test_wall_dominance_recovers_road(method, size):
    road = surface(np.linspace(-9, 34, 20), np.linspace(-6, 6, 10), lambda x, y: -1.75)
    y, z = np.meshgrid(np.linspace(-6, 6, 40), np.linspace(-1.45, 2, 20))
    wall = np.column_stack((np.full(y.size, 7.0), y.ravel(), z.ravel()))
    assert len(wall) == 4 * len(road)
    xyz = np.concatenate((wall, road))
    true = np.arange(len(xyz)) >= len(wall)
    for seed in (0, 7, 13):
        _, ground = method(xyz, seed=seed, config=GroundConfig(fit_voxel_size=size))
        iou = np.count_nonzero(ground & true) / np.count_nonzero(ground | true)
        assert iou >= 0.96


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("size", [None, 0.30])
def test_pure_wall_rejects_ground(method, size):
    y, z = np.meshgrid(np.linspace(-10, 10, 24), np.linspace(-2.3, 2, 14))
    xyz = np.column_stack((np.ones(y.size), y.ravel(), z.ravel()))
    planes, mask = method(xyz, config=GroundConfig(fit_voxel_size=size))
    assert mask.dtype == np.bool_ and not mask.any()
    if method is segment_ground_piecewise:
        assert all(segment.plane is None for segment in planes)
    else:
        assert planes is None


@pytest.mark.parametrize("size", [None, 0.30])
def test_far_ramp_uses_local_height_and_all_points_vote(size):
    xyz = surface(np.linspace(-10, 35, 91), np.linspace(-5, 5, 13),
                  lambda x, y: -2.12 + np.tan(np.deg2rad(6)) * np.maximum(x - 20, 0))
    segments, mask = segment_ground_piecewise(xyz, seed=5, config=GroundConfig(fit_voxel_size=size))
    assert all(segment.source == "local" for segment in segments)
    far = segments[2].plane
    assert -far[3] / far[2] < -2.3
    assert -2.3 <= -(27.5 * far[0] + far[3]) / far[2] <= -1.2
    np.testing.assert_allclose(np.rad2deg(np.arccos(far[2])), 6, atol=1e-6)
    assert np.any(xyz[:, 2] > -1.0)
    assert mask.all()


@pytest.mark.parametrize("method", METHODS)
def test_steep_thirty_degree_surface_rejected(method):
    xyz = surface(np.linspace(-8, 34, 36), np.linspace(-3, 3, 12),
                  lambda x, y: -1.73 + x * np.tan(np.deg2rad(30)))
    _, mask = method(xyz)
    assert not mask.any()


@pytest.mark.parametrize("method", METHODS)
def test_low_obstacles_remain_off_the_ground_in_original_order(method):
    road = surface(np.linspace(-9, 34, 40), np.linspace(-4, 4, 12), lambda x, y: -1.73)
    obstacle = road[::12] + [0, 0, 0.25]
    xyz = np.vstack((road, obstacle)).astype(np.float32)
    rng = np.random.default_rng(14)
    order = rng.permutation(len(xyz))
    xyz = xyz[order]
    xyz.setflags(write=False)
    _, mask = method(xyz, seed=31)
    np.testing.assert_array_equal(mask, order < len(road))
    np.testing.assert_array_equal(mask, method(xyz, seed=31)[1])


def test_global_seed_pool_shortage_retries_full_input_and_rejects_wrong_height():
    road = surface(np.linspace(-3, 3, 10), np.linspace(-3, 3, 10), lambda x, y: -1.73)
    cfg = GroundConfig(seed_z_max=-2.2)
    plane, mask = segment_ground_single(road, config=cfg)
    np.testing.assert_allclose(plane, [0, 0, 1, 1.73], atol=1e-12)
    assert mask.all()
    for shift in (-1.0, 1.0):
        assert segment_ground_single(road + [0, 0, shift], config=cfg)[0] is None


def test_discontinuous_middle_surface_falls_back_at_exact_segment_edges():
    xyz = surface(np.arange(-10, 36, 1), np.linspace(-3, 3, 8),
                  lambda x, y: np.where((x >= 5) & (x < 20), -1.45, -1.9))
    extra = [[-10.1, 0, -1.9], [35.1, 0, -1.9]]
    xyz = np.vstack((extra, xyz))
    segments, mask = segment_ground_piecewise(xyz)
    assert [seg.source for seg in segments] == ["local", "previous", "local"]
    np.testing.assert_array_equal(segments[0].plane, segments[1].plane)
    x = xyz[:, 0]
    np.testing.assert_array_equal(mask, ((x >= -10) & (x < 5)) | ((x >= 20) & (x <= 35)))


def test_sparse_near_and_far_segments_can_reuse_a_supported_plane():
    middle = surface(np.linspace(6, 19, 12), np.linspace(-4, 4, 8), lambda x, y: -1.6)
    xyz = np.vstack(([[0, 0, -1.6], [30, 0, -1.6], [32, 0, -0.7]], middle))
    segments, mask = segment_ground_piecewise(xyz)
    assert [seg.source for seg in segments] == ["global", "local", "previous"]
    np.testing.assert_array_equal(mask[:3], [True, True, False])
    assert mask[3:].all()


@pytest.mark.parametrize("method", METHODS)
def test_rejects_empty_without_ground_and_validates_inputs(method):
    for n in (0, 2, 29):
        _, mask = method(np.zeros((n, 3), dtype=np.float32))
        assert mask.shape == (n,) and mask.dtype == np.bool_ and not mask.any()
    for invalid in (np.zeros((5, 4)), np.full((3, 3), np.nan), np.zeros((1, 3), dtype=complex)):
        with pytest.raises(ValueError):
            method(invalid)
    for bad_seed in (-1, True, 1.5):
        with pytest.raises(ValueError):
            method(np.empty((0, 3)), seed=bad_seed)


@pytest.mark.parametrize("changes", [
    {"distance_threshold": 0.0}, {"min_support": 2}, {"max_iterations": False},
    {"max_tilt_deg": 90}, {"min_height": 0}, {"max_boundary_jump": -1},
    {"seed_z_max": np.nan},
    {"x_edges": (0, 1, 2)}, {"x_edges": (0, 3, 3, 4)}, {"x_edges": (0, 2, 3, np.inf)},
    {"fit_voxel_size": 0}, {"fit_voxel_size": -1}, {"fit_voxel_size": np.nan},
    {"fit_voxel_size": True},
])
def test_invalid_settings(changes):
    with pytest.raises(ValueError):
        replace(GroundConfig(), **changes)


@pytest.mark.parametrize("size", [None, 0.30])
def test_configured_edges_use_local_frame_and_clip_points(size):
    edges = (38.1, 43.1, 48.1, 53.1)
    xs = np.unique(np.r_[np.arange(38.1, 53.1, .45), edges])
    xyz = surface(xs, np.arange(-3., 3.1, .5), lambda x, y: -1.72)
    xyz = np.vstack(([[38.09, 0, -1.72], [53.11, 0, -1.72]], xyz))
    segs, mask = segment_ground_piecewise(xyz, config=GroundConfig(x_edges=list(edges), fit_voxel_size=size))
    assert [s.source for s in segs] == ["local"] * 3
    np.testing.assert_array_equal(mask, np.arange(len(xyz)) >= 2)


def test_voxel_centroid_model_classifies_each_original_return_in_its_input_order():
    road = surface(np.arange(-9., 35., .5), np.arange(-3., 3.1, .5), lambda x, y: -1.75)
    obstacle = road[::13] + [0.01, 0.01, 0.18]  # shares a voxel with a ground point
    raw = np.vstack((road, road, road, obstacle))
    order = np.random.default_rng(9).permutation(len(raw))
    raw = raw[order].astype(np.float32)
    raw.setflags(write=False)
    config = GroundConfig(fit_voxel_size=.5)
    segs, mask = segment_ground_piecewise(raw, config=config)
    assert mask.shape == (len(raw),) and mask.dtype == bool
    np.testing.assert_array_equal(mask, order < 3*len(road))
    assert all(seg.source == "local" for seg in segs)


def test_voxelized_sparse_fit_falls_back_and_gates_discontinuous_surface():
    xs = np.r_[np.arange(5.11, 14.11, .4), np.arange(14.11, 20.11, .4)]
    ground = surface(xs, np.arange(-3., 3., .4), lambda x, y: np.where(x < 14.11, -1.9, -1.35))
    raw = np.vstack(([.1, 0, -1.9], ground, [20.11, 0, -1.9]))
    config = GroundConfig(x_edges=(0.1, 5.11, 14.11, 20.11), fit_voxel_size=.5)
    segments, mask = segment_ground_piecewise(raw, config=config)
    assert [s.source for s in segments] == ["global", "local", "previous"]
    np.testing.assert_array_equal(mask, raw[:, 2] < -1.8)
