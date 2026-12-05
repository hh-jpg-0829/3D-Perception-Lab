import numpy as np
import pytest

from perception_lab.evaluation.odometry import lidar_reference
from perception_lab.world_model.data import BEVGrid, anchor_frames, build_sample, rasterize, relative_from_anchor


GRID = BEVGrid(x=(-2.0, 2.0), y=(-2.0, 2.0), z=(-1.0, 1.0), resolution=0.5)


def test_continuous_windows_stop_at_gaps():
    ids = list(range(15)) + list(range(16, 32))
    assert anchor_frames(ids, [-3, -2, -1, 0], [1, 3, 5]) == [*range(3, 10), *range(19, 27)]
    assert anchor_frames(list(range(8)), [-3, -2, -1, 0], [1, 3, 5]) == []
    assert anchor_frames(list(range(8, 17)), [-3, -2, -1, 0], [1, 3, 5]) == [11]


@pytest.mark.parametrize("ids, history, future", [
    ([0, 0, 1], [-1, 0], [1]),
    ([-1, 0, 1], [-1, 0], [1]),
    ([0, 1, 2], [0, -1], [1]),
    ([0, 1, 2], [-1, 0], [0, 1]),
    ([0, 1, 2], [-1, 0], [1, 1]),
    ([0, 1, 2], [-1, 0], [1.5]),
])
def test_window_parameters_fail_closed(ids, history, future):
    with pytest.raises(ValueError):
        anchor_frames(ids, history, future)


@pytest.mark.parametrize("history,future", [
    ((0, 1), (1,)), ((0, 1, 0), (2,)), ((-1, -1, 0), (1,)),
    ((-1, 0), (-1, 1)), ((-1, 0), (0,)), ((0,), (1, 1)), ((0,), (2, 1)),
    ((False,), (1,)), ((0,), (1.0,)), ((), (1,)), ((0,), ()),
])
def test_public_sample_rejects_invalid_time_before_any_data_access(history, future):
    with pytest.raises(ValueError):
        build_sample(2, {}, {}, {}, GRID, history, future)
    with pytest.raises(ValueError):
        anchor_frames(range(5), history, future)


def test_negative_raw_frame_is_rejected_before_access():
    with pytest.raises(ValueError, match="start"):
        build_sample(0, {}, {}, {}, GRID, (-1, 0), (1,))


def test_half_open_edges_and_dynamic_duplicates():
    points = np.array([
        [-2, -2, -1, 0.3],
        [-2, -2, 0, 0.7],
        [2, 0, 0, 0.3],
        [0, 2, 0, 0.3],
        [0, 0, 1, 0.3],
        [1.75, 1.75, 0.0, 0.8],
        [0, 0, -1.001, 0.3],
    ])
    original = points.copy()
    occupancy, moving = rasterize(points, np.eye(4), GRID, np.array([False, True, True, True, True, False, True]))
    assert occupancy.dtype == moving.dtype == np.bool_
    np.testing.assert_array_equal(np.argwhere(occupancy), [[0, 0], [7, 7]])
    np.testing.assert_array_equal(np.argwhere(moving), [[0, 0]])
    np.testing.assert_array_equal(points, original)


def test_empty_scan_and_invalid_moving_shape():
    hits, diagnostic = rasterize(np.empty((0, 4)), np.eye(4), GRID)
    assert hits.shape == diagnostic.shape == GRID.shape
    assert not hits.any() and not diagnostic.any()
    with pytest.raises(ValueError, match="Moving mask"):
        rasterize(np.empty((2, 4)), np.eye(4), GRID, np.zeros(1, dtype=bool))


def test_anchor_conjugates_camera_extrinsics_and_handles_rotation():
    tr = np.array([[0, 0, 1, 0.2], [-1, 0, 0, -0.3], [0, -1, 0, 0.1], [0, 0, 0, 1]], dtype=float)
    cameras = np.tile(np.eye(4), (3, 1, 1))
    cameras[1] = np.array([[0, 0, 1, 0.2], [0, 1, 0, -0.3], [-1, 0, 0, 0.1], [0, 0, 0, 1]], dtype=float)
    cameras[2, :3, 3] = [0.75, -0.15, 0.25]
    lidar = lidar_reference(cameras, tr)
    query = np.array([0.45, -0.15, 0.3, 1.0])
    for frame in (0, 1, 2):
        world = cameras[frame] @ tr @ query
        expected = np.linalg.solve(cameras[1] @ tr, world)
        np.testing.assert_allclose(relative_from_anchor(lidar[1], lidar[frame]) @ query, expected, atol=1e-12)


def test_causal_history_independent_of_future_scan_pose_and_labels():
    poses = {i: np.eye(4) for i in range(3)}
    poses[0][0, 3], poses[2][0, 3] = -0.5, 0.5
    points = {frame: np.array([[0.75 - pose[0, 3], 0.1, 0.2, 1.0]]) for frame, pose in poses.items()}
    moving = {i: np.array([i == 2]) for i in range(3)}
    original = build_sample(1, points, poses, moving, GRID, (-1, 0), (1,))
    np.testing.assert_array_equal(original["history"][0], original["history"][1])
    np.testing.assert_array_equal(original["history"][0], original["future"][0])
    assert not original["history_dynamic"].any()
    assert original["dynamic"].sum() == 1
    points[2] = np.array([[1.25, 1.5, 0.2, 1.0]])
    poses[2][:3, 3] = [0.0, -0.25, 0.1]
    moving[2] = np.array([False])
    changed = build_sample(1, points, poses, moving, GRID, (-1, 0), (1,))
    np.testing.assert_array_equal(original["history"], changed["history"])
    np.testing.assert_array_equal(original["history_dynamic"], changed["history_dynamic"])
    assert not changed["dynamic"].any()
    assert not np.array_equal(original["future"], changed["future"])


def test_reject_fractional_grid_and_infinite_bounds():
    with pytest.raises(ValueError, match="whole BEV cells"):
        BEVGrid(x=(0, 2.1), y=(-2, 2), z=(-1, 1), resolution=0.5)
    with pytest.raises(ValueError, match="finite"):
        BEVGrid(x=(0, 2), y=(-2, np.inf), z=(-1, 1), resolution=0.5)
