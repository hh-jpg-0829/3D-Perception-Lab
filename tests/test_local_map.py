import numpy as np
import pytest

from perception_lab.geometry import make_homogeneous_transform, rotation_z
from perception_lab.mapping import accumulate_local_map


def test_scans_to_first_direction_rotation_intensity_and_counts():
    # First scan sees (2, 1); the second, facing 90° from an origin at (2, 0),
    # sees the same target directly ahead at (1, 0).
    scans = [np.array([[2., 1., 0., 0.2]]), np.array([[1., 0., 0., 0.8]])]
    poses = [np.eye(4), make_homogeneous_transform(rotation_z(np.pi / 2), [2., 0., 0.])]
    points, counts = accumulate_local_map(scans, [327, 328], poses, [0, 0], voxel_size=0.25)
    np.testing.assert_allclose(points, [[2., 1., 0., 0.5]])
    np.testing.assert_array_equal(counts, [2])
    np.testing.assert_array_equal(scans[1], [[1., 0., 0., 0.8]])


def test_count_weighted_by_input_rows_not_frames():
    a = np.array([[-0.8, 0., 0., 0.], [-0.6, 0., 0., 0.]])
    b = np.array([[-0.1, 0., 0., 0.9], [0.2, 0., 0., 0.1]])
    points, counts = accumulate_local_map([a, b], [0, 1], [np.eye(4)] * 2, [1, 1], voxel_size=1)
    np.testing.assert_allclose(points, [[-0.5, 0, 0, 0.3], [0.2, 0, 0, 0.1]])
    np.testing.assert_array_equal(counts, [3, 1])


def test_empty_observations_keep_map_shape():
    points, counts = accumulate_local_map([np.empty((0, 4))], [10], [np.eye(4)], [0], voxel_size=1)
    assert points.shape == (0, 4)
    assert counts.shape == (0,)


@pytest.mark.parametrize("ids,segments", [
    ([0, 2], [0, 0]), ([0, 0], [0, 0]), ([1, 2], [-1, -1]),
    ([1, 2], [0, 1]), ([1], [0]), ([1., 2.], [0, 0]),
])
def test_reject_frame_gaps_and_restarts(ids, segments):
    with pytest.raises(ValueError):
        accumulate_local_map([np.ones((1, 4))] * 2, ids, [np.eye(4)] * 2, segments, voxel_size=1)


@pytest.mark.parametrize("bad", ["wrong_origin", "scale", "nan", "reflection"])
def test_reject_invalid_or_unanchored_poses(bad):
    poses = np.stack([np.eye(4), np.eye(4)])
    if bad == "wrong_origin":
        poses[0, 0, 3] = 3
    else:
        poses[1, 0, 0] = {"scale": 2., "nan": np.nan, "reflection": -1.}[bad]
    with pytest.raises(ValueError):
        accumulate_local_map([np.ones((2, 4))] * 2, [0, 1], poses, [0, 0], voxel_size=1)
