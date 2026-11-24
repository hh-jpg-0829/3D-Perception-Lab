import numpy as np
import pytest

from perception_lab.pointcloud.processing import (
    voxel_downsample, voxel_downsample_reference, voxel_downsample_with_inverse,
)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64])
def test_packed_centroids_and_inverse_match_three_column_unique(dtype):
    rng = np.random.default_rng(105)
    p = rng.integers(-10, 12, size=(300, 4)).astype(dtype)
    p.setflags(write=False)
    means, inverse = voxel_downsample_with_inverse(p, 3)
    _, expected = np.unique(np.floor(p[:, :3] / 3), axis=0, return_inverse=True)
    np.testing.assert_array_equal(inverse, expected)
    np.testing.assert_array_equal(means, voxel_downsample_reference(p, 3))
    np.testing.assert_array_equal(means, voxel_downsample(p, 3))


def test_sparse_voxel_grid_with_unrepresentable_key_volume_falls_back():
    p = np.array([[-2**61, 0, 0, 2], [2**61, 4, 0, 1], [-2**61, 0, 0, 4]])
    means, ids = voxel_downsample_with_inverse(p, 1)
    np.testing.assert_array_equal(ids, [0, 1, 0])
    np.testing.assert_array_equal(means, voxel_downsample_reference(p, 1))


def test_order_sensitive_sum_and_empty_inverse():
    p = np.zeros((6, 4))
    p[:, 3] = [2**54, 1, 1, -2**54, 2, 3]
    np.testing.assert_array_equal(voxel_downsample(p, 1), voxel_downsample_reference(p, 1))
    means, ids = voxel_downsample_with_inverse(p[:0], 0.2)
    assert means.shape == (0, 4) and ids.shape == (0,) and ids.dtype == np.intp
