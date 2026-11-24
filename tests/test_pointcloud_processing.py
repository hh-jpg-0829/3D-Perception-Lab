"""用已知坐标和强度的模拟点验证点云处理。"""

import numpy as np
import pytest

from perception_lab.pointcloud import crop_roi, crop_roi_mask, voxel_downsample


def test_roi_mask_preserves_closed_bounds_and_aligns_labels_with_original_rows():
    points = np.array([
        [9, 1, 1, 0], [0, 0, 0, 0.5], [0, 1, 4, 1],
        [2, 2, 2, 0.8], [0, 0, 0, 0.5], [1, -1, 1, 1],
    ], dtype=np.float32)
    points.flags.writeable = False
    labels = np.array([10, 40, 12, 48, 60, 19], dtype=np.uint32)
    lower, upper = (0, 0, 0), (2, 2, 2)
    mask = crop_roi_mask(points, lower, upper)
    assert mask.shape == (len(points),) and mask.dtype == np.bool_
    np.testing.assert_array_equal(np.flatnonzero(mask), [1, 3, 4])
    np.testing.assert_array_equal(labels[mask], [40, 48, 60])
    np.testing.assert_array_equal(crop_roi(points, lower, upper), points[mask])


@pytest.mark.parametrize("points", [np.empty((0, 4)), np.full((2, 4), 9.0)])
def test_roi_mask_returns_correct_length_when_no_rows_survive(points):
    mask = crop_roi_mask(points, [0, 0, 0], [1, 1, 1])
    assert mask.shape == (len(points),) and mask.dtype == np.bool_
    assert not mask.any()


@pytest.mark.parametrize("shape", [(4,), (0, 3), (2, 5)])
def test_roi_mask_rejects_invalid_cloud_shape(shape):
    with pytest.raises(ValueError, match="shape"):
        crop_roi_mask(np.zeros(shape), [0, 0, 0], [1, 1, 1])


def test_crop_roi_includes_both_boundaries_and_checks_all_three_axes():
    points = np.array(
        [
            [-1, -2, -3, 0.1],
            [3, 4, 5, 0.2],
            [0, 0, 0, 0.3],
            [-2, 0, 0, 0.4],
            [4, 0, 0, 0.4],
            [0, -3, 0, 0.5],
            [0, 5, 0, 0.5],
            [0, 0, -4, 0.6],
            [0, 0, 6, 0.6],
        ],
        dtype=np.float32,
    )
    original = points.copy()
    points.flags.writeable = False

    cropped = crop_roi(points, [-1, -2, -3], [3, 4, 5])

    np.testing.assert_array_equal(cropped, original[:3])
    np.testing.assert_array_equal(points, original)
    assert cropped.dtype == points.dtype
    assert not np.shares_memory(cropped, points)


def test_crop_roi_allows_a_zero_width_axis():
    points = np.array([[0, 1, 2, 0.5], [1, 1, 2, 0.5]], dtype=np.float32)

    cropped = crop_roi(points, [0, 0, 0], [0, 3, 3])

    np.testing.assert_array_equal(cropped, points[:1])


@pytest.mark.parametrize("bound_dtype", [np.float64, np.longdouble])
def test_crop_roi_compares_large_integer_points_to_floating_bounds_exactly(bound_dtype):
    limit = 2**53
    points = np.array(
        [[-limit - 1, 0, 0, 1], [-limit, 0, 0, 2], [limit, 0, 0, 3], [limit + 1, 0, 0, 4]],
        dtype=np.int64,
    )
    lower = np.array([-limit, 0, 0], dtype=bound_dtype)
    upper = np.array([limit, 0, 0], dtype=bound_dtype)

    np.testing.assert_array_equal(crop_roi(points, lower, upper), points[1:3])


def test_crop_roi_detects_reversed_mixed_integer_bounds_without_rounding():
    lower = np.array([2**63 + 1, 0, 0], dtype=np.uint64)
    upper = np.array([2**63 - 1, 0, 0], dtype=np.int64)

    with pytest.raises(ValueError, match="less than or equal"):
        crop_roi(np.empty((0, 4)), lower, upper)


@pytest.mark.parametrize(
    "points",
    [
        pytest.param(np.empty((0, 4), dtype=np.float32), id="empty-input"),
        pytest.param(np.array([[5, 0, 0, 0.5]], dtype=np.float32), id="no-point-in-roi"),
    ],
)
def test_crop_roi_returns_empty_array_with_four_columns(points):
    cropped = crop_roi(points, [0, 0, 0], [1, 1, 1])

    assert cropped.shape == (0, 4)
    assert cropped.dtype == np.float32


@pytest.mark.parametrize(
    ("lower", "upper", "message"),
    [
        pytest.param([0, 0], [1, 1, 1], "shape", id="bad-length"),
        pytest.param([0, 0, 0], [[1, 1, 1]], "shape", id="bad-dimensions"),
        pytest.param([2, 0, 0], [1, 1, 1], "less than or equal", id="reversed-axis"),
        pytest.param([0, np.nan, 0], [1, 1, 1], "finite", id="nan-bound"),
        pytest.param([0, 0, 0], [1, np.inf, 1], "finite", id="infinite-bound"),
    ],
)
def test_crop_roi_rejects_invalid_bounds(lower, upper, message):
    with pytest.raises(ValueError, match=message):
        crop_roi(np.zeros((1, 4)), lower, upper)


def test_voxel_downsample_averages_xyz_and_intensity_using_all_three_axes():
    points = np.array(
        [
            [1, 0, 0, 0.25],
            [0.25, 0.5, 0.75, 0.5],
            [0.75, 0.5, 0.25, 1.0],
            [0.5, 0.25, 0.5, 0.0],
            [0.5, 1, 0, 0.5],
            [0.5, 0, 1, 0.75],
        ],
        dtype=np.float32,
    )
    original = points.copy()
    points.flags.writeable = False
    expected = [[0.5, 1.25 / 3, 0.5, 0.5], points[5], points[4], points[0]]

    sampled = voxel_downsample(points, 1.0)

    np.testing.assert_allclose(sampled, expected)
    np.testing.assert_array_equal(points, original)
    assert sampled.shape == (4, 4)
    assert sampled.dtype == np.float32
    assert not np.shares_memory(sampled, points)


def test_voxel_downsample_uses_floor_for_negative_values_and_exact_faces():
    points = np.array(
        [
            [-1.25, 0, 0, 0.1],
            [-1.0, 0, 0, 0.25],
            [-0.25, 0, 0, 0.75],
            [0.0, 0, 0, 0.2],
            [0.75, 0, 0, 0.6],
            [1.0, 0, 0, 0.8],
        ]
    )

    sampled = voxel_downsample(points, 1.0)

    np.testing.assert_allclose(
        sampled, [[-1.25, 0, 0, 0.1], [-0.625, 0, 0, 0.5], [0.375, 0, 0, 0.4], [1, 0, 0, 0.8]]
    )


@pytest.mark.parametrize("face_number", [19, -3])
def test_voxel_downsample_separates_decimal_face_from_its_lower_neighbor(face_number):
    size = 0.3
    face = face_number * size
    points = np.zeros((3, 4))
    points[:, 0] = [np.nextafter(face, -np.inf), face, np.nextafter(face, np.inf)]
    points[:, 3] = [1, 3, 5]

    sampled = voxel_downsample(points, size)

    assert sampled.shape == (2, 4)
    np.testing.assert_array_equal(sampled[:, 3], [1, 4])


@pytest.mark.parametrize("first_x", [2**53, 2**63 - 2])
def test_voxel_downsample_keeps_large_neighboring_integer_cells_separate(first_x):
    points = np.array([[first_x, 0, 0, 1], [first_x + 1, 0, 0, 2]], dtype=np.int64)

    sampled = voxel_downsample(points, 1.0)

    assert sampled.shape == (2, 4)
    np.testing.assert_array_equal(sampled[:, 3], [1, 2])


def test_voxel_downsample_uses_exact_large_integer_size():
    size = 2**53 + 1
    points = np.array([[size - 1, 0, 0, 1], [size, 0, 0, 2]], dtype=np.int64)

    sampled = voxel_downsample(points, size)

    np.testing.assert_array_equal(sampled[:, 3], [1, 2])


def test_crop_roi_and_voxel_downsample_match_the_worked_example():
    points = np.array(
        [[-0.25, 0, 0, 0.8], [0.25, 0.25, 0, 0.2], [0.75, 0.75, 0, 0.6], [1.25, 0, 0, 1.0]]
    )

    cropped = crop_roi(points, [-0.5, 0, 0], [0.75, 1, 1])
    sampled = voxel_downsample(cropped, 1.0)

    np.testing.assert_array_equal(cropped, points[:3])
    np.testing.assert_allclose(sampled, [[-0.25, 0, 0, 0.8], [0.5, 0.5, 0, 0.4]])


def test_voxel_downsample_accepts_an_empty_roi():
    points = np.array([[5, 0, 0, 0.5]], dtype=np.float32)
    cropped = crop_roi(points, [0, 0, 0], [1, 1, 1])

    sampled = voxel_downsample(cropped, 0.5)

    assert sampled.shape == (0, 4)
    assert sampled.dtype == np.float32


@pytest.mark.parametrize(
    "size",
    [
        pytest.param(0.0, id="zero"),
        pytest.param(-1.0, id="negative"),
        pytest.param(np.nan, id="nan"),
        pytest.param(np.inf, id="infinite"),
        pytest.param([0.5], id="non-scalar"),
        pytest.param("0.5", id="non-numeric"),
    ],
)
def test_voxel_downsample_rejects_invalid_voxel_size(size):
    with pytest.raises(ValueError, match="positive, finite real scalar"):
        voxel_downsample(np.zeros((1, 4)), size)


def test_voxel_downsample_rejects_an_unrepresentable_voxel_index():
    with pytest.raises(ValueError, match="int64"):
        voxel_downsample(np.array([[100.0, 0, 0, 0.5]]), 1e-20)


def test_voxel_downsample_rejects_accumulation_overflow():
    points = np.array([[0, 0, 0, 1e308], [0.25, 0, 0, 1e308]], dtype=np.float64)

    with pytest.raises(ValueError, match="floating-point range"):
        voxel_downsample(points, 1.0)


def test_voxel_downsample_keeps_fractional_means_for_integer_clouds():
    sampled = voxel_downsample(np.array([[0, 0, 0, 1], [1, 0, 0, 2]]), 2)

    assert np.issubdtype(sampled.dtype, np.floating)
    np.testing.assert_allclose(sampled, [[0.5, 0, 0, 1.5]])
