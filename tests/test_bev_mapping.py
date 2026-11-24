"""用模拟 XYZI 点云验证 BEV 坐标、边界和空输入。"""

import numpy as np
import pytest

from perception_lab.visualization import map_points_to_bev


def test_maps_x_to_columns_and_y_to_rows_in_input_order():
    points = np.array([[-1, 10, 0, 0], [0.4, 11.2, 2, 0.2], [1.8, 10.2, -1, 0.9],
                       [0, 11, 9, 1], [0.4, 11.2, -2, 0.7]], dtype=np.float32)
    original = points.copy()
    points.flags.writeable = False

    indices, valid, shape = map_points_to_bev(points, (-1, 2), (10, 12), 1.0)

    assert shape == (2, 3)
    assert indices.dtype == np.intp
    assert valid.dtype == np.bool_
    np.testing.assert_array_equal(indices, [[0, 0], [1, 1], [0, 2], [1, 1], [1, 1]])
    np.testing.assert_array_equal(valid, [True, True, True, True, True])
    np.testing.assert_array_equal(points, original)


def test_lower_bounds_are_inclusive_and_upper_bounds_are_exclusive():
    points = np.array([[-1, 10, 0, 0], [2, 11, 0, 0], [0, 12, 0, 0], [-1.1, 11, 0, 0],
                       [0, 9.9, 0, 0], [1.99, 11.99, 0, 0], [2.1, 12.1, 0, 0]])

    indices, valid, shape = map_points_to_bev(points, (-1, 2), (10, 12), 1.0)

    assert shape == (2, 3)
    np.testing.assert_array_equal(valid, [True, False, False, False, False, True, False])
    np.testing.assert_array_equal(indices, [[0, 0], [1, 2]])


@pytest.mark.parametrize(
    "points",
    [
        pytest.param(np.empty((0, 4), dtype=np.float32), id="empty-input"),
        pytest.param(np.array([[2, -1, 0, 0], [3, 3, 0, 0]]), id="all-outside"),
    ],
)
def test_no_valid_points_keep_grid_shape_and_mask_length(points):
    indices, valid, shape = map_points_to_bev(points, (0, 2), (0, 1), 1.0)

    assert shape == (1, 2)
    assert indices.shape == (0, 2)
    assert indices.dtype == np.intp
    assert valid.shape == (len(points),)
    assert not valid.any()


def test_nondivisible_spans_keep_partial_last_cells():
    points = np.array([[2.24, 1.24, 0, 0], [2.25, 0, 0, 0], [0, 1.25, 0, 0]])

    indices, valid, shape = map_points_to_bev(points, (0, 2.25), (0, 1.25), 1.0)

    assert shape == (2, 3)
    np.testing.assert_array_equal(valid, [True, False, False])
    np.testing.assert_array_equal(indices, [[1, 2]])


def test_decimal_bounds_do_not_add_a_spurious_column():
    points = np.array([[0.1, 0, 0, 0], [np.nextafter(0.4, -np.inf), 0, 0, 0], [0.4, 0, 0, 0]])

    indices, valid, shape = map_points_to_bev(points, (0.1, 0.4), (0, 1), 0.1)

    assert shape == (10, 3)
    np.testing.assert_array_equal(valid, [True, True, False])
    np.testing.assert_array_equal(indices, [[0, 0], [0, 2]])


def test_floating_point_neighbors_land_on_correct_sides_of_grid_faces():
    points = np.array([[np.nextafter(0.0, -np.inf), 0, 0, 0], [0, 0, 0, 0],
                       [np.nextafter(1.0, -np.inf), 0, 0, 0], [1, 0, 0, 0]])

    indices, valid, shape = map_points_to_bev(points, (-1, 1), (-1, 1), 0.5)

    assert shape == (4, 4)
    np.testing.assert_array_equal(valid, [True, True, True, False])
    np.testing.assert_array_equal(indices, [[2, 1], [2, 2], [2, 3]])


@pytest.mark.parametrize("x_range", [(1, 1), (2, 1), (0, np.inf), (0, 1, 2), ("0", "1")])
def test_rejects_invalid_intervals(x_range):
    with pytest.raises(ValueError, match="x_range"):
        map_points_to_bev(np.empty((0, 4)), x_range, (0, 1), 1.0)


@pytest.mark.parametrize("resolution", [0, -1, np.nan, np.inf, [0.5]])
def test_rejects_invalid_resolution(resolution):
    with pytest.raises(ValueError, match="resolution"):
        map_points_to_bev(np.empty((0, 4)), (0, 1), (0, 1), resolution)


def test_rejects_grid_dimensions_that_overflow_integer_indices():
    with pytest.raises(ValueError, match="integer indexing range"):
        map_points_to_bev(np.empty((0, 4)), (0, 1), (0, 1), 1e-30)


@pytest.mark.parametrize("lower, upper", [(2**53, 2**53 + 4), (2**53 + 2, 2**53 + 4)])
@pytest.mark.parametrize("dtype", [np.int64, np.float64])
def test_rejects_grid_faces_that_collapse_at_large_local_origin(lower, upper, dtype):
    p = np.array([[lower, 0, 0, 0]], dtype=dtype)
    with pytest.raises(ValueError, match="grid faces"):
        map_points_to_bev(p, (dtype(lower), dtype(upper)), (0, 1), 1)


def test_does_not_round_integer_point_across_exclusive_boundary():
    origin = 2**53
    p = np.array([[origin + 3, 0, 0, 0]], dtype=np.int64)
    with pytest.raises(ValueError, match="lose precision"):
        map_points_to_bev(p, (origin, origin + 4), (0, 1), 4.0)


def test_representable_large_integral_coordinates_still_map():
    origin = 2**53
    p = np.array([[origin, 0, 0, 0], [origin + 2, 0, 0, 0], [origin + 4, 0, 0, 0]])
    indices, valid, shape = map_points_to_bev(p, (origin, origin + 4), (0, 1), 2.0)

    assert shape == (1, 2)
    np.testing.assert_array_equal(valid, [True, True, False])
    np.testing.assert_array_equal(indices, [[0, 0], [0, 1]])
