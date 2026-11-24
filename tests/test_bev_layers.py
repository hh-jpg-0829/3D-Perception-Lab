"""用模拟行列索引和点属性验证 BEV 网格聚合。"""

import numpy as np
import pytest

from perception_lab.visualization import (
    bev_density_grid,
    bev_height_grid,
    bev_intensity_grid,
    map_points_to_bev,
)


def test_height_grid_uses_maximum_and_keeps_negative_heights():
    indices = np.array([[1, 0], [0, 2], [1, 0], [0, 1], [1, 0]])
    heights = np.array([-1.4, 1.25, -0.6, 0, -2.0], dtype=np.float32)
    indices.flags.writeable = False
    heights.flags.writeable = False

    grid = bev_height_grid(indices, heights, (2, 3))

    assert grid.dtype == np.float64
    np.testing.assert_allclose(
        grid, [[np.nan, 0, 1.25], [-0.6, np.nan, np.nan]], equal_nan=True
    )


def test_height_grid_empty_input_is_all_nan():
    grid = bev_height_grid(np.empty((0, 2), dtype=np.intp), [], (2, 3))

    assert grid.shape == (2, 3)
    assert grid.dtype == np.float64
    assert np.isnan(grid).all()


@pytest.mark.parametrize(
    ("indices", "shape", "message"),
    [
        ([[0]], (2, 3), "indices"),
        ([[0.0, 1.0]], (2, 3), "indices"),
        ([[-1, 0]], (2, 3), "outside"),
        ([[2, 0]], (2, 3), "outside"),
        ([[0, 3]], (2, 3), "outside"),
        ([[0, 1]], (2, 0), "grid_shape"),
        ([[0, 1]], (2.0, 3.0), "grid_shape"),
    ],
)
def test_height_grid_rejects_invalid_indices_or_shape(indices, shape, message):
    with pytest.raises(ValueError, match=message):
        bev_height_grid(indices, [0], shape)


@pytest.mark.parametrize("heights", [[], [[1]], [np.nan], [np.inf], ["0"]])
def test_height_grid_rejects_invalid_heights(heights):
    with pytest.raises(ValueError, match="heights"):
        bev_height_grid([[0, 0]], heights, (1, 1))


def test_intensity_grid_averages_repeated_cells_and_preserves_zero():
    indices = np.array([[1, 0], [0, 2], [1, 0], [0, 2], [1, 0], [0, 0]])
    intensities = np.array([0.2, 0, 0.6, 0, 0.4, 0.75], dtype=np.float32)
    intensities.flags.writeable = False

    grid = bev_intensity_grid(indices, intensities, (2, 3))

    assert grid.dtype == np.float64
    np.testing.assert_allclose(
        grid, [[0.75, np.nan, 0], [0.4, np.nan, np.nan]], equal_nan=True
    )


def test_intensity_grid_empty_input_is_all_nan():
    grid = bev_intensity_grid(np.empty((0, 2), dtype=np.intp), [], (2, 3))

    assert grid.shape == (2, 3)
    assert np.isnan(grid).all()


def test_intensity_grid_keeps_fractional_means_and_original_scale():
    grid = bev_intensity_grid([[0, 0], [0, 0]], [1, 2], (1, 1))

    np.testing.assert_array_equal(grid, [[1.5]])


@pytest.mark.parametrize("values", [[], [np.nan], [np.inf]])
def test_intensity_grid_rejects_invalid_values(values):
    with pytest.raises(ValueError, match="intensities"):
        bev_intensity_grid([[0, 0]], values, (1, 1))


def test_intensity_grid_rejects_float64_sum_overflow():
    with pytest.raises(ValueError, match="float64 range"):
        bev_intensity_grid([[0, 0], [0, 0]], [1e308, 1e308], (1, 1))


def test_density_grid_counts_duplicate_indices_and_empty_cells():
    indices = np.array([[1, 0], [0, 2], [1, 0], [1, 0], [0, 2]], dtype=np.uint32)
    indices.flags.writeable = False

    counts = bev_density_grid(indices, (2, 3))

    assert counts.dtype == np.int64
    np.testing.assert_array_equal(counts, [[0, 0, 2], [3, 0, 0]])
    assert counts.sum() == len(indices)


def test_density_grid_empty_input_returns_integer_zeros():
    counts = bev_density_grid(np.empty((0, 2), dtype=np.intp), (2, 3))

    assert counts.shape == (2, 3)
    assert counts.dtype == np.int64
    assert not counts.any()


def test_density_grid_counts_only_points_retained_by_mapping():
    points = np.array([[0, 0, 0, 0], [0.5, 0, 0, 0], [1.5, 0.5, 0, 0],
                       [2, 0, 0, 0], [0, 1, 0, 0], [-0.1, 0, 0, 0]])
    indices, valid, shape = map_points_to_bev(points, (0, 2), (0, 1), 1)
    counts = bev_density_grid(indices, shape)

    np.testing.assert_array_equal(counts, [[2, 1]])
    assert counts.sum() == valid.sum() == 3


@pytest.mark.parametrize("indices", [[[-1, 0]], [[0, 3]]])
def test_density_grid_rejects_out_of_range_indices(indices):
    with pytest.raises(ValueError, match="outside"):
        bev_density_grid(indices, (2, 3))
