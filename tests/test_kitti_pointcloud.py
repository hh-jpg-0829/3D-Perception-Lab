from struct import pack

import numpy as np
import pytest

from perception_lab.pointcloud import (
    get_point_cloud_info,
    load_kitti_bin,
    validate_point_cloud,
)


def test_load_kitti_bin_reads_simulated_records(tmp_path):
    path = tmp_path / "simulated_points.bin"
    raw_bytes = pack("<8f", 1, -2, 3, 0.25, -4, 5, 0, 0.75)
    path.write_bytes(raw_bytes)

    points = load_kitti_bin(path)

    assert points.shape == (2, 4)
    assert points.dtype == np.dtype("float32")
    np.testing.assert_array_equal(points, [[1, -2, 3, 0.25], [-4, 5, 0, 0.75]])
    assert path.read_bytes() == raw_bytes


def test_load_kitti_bin_rejects_empty_file(tmp_path):
    path = tmp_path / "simulated_empty.bin"
    path.write_bytes(b"")

    with pytest.raises(ValueError, match="empty"):
        load_kitti_bin(path)


@pytest.mark.parametrize(
    "raw_bytes",
    [
        pytest.param(pack("<3f", 1, 2, 3), id="missing-float"),
        pytest.param(pack("<4f", 1, 2, 3, 4) + b"\x00", id="trailing-byte"),
    ],
)
def test_load_kitti_bin_rejects_invalid_file_length(tmp_path, raw_bytes):
    path = tmp_path / "simulated_bad_length.bin"
    path.write_bytes(raw_bytes)

    with pytest.raises(ValueError, match="multiple of 16"):
        load_kitti_bin(path)


@pytest.mark.parametrize(
    ("column", "value"),
    [
        pytest.param(3, np.nan, id="nan-intensity"),
        pytest.param(0, np.inf, id="positive-inf-x"),
        pytest.param(2, -np.inf, id="negative-inf-z"),
    ],
)
def test_load_kitti_bin_rejects_nonfinite_values(tmp_path, column, value):
    path = tmp_path / "simulated_nonfinite.bin"
    point = [1, 2, 3, 0.25]
    point[column] = value
    path.write_bytes(pack("<4f", *point))

    with pytest.raises(ValueError, match="NaN or Inf"):
        load_kitti_bin(path)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_point_cloud_info_reports_channel_ranges_without_mutating_points(dtype):
    points = np.array([[1, -2, 3, 0.25], [-4, 5, 0, 0.75]], dtype=dtype)
    original = points.copy()
    points.flags.writeable = False

    assert validate_point_cloud(points) is None
    assert get_point_cloud_info(points) == {
        "num_points": 2,
        "shape": (2, 4),
        "dtype": np.dtype(dtype).name,
        "x_range": (-4.0, 1.0),
        "y_range": (-2.0, 5.0),
        "z_range": (0.0, 3.0),
        "intensity_range": (0.25, 0.75),
    }
    np.testing.assert_array_equal(points, original)
    assert not points.flags.writeable


@pytest.mark.parametrize("shape", [(4,), (2, 3), (2, 4, 1)])
def test_validate_point_cloud_rejects_invalid_shape(shape):
    with pytest.raises(ValueError, match="shape"):
        validate_point_cloud(np.zeros(shape))


def test_validate_point_cloud_rejects_empty_array():
    with pytest.raises(ValueError, match="empty"):
        validate_point_cloud(np.empty((0, 4)))


def test_validate_point_cloud_rejects_non_numeric_dtype():
    with pytest.raises(TypeError, match="real numeric dtype"):
        validate_point_cloud(np.full((2, 4), "0"))
