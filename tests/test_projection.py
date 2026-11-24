"""Synthetic calibrated cameras and known point correspondences."""

import numpy as np
import pytest

from perception_lab.fusion import (
    Calibration, perturb_calibration, pixel_displacements, project_lidar, read_odometry_calibration,
)


P2 = np.column_stack((np.eye(3), np.zeros(3)))
TR = np.array([[0., -1, 0, 2], [1, 0, 0, 1], [0, 0, 1, 3], [0, 0, 0, 1]])


def calib_text(p2, tr):
    def line(key, matrix):
        return f"{key}: " + " ".join(str(v) for v in matrix.ravel()) + "\n"
    return line("P2", p2) + line("Tr", tr[:3])


def test_odometry_chain_includes_projection_column_and_rejects_extra_rectification(tmp_path):
    p2 = np.array([[10., 0, 5, 2], [0, 20, 4, 3], [0, 0, 1, 0.5]])
    path = tmp_path / "calib.txt"
    path.write_text("P0: 0\nR0_rect: 0 0 0 0 0 0 0 0 0\n" + calib_text(p2, TR), encoding="ascii")
    calib = read_odometry_calibration(path)
    np.testing.assert_array_equal(calib.p2, p2)
    np.testing.assert_array_equal(calib.tr, TR)
    actual = project_lidar([[1, 0, 2]], calib, (20, 20))
    np.testing.assert_array_equal(actual.rows, [0])
    np.testing.assert_allclose(actual.uv, [[47 / 5.5, 63 / 5.5]])
    np.testing.assert_array_equal(actual.depth, [5])


def test_half_open_image_bounds_and_equal_image_locations_keep_point_ids():
    xyz = np.array([[0, 0, 1], [20, 1, 1], [-0.01, 1, 1], [1, 10, 1],
                    [0, 0, 2], [19.5, 9.5, 1], [1, -0.01, 1]], dtype=float)
    xyz.setflags(write=False)
    out = project_lidar(xyz, Calibration(P2, np.eye(4)), (20, 10))
    np.testing.assert_array_equal(out.rows, [0, 4, 5])
    np.testing.assert_array_equal(out.uv, [[0, 0], [0, 0], [19.5, 9.5]])
    assert out.rows.dtype == np.intp and out.uv.dtype == out.depth.dtype == np.float64


@pytest.mark.parametrize(("bias", "z", "kept"), [
    (1., [-1, 0, 0.1, 0.101, 1], [3, 4]),
    (-0.5, [0.3, 0.5, 0.59, 0.61, 1], [3, 4]),
    (0., [-1, 0, 0.1, np.nextafter(0.1, np.inf)], [3]),
    (-0.125, [0.249, 0.25, np.nextafter(0.25, np.inf)], [2]),
])
def test_camera_depth_and_denominator_independently_gate_before_division(bias, z, kept):
    p2 = P2.copy()
    p2[2, 3] = bias
    points = np.column_stack((np.zeros((len(z), 2)), z))
    result = project_lidar(points, Calibration(p2, np.eye(4)), (8, 8),
                           min_depth=0.125 if bias == -0.125 else 0.1)
    np.testing.assert_array_equal(result.rows, kept)


@pytest.mark.parametrize("axis,source,destination", [
    ("roll", [0, 1, 0], [0, 0, 1]), ("pitch", [0, 0, 1], [1, 0, 0]),
    ("yaw", [1, 0, 0], [0, 1, 0]),
])
def test_angles_use_radians_and_original_lidar_axes(axis, source, destination):
    base = Calibration(P2, TR)
    changed = perturb_calibration(base, axis, np.pi / 2)
    np.testing.assert_allclose(changed.tr @ [*source, 1], TR @ [*destination, 1], atol=1e-13)
    np.testing.assert_array_equal(changed.tr[:3, 3], TR[:3, 3])
    np.testing.assert_array_equal(base.tr, TR)


@pytest.mark.parametrize("name,axis", [("tx", 0), ("ty", 1), ("tz", 2)])
def test_translations_are_rotated_into_cam0_by_nominal_extrinsic(name, axis):
    result = perturb_calibration(Calibration(P2, TR), name, -0.05)
    np.testing.assert_allclose(result.tr[:3, 3], TR[:3, 3] - 0.05 * TR[:3, axis])
    np.testing.assert_array_equal(result.tr[:3, :3], TR[:3, :3])


def test_displacement_uses_common_scan_rows_only():
    p2 = np.array([[10., 0, 0, 0], [0, 10, 0, 0], [0, 0, 1, 0]])
    base = Calibration(p2, np.eye(4))
    points = [[-0.05, 0, 1], [0.5, 0, 1], [0.98, 0, 1], [0.2, 0, 2]]
    nominal = project_lidar(points, base, (10, 10))
    moved = project_lidar(points, perturb_calibration(base, "tx", 0.1), (10, 10))
    np.testing.assert_array_equal(nominal.rows, [1, 2, 3])
    np.testing.assert_array_equal(moved.rows, [0, 1, 3])
    rows, shift = pixel_displacements(nominal, moved)
    np.testing.assert_array_equal(rows, [1, 3])
    np.testing.assert_allclose(shift, [1., 0.5])


def test_empty_projection_and_no_matches():
    base = Calibration(P2, np.eye(4))
    a = project_lidar(np.empty((0, 3)), base, (1, 1))
    assert a.rows.shape == a.depth.shape == (0,) and a.uv.shape == (0, 2)
    rows, dist = pixel_displacements(a, project_lidar([[0, 0, 1]], base, (1, 1)))
    assert rows.shape == dist.shape == (0,)


@pytest.mark.parametrize("text", ["", "Tr: 1 2 3\n", calib_text(P2, TR) + calib_text(P2, TR),
                                  calib_text(P2 * np.nan, TR), calib_text(P2 * 0, TR)])
def test_malformed_calibration_rejected(tmp_path, text):
    path = tmp_path / "calib.txt"
    path.write_text(text, encoding="ascii")
    with pytest.raises(ValueError):
        read_odometry_calibration(path)


def test_bad_inputs_cannot_be_silently_counted_as_visible():
    base = Calibration(P2, np.eye(4))
    for points in (np.ones((2, 4)), [[0, 1, np.inf]], np.ones((1, 3), dtype=bool)):
        with pytest.raises(ValueError):
            project_lidar(points, base, (10, 10))
    for size in ((0, 10), 10, (10., 10.5)):
        with pytest.raises(ValueError):
            project_lidar([[0, 0, 2]], base, size)
    with pytest.raises(ValueError):
        project_lidar([[0, 0, 2]], base, (10, 10), min_depth=np.nan)
    with pytest.raises(ValueError):
        perturb_calibration(base, "camera_x", 1)
    with pytest.raises(ValueError):
        Calibration(P2, np.diag([-1., 1, 1, 1]))
