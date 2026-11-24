import numpy as np
import pytest

from perception_lab.geometry import invert_homogeneous_transform
from perception_lab.geometry.homogeneous import apply_homogeneous_transform, make_homogeneous_transform
from perception_lab.geometry.transforms import rotation_x, rotation_y, rotation_z


def test_closed_form_inverse_matches_hand_calculation_and_preserves_input():
    # 绕 +Z 转 90°，再平移 (2,3,4)，逆平移应为 (-3,2,-4)。
    b_from_a = np.array([
        [0, -1, 0, 2], [1, 0, 0, 3], [0, 0, 1, 4], [0, 0, 0, 1],
    ], dtype=np.float32)
    b_from_a.setflags(write=False)
    inverse = invert_homogeneous_transform(b_from_a)
    expected = [[0, 1, 0, -3], [-1, 0, 0, 2], [0, 0, 1, -4], [0, 0, 0, 1]]
    assert inverse.shape == (4, 4) and inverse.dtype == np.float64
    np.testing.assert_array_equal(inverse, expected)
    assert not np.shares_memory(inverse, b_from_a)


def test_closed_form_inverse_roundtrip_for_composed_rotations():
    rotation = rotation_y(0.42) @ rotation_x(-0.23)
    transform = make_homogeneous_transform(rotation, [9.5, -2, 0.7])
    inverse = invert_homogeneous_transform(transform)
    np.testing.assert_array_equal(inverse[3], [0, 0, 0, 1])
    np.testing.assert_allclose(transform @ inverse, np.eye(4), rtol=0, atol=1e-12)
    np.testing.assert_allclose(inverse @ transform, np.eye(4), rtol=0, atol=1e-12)
    points = np.array([[1, 2, 3], [0, 0, 0], [-0.5, 7.2, -11]])
    transformed = apply_homogeneous_transform(points, transform)
    np.testing.assert_allclose(apply_homogeneous_transform(transformed, inverse), points,
                               rtol=0, atol=1e-12)


@pytest.mark.parametrize("matrix", [
    np.eye(3), np.diag([1, 1, 1, 1.000001]), np.diag([1, 1, -1, 1]),
    np.diag([2, 1, 1, 1]), np.diag([1, np.inf, 1, 1]), np.full((4, 4), np.nan),
], ids=["shape", "bottom-row", "reflection", "nonorthogonal", "inf", "nan"])
def test_inverse_rejects_invalid_rigid_matrix(matrix):
    with pytest.raises(ValueError):
        invert_homogeneous_transform(matrix)


def test_inverse_rejects_translation_that_exceeds_float64():
    transform = make_homogeneous_transform(rotation_z(np.pi / 4), [1.7e308, 1.7e308, 0])
    with pytest.raises(ValueError, match="translation"):
        invert_homogeneous_transform(transform)


def test_hand_calculation_and_transform_direction():
    transform = make_homogeneous_transform(rotation_z(np.pi / 2), [2, 3, 4])
    expected = [[0, -1, 0, 2], [1, 0, 0, 3], [0, 0, 1, 4], [0, 0, 0, 1]]
    assert transform.shape == (4, 4) and transform.dtype == np.float64
    assert np.allclose(transform, expected, atol=1e-12, rtol=0)
    point_b = apply_homogeneous_transform([1, 0, 0], transform)
    assert point_b.shape == (3,) and point_b.dtype == np.float64
    assert np.allclose(point_b, [2, 4, 4], atol=1e-12, rtol=0)


def test_composition_applies_rightmost_transform_first_and_inverse_recovers_points():
    points = np.array([[0, 1, 0], [0, 0, 2]], dtype=np.float32)
    points.setflags(write=False)
    b_from_a = make_homogeneous_transform(rotation_x(np.pi / 2), [0, 1, 0])
    c_from_b = make_homogeneous_transform(rotation_z(np.pi / 2), [1, 0, -1])
    c_from_a = c_from_b @ b_from_a
    result = apply_homogeneous_transform(points, c_from_a)
    assert result.shape == points.shape and result.dtype == np.float64
    assert np.allclose(result, [[0, 0, 0], [2, 0, -1]], atol=1e-12, rtol=0)
    assert np.allclose(apply_homogeneous_transform(result, np.linalg.inv(c_from_a)), points,
                       atol=1e-12, rtol=0)


def test_float32_rotation_and_read_only_inputs():
    rotation = rotation_y(0.321).astype(np.float32)
    translation = np.array([0, 1, 2])
    rotation.setflags(write=False)
    translation.setflags(write=False)
    transform = make_homogeneous_transform(rotation, translation)
    transform.setflags(write=False)
    points = np.array([[2, 3, 4]], dtype=np.int16)
    expected = np.append(points[0], 1) @ transform.T
    assert np.allclose(apply_homogeneous_transform(points, transform), expected[None, :3])


def test_empty_batch():
    result = apply_homogeneous_transform(np.empty((0, 3)), np.eye(4))
    assert result.shape == (0, 3) and result.dtype == np.float64


@pytest.mark.parametrize("rotation", [
    np.eye(2), np.diag([1, 1, -1]), np.diag([2, 1, 1]),
    [[1, 0.25, 0], [0, 1, 0], [0, 0, 1]], np.full((3, 3), np.inf),
], ids=["shape", "reflection", "scale", "shear", "infinite"])
def test_make_rejects_invalid_rotations(rotation):
    with pytest.raises(ValueError, match="rotation"):
        make_homogeneous_transform(rotation, [0, 0, 0])


@pytest.mark.parametrize("translation", [[[1, 2, 3]], [0, np.nan, 0]],
                         ids=["shape", "nan"])
def test_make_rejects_invalid_translation(translation):
    with pytest.raises(ValueError, match="translation"):
        make_homogeneous_transform(np.eye(3), translation)


@pytest.mark.parametrize("transform", [
    np.eye(3), np.diag([1, 1, 1, 2]), np.diag([1, 1, -1, 1]),
    np.diag([1, 1, np.nan, 1]),
], ids=["shape", "bottom-row", "reflection", "nan"])
def test_apply_validates_external_matrix_even_with_no_points(transform):
    with pytest.raises(ValueError):
        apply_homogeneous_transform(np.empty((0, 3)), transform)


@pytest.mark.parametrize("points", [np.ones((2, 4)), np.ones((3, 1)), [], [1, np.inf, 0], [1j, 1, 0]],
                         ids=["xyzi", "column", "flat-empty", "infinite", "complex"])
def test_apply_rejects_invalid_points(points):
    with pytest.raises(ValueError, match="points"):
        apply_homogeneous_transform(points, np.eye(4))
