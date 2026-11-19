import numpy as np
import pytest

from perception_lab.geometry.transforms import (
    invert_transform,
    rotate_points,
    rotation_x,
    rotation_y,
    rotation_z,
    transform_points,
    translate_points,
)


@pytest.mark.parametrize(
    ("rotation", "point", "expected"),
    [
        pytest.param(rotation_x, [0, 1, 0], [0, 0, 1], id="x-axis"),
        pytest.param(rotation_y, [0, 0, 1], [1, 0, 0], id="y-axis"),
        pytest.param(rotation_z, [1, 0, 0], [0, 1, 0], id="z-axis"),
    ],
)
def test_positive_rotation_by_90_degrees(rotation, point, expected):
    matrix = rotation(np.pi / 2)
    actual = rotate_points(point, matrix)

    assert matrix.shape == (3, 3)
    assert actual.shape == (3,)
    assert np.allclose(actual, expected)
    assert np.allclose(matrix.T @ matrix, np.eye(3))
    assert np.allclose(np.linalg.det(matrix), 1.0)


def test_translation_only():
    actual = translate_points([1, -2, 3], [4, 0, -1])

    assert actual.shape == (3,)
    assert np.allclose(actual, [5, -2, 2])


def test_rotation_then_translation():
    actual = transform_points([1, 0, 0], rotation_z(np.pi / 2), [2, 3, 4])

    assert actual.shape == (3,)
    assert np.allclose(actual, [2, 4, 4])


def test_transform_multiple_points():
    points = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]])
    expected = np.array([[2, 4, 4], [1, 3, 4], [2, 3, 5], [2, 3, 4]])

    actual = transform_points(points, rotation_z(np.pi / 2), [2, 3, 4])

    assert actual.shape == points.shape
    assert np.allclose(actual, expected)


def test_transform_and_inverse_recover_points():
    points = np.array([[1.25, -2.5, 0.5], [-3.5, 4, 2]])
    rotation = rotation_y(np.pi / 3) @ rotation_x(-np.pi / 6)
    translation = np.array([2.0, -3.0, 4.0])
    transformed = transform_points(points, rotation, translation)

    inverse_rotation, inverse_translation = invert_transform(rotation, translation)
    recovered = transform_points(transformed, inverse_rotation, inverse_translation)

    assert inverse_rotation.shape == (3, 3)
    assert inverse_translation.shape == (3,)
    assert recovered.shape == points.shape
    assert np.allclose(recovered, points, rtol=0, atol=1e-12)


def test_transform_empty_points():
    points = np.empty((0, 3))
    actual = transform_points(points, rotation_z(np.pi / 2), [2, 3, 4])

    assert actual.shape == (0, 3)
    assert np.allclose(actual, points)


@pytest.mark.parametrize(
    "points",
    [
        pytest.param([1, 2], id="short-vector"),
        pytest.param([], id="flat-empty-vector"),
        pytest.param([[1], [2], [3]], id="column-vector"),
        pytest.param(np.zeros((2, 2)), id="wrong-coordinate-count"),
        pytest.param(np.zeros((1, 1, 3)), id="extra-dimension"),
    ],
)
def test_reject_points_with_wrong_shape(points):
    with pytest.raises(ValueError, match="points"):
        rotate_points(points, np.eye(3))


def test_reject_rotation_with_wrong_shape():
    with pytest.raises(ValueError, match="rotation"):
        invert_transform(np.eye(2), [0, 0, 0])


@pytest.mark.parametrize(
    "translation",
    [
        pytest.param([[1, 2, 3]], id="row-vector"),
        pytest.param([[1], [2], [3]], id="column-vector"),
    ],
)
def test_reject_translation_with_wrong_shape(translation):
    with pytest.raises(ValueError, match="translation"):
        translate_points([0, 0, 0], translation)
