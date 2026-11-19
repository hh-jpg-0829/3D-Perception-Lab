"""用三个手算可核对的点演示正变换和逆变换。"""

import numpy as np

from perception_lab.geometry.transforms import (
    invert_transform,
    rotate_points,
    rotation_z,
    transform_points,
)


def main() -> None:
    points = np.eye(3)
    rotation = rotation_z(np.deg2rad(90))
    translation = np.array([2.0, 3.0, 4.0])

    rotated = rotate_points(points, rotation)
    transformed = transform_points(points, rotation, translation)
    inverse_rotation, inverse_translation = invert_transform(rotation, translation)
    recovered = transform_points(transformed, inverse_rotation, inverse_translation)

    with np.printoptions(precision=6, suppress=True):
        print("Original points:\n", points, sep="")
        print("Rotated points (+90 deg around Z):\n", rotated, sep="")
        print("Translation:", translation)
        print("Transformed points:\n", transformed, sep="")
        print("Recovered points:\n", recovered, sep="")
    max_error = np.max(np.abs(recovered - points))
    print(f"Max absolute error: {max_error:.3e}")
    print("Round trip passed:", np.allclose(recovered, points, rtol=0, atol=1e-12))


if __name__ == "__main__":
    main()
