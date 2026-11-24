"""KITTI Odometry rectified color projection using P2 and Velodyne-to-cam0 Tr."""

from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from perception_lab.geometry import (
    apply_homogeneous_transform, make_homogeneous_transform, rotation_x, rotation_y, rotation_z,
)
from perception_lab.geometry.homogeneous import _as_rigid_transform


@dataclass(frozen=True, eq=False)
class Calibration:
    """p2 is the rectified image_2 camera matrix (3,4); tr maps Velodyne to cam0."""

    p2: NDArray[np.float64]
    tr: NDArray[np.float64]

    def __post_init__(self):
        p2 = np.asarray(self.p2)
        if p2.shape != (3, 4) or p2.dtype.kind not in "fiu" or not np.isfinite(p2).all():
            raise ValueError("P2 must be a finite real (3,4) projection matrix.")
        p2 = np.array(p2, dtype=np.float64, copy=True)
        if np.linalg.matrix_rank(p2[:, :3]) != 3:
            raise ValueError("P2 must have a nonsingular camera block.")
        tr = _as_rigid_transform(self.tr).copy()
        p2.setflags(write=False)
        tr.setflags(write=False)
        object.__setattr__(self, "p2", p2)
        object.__setattr__(self, "tr", tr)


class Projection(NamedTuple):
    """Only valid projections; rows index the original input in ascending order."""

    rows: NDArray[np.intp]
    uv: NDArray[np.float64]
    depth: NDArray[np.float64]


def read_odometry_calibration(path) -> Calibration:
    """Parse the named P2 and Tr entries of an Odometry sequence's calib.txt."""
    matrices = {}
    for line in Path(path).read_text(encoding="ascii").splitlines():
        name, sep, values = line.partition(":")
        name = name.strip()
        if name not in ("P2", "Tr"):
            continue
        if not sep or name in matrices or len(values.split()) != 12:
            raise ValueError(f"Expected one {name} entry with 12 coefficients.")
        matrices[name] = np.asarray(values.split(), dtype=np.float64).reshape(3, 4)
    if matrices.keys() != {"P2", "Tr"}:
        raise ValueError("Odometry calibration must include both P2 and Tr.")
    tr = np.eye(4)
    tr[:3] = matrices["Tr"]
    return Calibration(matrices["P2"], tr)


def project_lidar(xyz, calib: Calibration, image_size, *, min_depth=0.1) -> Projection:
    """Project (N,3) XYZ to a (width,height) image and retain only visible pixel coordinates.

    z_cam0 and the homogeneous denominator must both exceed min_depth. Coordinates are
    continuous floats inside [0,width) x [0,height). Multiple returns on one pixel are kept.
    """
    points = np.asarray(xyz)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("xyz must have shape (N,3).")
    size = np.asarray(image_size)
    if size.shape != (2,) or size.dtype.kind not in "iu" or np.any(size <= 0):
        raise ValueError("image_size must contain positive integer width and height.")
    threshold = np.asarray(min_depth)
    if threshold.ndim or threshold.dtype.kind not in "fiu" or not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("min_depth must be a positive finite scalar.")
    camera = apply_homogeneous_transform(points, calib.tr)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        projected = camera @ calib.p2[:, :3].T + calib.p2[:, 3]
        rows = np.flatnonzero((camera[:, 2] > threshold) & (projected[:, 2] > threshold))
        uv = projected[rows, :2] / projected[rows, 2, None]
    inside = np.all((uv >= 0) & (uv < size), axis=1)
    rows = rows[inside]
    return Projection(rows, uv[inside], camera[rows, 2])


def perturb_calibration(calib: Calibration, axis: str, amount: float) -> Calibration:
    """Right-multiply Tr by a LiDAR-frame rotation (radians) or translation (meters)."""
    value = np.asarray(amount)
    if value.ndim or value.dtype.kind not in "fiu" or not np.isfinite(value):
        raise ValueError("amount must be a finite real scalar.")
    rotations = {"roll": rotation_x, "pitch": rotation_y, "yaw": rotation_z}
    axes = ("tx", "ty", "tz")
    rotation = np.eye(3)
    translation = np.zeros(3)
    if axis in rotations:
        rotation = rotations[axis](float(value))
    elif axis in axes:
        translation[axes.index(axis)] = value
    else:
        raise ValueError(f"Unknown LiDAR perturbation axis: {axis}")
    delta = make_homogeneous_transform(rotation, translation)
    return Calibration(calib.p2, calib.tr @ delta)


def pixel_displacements(nominal: Projection, perturbed: Projection):
    """Return common original rows and their Euclidean displacement in image pixels."""
    rows, left, right = np.intersect1d(
        nominal.rows, perturbed.rows, assume_unique=True, return_indices=True,
    )
    difference = nominal.uv[left] - perturbed.uv[right]
    return rows, np.hypot(difference[:, 0], difference[:, 1])
