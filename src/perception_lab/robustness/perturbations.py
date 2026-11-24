"""Coupled drop/noise severities for frame-level robustness comparisons."""

import numpy as np

from perception_lab.pointcloud.kitti import validate_point_cloud


CONDITIONS = {
    "clean": ("clean", 0.0),
    "drop30": ("drop", 0.30),
    "drop50": ("drop", 0.50),
    "noise2cm": ("noise", 0.02),
    "noise5cm": ("noise", 0.05),
}


def perturb_scan(points, condition, *, sequence, frame, seed=20261124):
    """Return a perturbed XYZI copy and increasing original row indices.

    The two drop probabilities share one uniform draw per input row; the two
    Gaussian XYZ standard deviations share the same unit-normal draws. Draws
    depend on the original frame key, independently of iteration/worker order.
    Gaussian coordinates use at least float32; floating KITTI intensity values
    are copied exactly without corruption.
    """
    validate_point_cloud(points, allow_empty=True)
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown point corruption condition: {condition}")
    keys = (seed, sequence, frame)
    if any(isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer))
           or k < 0 for k in keys):
        raise ValueError("seed, sequence and frame must be nonnegative integers")
    method, magnitude = CONDITIONS[condition]
    rows = np.arange(len(points), dtype=np.intp)
    if method == "clean":
        return points.copy(), rows
    # Keep uniform and Gaussian streams independent; severities in a family
    # share the family ID and thus have identical random draws.
    family = 0 if method == "drop" else 1
    rng = np.random.default_rng(np.random.SeedSequence([*keys, family]))
    if method == "drop":
        rows = rows[rng.random(len(points)) >= magnitude]
        return points[rows], rows
    observed = points.astype(np.result_type(points.dtype, np.float32), copy=True)
    observed[:, :3] = points[:, :3] + magnitude * rng.standard_normal((len(points), 3))
    return observed, rows
