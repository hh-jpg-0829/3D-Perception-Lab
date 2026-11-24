"""Offline synthetic checks for the separately evaluated fixed-normal offset fallback."""

from pathlib import Path
from runpy import run_path

import numpy as np
import pytest


experiment = run_path(str(Path(__file__).resolve().parents[1] / "scripts/experiment_plane_offset.py"))
best_offset_plane = experiment["best_offset_plane"]
fit_plane_offset_experiment = experiment["fit_plane_offset_experiment"]


def exhaustive_score(z, threshold):
    # On each possible interval, the best center is its constrained mean.
    ordered = np.sort(z)
    best = (0, -np.inf)
    for first in range(len(z)):
        for last in range(first, len(z)):
            low, high = ordered[last] - threshold, ordered[first] + threshold
            if low > high:
                continue
            center = np.clip(ordered[first:last + 1].mean(), low, high)
            distances = np.abs(z - center)
            inliers = distances[distances <= threshold]
            score = len(inliers), -float(np.sqrt(np.mean(inliers**2)))
            best = max(best, score)
    return best


@pytest.mark.parametrize("z", [
    [0, 0, 0.25],                       # Both points at the closed interval limits.
    [0, 0.125, 0.25, 1, 1, 1.125],     # Equal support, unequal RMSE.
    [-0.25, 0, 0.125, 0.25, 0.25, 1],
    [0.5, 0.5, 0.5],
])
def test_offset_wins_count_then_rmse_without_changing_input(z):
    z = np.array(z, dtype=np.float64)
    xyz = np.column_stack((z * 0, z * 0, z))
    xyz.setflags(write=False)
    threshold = 0.125
    plane = best_offset_plane(xyz, [0, 0, -2], threshold)
    assert plane.dtype == np.float64
    np.testing.assert_array_equal(plane[:3], [0, 0, -1])
    d = np.abs(xyz @ plane[:3] + plane[3])
    retained = d[d <= threshold]
    expected_count, negative_rmse = exhaustive_score(z, threshold)
    assert len(retained) == expected_count
    assert np.sqrt(np.mean(retained**2)) == pytest.approx(-negative_rmse, abs=1e-14)


def test_exact_plane_needs_no_offset():
    xyz = np.array([[1, 0, 0], [0, 0, 0], [0, 1, 0], [1, 1, 0]])
    coeff, mask, stats = fit_plane_offset_experiment(xyz, distance_threshold=0.125, seed=7)
    np.testing.assert_array_equal(coeff, [0, 0, 1, 0])
    assert mask.all() and mask.dtype == np.bool_
    assert stats["offset_attempts"] == 0
    assert stats["svd_equal"] > 0


def test_rotated_normal_agrees_with_exhaustive_scalar_intervals():
    rng = np.random.default_rng(412)
    normal = np.array([0.6, 0.8, 0.0])
    for _ in range(20):
        xyz = rng.normal(size=(12, 3))
        threshold = 0.24
        coeff = best_offset_plane(xyz, normal, threshold)
        projected = xyz @ coeff[:3]
        count, err = exhaustive_score(projected, threshold)
        residual = abs(projected + coeff[3])
        fit = residual[residual <= threshold]
        # An optimum on a real interval endpoint may round one float outward.
        assert len(fit) >= count
        if len(fit) == count:
            assert np.sqrt(np.mean(fit**2)) <= -err + 1e-12


@pytest.mark.parametrize("normal", [[0, 0, 0], [1, 0], [1, np.nan, 0]])
def test_invalid_normals_raise(normal):
    with pytest.raises(ValueError):
        best_offset_plane(np.eye(3), normal, 0.125)


def test_half_ulp_threshold_agrees_with_float64_inlier_rule():
    threshold = 0.1
    z = np.array([-threshold, np.nextafter(threshold, np.inf)])
    xyz = np.column_stack((np.zeros((2, 2)), z))
    midpoint = (z[0] + z[1]) / 2
    np.testing.assert_array_equal(np.abs(z - midpoint), np.full(2, threshold))
    coeff = best_offset_plane(xyz, [0, 0, 1], threshold)
    assert np.all(np.abs(xyz @ coeff[:3] + coeff[3]) <= threshold)


def test_fallback_can_rescue_support_after_svd_loses_votes():
    # The first draw lies on z=0. Most support sits on z=1/8, so SVD shifts up and
    # loses the -1/8 layer. A layer at 0.24 is reachable by shifting farther.
    corners = [(-2, -2), (-2, 2), (2, -2), (2, 2)]
    z_layers = [(0, 1), (-0.125, 1), (0.125, 13), (0.24, 2)]
    layers = np.array([[x, y, z] for z, n in z_layers for _ in range(n) for x, y in corners])
    seed = 7
    selected = np.random.default_rng(seed).choice(len(layers), size=3, replace=False)
    other = np.ones(len(layers), dtype=bool)
    other[selected] = False
    xyz = np.empty_like(layers)
    xyz[selected], xyz[other] = layers[:3], layers[3:]
    coeff, mask, stats = fit_plane_offset_experiment(
        xyz, distance_threshold=0.125, max_iterations=1, seed=seed
    )
    assert stats["offset_accepted"] >= 1
    assert stats["svd_attempts"] <= 3 * stats["raw_records"]
    np.testing.assert_array_equal(mask, xyz[:, 2] >= 0)
    np.testing.assert_array_equal(mask, np.abs(xyz @ coeff[:3] + coeff[3]) <= 0.125)
