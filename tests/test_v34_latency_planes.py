"""Offline equivalence checks for the bounded, single-scan P3 extraction paths."""
import numpy as np
import pytest

from perception_lab.learning.v34_fast_planes import (
    fit_observed_p3_planes, ordered_triplet_planes, orthogonal_scatter_plane,
)
from perception_lab.pointcloud.ground import segment_ground_piecewise
from perception_lab.pointcloud.plane import _least_squares_plane, _sample_plane


def test_scatter_plane_has_no_solution_for_fewer_than_three_points():
    for count in (0, 1, 2):
        assert orthogonal_scatter_plane(np.zeros((count, 3))) is None


@pytest.mark.parametrize("degenerate", [False, True])
def test_batched_draws_match_scalar_candidates(degenerate):
    pool = np.random.default_rng(31).normal(size=(29, 3))
    if degenerate:
        pool[3:] = pool[0]
    generator = np.random.default_rng(17)
    expected = [_sample_plane(pool[generator.choice(len(pool), size=3, replace=False)])
                for _ in range(100)]
    expected = np.array([p for p in expected if p is not None]).reshape(-1, 4)
    result = ordered_triplet_planes(pool, np.random.default_rng(17), 100)
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_scatter_fit_and_degenerate_fallback():
    rng = np.random.default_rng(17)
    points = rng.uniform(-1, 1, (170, 3))
    points[:, 2] = -.03*points[:, 0] + .02*points[:, 1] - 1.7 + rng.normal(0, .003, len(points))
    reference = _least_squares_plane(points)
    actual = orthogonal_scatter_plane(points)
    np.testing.assert_allclose(actual*np.sign(actual[2]), reference*np.sign(reference[2]), atol=1e-12)
    assert orthogonal_scatter_plane(np.ones((30, 3))) is None


@pytest.mark.parametrize("scatter", [True, False])
@pytest.mark.parametrize("scenario", ["mixed", "sparse_near", "all_missing"])
def test_incremental_optimizations_keep_planes_and_fallbacks(scatter, scenario):
    rng = np.random.default_rng(53)
    xyz = rng.uniform([-10, -10, -.3], [35, 10, .3], (920, 3))
    xyz[:830, 2] = -1.72 + .003*xyz[:830, 0] + rng.normal(0, .011, size=830)
    xyz[0, 0], xyz[1, 0], xyz[2, 0] = 5., 20., 35.
    if scenario == "sparse_near":
        xyz = xyz[xyz[:, 0] >= 5.]
    if scenario == "all_missing":
        xyz = xyz[:0]
    original = xyz.copy()
    got = fit_observed_p3_planes(xyz, scatter=scatter)
    expected, _ = segment_ground_piecewise(xyz, seed=0)
    for new, old in zip(got, expected, strict=True):
        assert new.source == old.source
        if old.plane is None:
            assert new.plane is None
        else:
            np.testing.assert_allclose(new.plane, old.plane, atol=2e-12)
    np.testing.assert_array_equal(xyz, original)


def test_nonlocal_and_invalid_inputs_rejected():
    for xyz in (np.array([[1e150, 0, 0]]), np.array([[np.nan, 0, 0]]), np.zeros((3, 4))):
        with pytest.raises(ValueError):
            fit_observed_p3_planes(xyz)
