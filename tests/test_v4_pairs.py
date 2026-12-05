"""Synthetic pairs only; no KITTI data, archives or web access required."""

import json

import numpy as np
import pytest

from perception_lab.robustness.v4_pairs import corrupt_scan


CONDITIONS = ("clean", "random_dropout", "sector_dropout", "beam_missing",
              "gaussian_noise", "outlier_injection", "cross_talk", "incomplete_echo")


@pytest.fixture
def scan():
    # Ordered azimuth sweeps with a clear boundary between adjacent scan rings.
    phase = np.tile(np.linspace(-np.pi + 0.01, np.pi - 0.01, 40), 64)
    ring = np.repeat(np.arange(64), 40)
    return np.column_stack((-np.cos(phase), -np.sin(phase), ring,
                            ring.astype(float) / 64)).astype(np.float32)


@pytest.mark.parametrize("condition", CONDITIONS)
def test_pair_replay_and_partition_original_rows(scan, condition):
    original = scan.copy()
    pair = corrupt_scan(scan, condition, seed=1001)
    again = corrupt_scan(scan, condition, seed=np.uint32(1001))
    np.testing.assert_array_equal(scan, original)
    np.testing.assert_array_equal(pair.points, again.points)
    assert pair.points.shape == (len(pair.source_index), 4)
    assert pair.points.dtype == np.float32 and np.isfinite(pair.points).all()
    assert not np.shares_memory(scan, pair.points)
    assert pair.metadata == json.loads(json.dumps(pair.metadata, allow_nan=False))
    assert pair.metadata["seed"] == 1001 and pair.metadata["condition"] == condition
    assert np.array_equal(pair.added_indices, np.flatnonzero(pair.is_generated))
    for indices in (pair.source_index, pair.deleted_indices, pair.changed_indices, pair.added_indices):
        assert indices.dtype == np.int64 and indices.ndim == 1
    surviving = pair.source_index[~pair.is_generated]
    np.testing.assert_array_equal(np.sort(np.r_[surviving, pair.deleted_indices]),
                                  np.arange(len(scan)))
    unchanged = ~pair.is_generated
    unchanged[pair.changed_indices] = False
    np.testing.assert_array_equal(pair.points[unchanged], scan[pair.source_index[unchanged]])
    if condition == "clean":
        np.testing.assert_array_equal(pair.points, scan)
    else:
        assert int(len(pair.added_indices) + len(pair.deleted_indices) + len(pair.changed_indices)) > 0


@pytest.mark.parametrize("condition", CONDITIONS)
def test_empty_realisation(condition):
    pair = corrupt_scan(np.empty((0, 4), dtype=np.float32), condition, seed=7)
    assert pair.points.shape == (0, 4)
    assert pair.source_index.size == pair.changed_indices.size == 0
    assert pair.deleted_indices.size == pair.added_indices.size == 0
    json.dumps(pair.metadata, allow_nan=False)


def test_beam_removes_only_complete_selected_occupied_rings(scan):
    draws = np.random.RandomState(1205).choice(np.arange(4, 59), 16)
    pair = corrupt_scan(scan, "beam_missing", seed=1205)
    assert pair.metadata["occupied_rings"] == 64
    np.testing.assert_array_equal(pair.metadata["drawn_rings"], draws)
    expected_removed = np.flatnonzero(np.isin(scan[:, 2], draws))
    np.testing.assert_array_equal(pair.deleted_indices, expected_removed)
    assert pair.metadata["removed_occupied_rings"] == np.unique(draws).tolist()


def test_crosstalk_matches_seeded_reference_and_tracks_rewritten_rows(scan):
    rng = np.random.RandomState(1205)
    selected = rng.choice(len(scan), int(len(scan) * 0.006), replace=False)
    expected = scan.copy()
    expected[selected] += rng.normal(size=(len(selected), 4)) * 3.0
    pair = corrupt_scan(scan, "cross_talk", seed=1205)
    np.testing.assert_array_equal(pair.changed_indices, np.sort(selected))
    np.testing.assert_array_equal(pair.points, expected)
    assert np.any(pair.points[selected, 3] != scan[selected, 3])
    assert not pair.is_generated.any() and pair.deleted_indices.size == 0


def test_echo_ties_zero_intensity_and_no_changes_to_bright_returns(scan):
    scan[:1900, 3] = 0
    pair = corrupt_scan(scan, "incomplete_echo", seed=45)
    assert pair.metadata["intensity_cutoff"] == 0
    assert pair.metadata["eligible_count"] == 1900
    assert np.all(scan[pair.deleted_indices, 3] == 0)
    assert len(pair.deleted_indices) == int(0.75 * 1900)


def test_sector_wraps_across_positive_x(scan):
    # Seed 4 starts at ~348 degrees. A 30-degree gap therefore straddles 0 degrees.
    pair = corrupt_scan(scan, "sector_dropout", seed=4)
    azimuth = np.mod(np.rad2deg(np.arctan2(scan[:, 1], scan[:, 0])), 360)
    start = pair.metadata["start_deg"]
    assert 330 < start < 360
    expected = (azimuth >= start) | (azimuth < start + 30 - 360)
    np.testing.assert_array_equal(pair.deleted_indices, np.flatnonzero(expected))


def test_gaussian_noise_only_displaces_xyz_and_seed_changes_effect(scan):
    first = corrupt_scan(scan, "gaussian_noise", seed=0)
    second = corrupt_scan(scan, "gaussian_noise", seed=1)
    np.testing.assert_array_equal(first.points[:, 3], scan[:, 3])
    np.testing.assert_array_equal(first.changed_indices, np.arange(len(scan)))
    assert not np.array_equal(first.points[:, :3], second.points[:, :3])
    assert np.isclose(np.std(first.points[:, :3] - scan[:, :3]), 0.05, atol=0.002)
    clean = corrupt_scan(scan, "gaussian_noise", seed=1, params={"sigma_m": 0})
    assert clean.changed_indices.size == 0 and np.array_equal(clean.points, scan)


def test_injection_appends_known_count_float32_and_separate_identity(scan):
    pair = corrupt_scan(scan, "outlier_injection", seed=12, params={"fraction": 0.2})
    assert len(pair.points) == len(scan) + int(len(scan) * 0.2)
    extra = pair.points[pair.is_generated]
    assert np.all(extra[:, :3] >= scan[:, :3].min(0)) and np.all(extra[:, :3] <= scan[:, :3].max(0))
    assert np.isin(extra[:, 3], scan[:, 3]).all()
    assert (pair.source_index[len(scan):] == -1).all()
    np.testing.assert_array_equal(pair.source_index[:len(scan)], np.arange(len(scan)))


def test_full_dropout_and_noop_parameters(scan):
    for method, param in (("random_dropout", {"probability": 1}), ("sector_dropout", {"width_deg": 360})):
        pair = corrupt_scan(scan, method, seed=6, params=param)
        assert pair.points.shape == (0, 4) and len(pair.deleted_indices) == len(scan)
    pair = corrupt_scan(scan, "beam_missing", seed=15, params={"draws": 0})
    assert np.array_equal(pair.points, scan)


@pytest.mark.parametrize("condition,params", [
    ("typo", {}), ("clean", {"extra": 1}), ("random_dropout", {"probability": 1.2}),
    ("beam_missing", {"draws": 3.5}), ("beam_missing", {"draws": -1}),
    ("sector_dropout", {"width_deg": 361}), ("gaussian_noise", {"sigma_m": np.inf}),
    ("cross_talk", {"fraction": False}), ("incomplete_echo", {"intensity_quantile": -1}),
])
def test_bad_parameters_rejected(scan, condition, params):
    with pytest.raises(ValueError):
        corrupt_scan(scan, condition, seed=3, params=params)


@pytest.mark.parametrize("seed", [-1, 2**32, 1.5, True])
def test_bad_seed_rejected(scan, seed):
    with pytest.raises(ValueError):
        corrupt_scan(scan, "random_dropout", seed=seed)


def test_checks_finite_shape_and_float32(scan):
    with pytest.raises(TypeError, match="float32"):
        corrupt_scan(scan.astype(np.float64), "clean", seed=12)
    with pytest.raises(ValueError, match="shape"):
        corrupt_scan(scan[:, :3], "clean", seed=12)
    scan[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        corrupt_scan(scan, "clean", seed=12)
