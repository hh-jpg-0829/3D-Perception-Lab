"""Synthetic checks for the P3 training-only terrain point sampler."""

import numpy as np
import pytest

from perception_lab.learning.ground_data import training_rows
from perception_lab.learning.terrain_sampling import terrain_training_rows


FRAME = ("04", 19)


@pytest.mark.parametrize("size", [1, 4, 11])
@pytest.mark.parametrize("labels,weight", [
    ([72, 40, 0, 1], 1.0),
    ([72, 72, 72, 72], 4.0),
    ([70, 40, 0, 1], 4.0),
])
def test_uniform_cases_reproduce_legacy_rows_in_order(labels, weight, size):
    ids = np.asarray(labels, dtype=np.uint16)
    expected = training_rows(len(ids), size, 917, 3, FRAME)
    actual = terrain_training_rows(ids, size, 917, 3, FRAME, weight)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("size", [13, 32, 61])
def test_shared_randomness_and_replacement_preserve_row_identity(size):
    ids = np.array([72, 10, 40, 1, 0, 70, 72, 48] * 4, dtype=np.uint16)
    original = ids.copy()
    for seed in range(12):
        counts = []
        for weight in (1.0, 2.0, 4.0):
            rows = terrain_training_rows(ids, size, seed, 2, FRAME, weight)
            duplicate_run = terrain_training_rows(ids, size, seed, 2, FRAME, weight)
            np.testing.assert_array_equal(rows, duplicate_run)
            assert rows.shape == (size,)
            assert np.issubdtype(rows.dtype, np.integer)
            assert np.all((0 <= rows) & (rows < len(ids)))
            if size <= len(ids):
                assert len(np.unique(rows)) == size
            counts.append(np.count_nonzero(ids[rows] == 72))
        assert counts == sorted(counts)
    np.testing.assert_array_equal(ids, original)


def test_weighted_single_draw_keeps_ignored_ids_eligible():
    ids = np.array([0, 1, 72], dtype=np.uint16)
    rows = [terrain_training_rows(ids, 1, s, 1, FRAME, 4.0)[0] for s in range(3000)]
    frequencies = np.bincount(rows, minlength=3) / len(rows)
    np.testing.assert_allclose(frequencies, np.array([1, 1, 4]) / 6, atol=0.03, rtol=0)


def test_two_draws_without_replacement_follow_remaining_point_weights():
    ids = np.array([40, 72, 10], dtype=np.uint16)
    missed = 0
    for seed in range(2000):
        rows = terrain_training_rows(ids, 2, seed, 1, FRAME, 4.0)
        missed += int(not np.any(ids[rows] == 72))
    expected_miss = (2 / 6) * (1 / 5)
    assert abs(missed / 2000 - expected_miss) < 0.02


@pytest.mark.parametrize("ids", [np.empty(0, dtype=int), np.array([[72], [0]]),
                                  np.array(72), np.array([72.0, 40.0])])
def test_invalid_label_arrays_are_rejected(ids):
    with pytest.raises(ValueError):
        terrain_training_rows(ids, 2, 0, 0, FRAME, 2)


@pytest.mark.parametrize("weight", [0.5, 0.0, -1.0, np.inf, np.nan])
def test_invalid_weights_are_rejected_even_for_homogeneous_frame(weight):
    with pytest.raises(ValueError):
        terrain_training_rows(np.array([72, 72]), 1, 0, 0, FRAME, weight)


def test_empty_budget_is_rejected():
    with pytest.raises(ValueError):
        terrain_training_rows(np.array([72, 40]), 0, 0, 0, FRAME, 2)
