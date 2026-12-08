import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.v24_radar_operator_shadow import _REFERENCE_NEAREST, nearest_indexed


@pytest.mark.parametrize("size", [0, 1, 3, 89])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_identical_indices_in_sparse_and_dense_scans(size, dtype):
    rng = np.random.default_rng(615)
    radar = rng.normal(size=(size, 2)).astype(dtype)
    xy = rng.normal(size=(2309, 2)).astype(dtype)
    ids = rng.permutation(size)
    for mask in (np.ones(size, bool), rng.random(size) > .6):
        np.testing.assert_array_equal(nearest_indexed(xy, radar, mask, ids),
                                      _REFERENCE_NEAREST(xy, radar, mask, ids))
        assert nearest_indexed(xy[:0], radar, mask, ids).dtype == np.int64


def test_closed_boundary_and_original_id_tie_including_duplicate_coordinates():
    xy = np.array([[0., 0.], [2.5, 0.], [np.nextafter(2.5, np.inf), 0.], [-1., 0.]])
    radar = np.array([[-1., 0.], [1., 0.], [-1., 0.]])
    np.testing.assert_array_equal(nearest_indexed(xy, radar, np.ones(3, bool), np.array([9, 1, 7])),
                                  [1, 1, -1, 2])
