import json
from pathlib import Path

import numpy as np
import pytest

from perception_lab.learning.ground_data import (
    ground_targets, load_roi_frame, overfit_rows, split_frames, training_rows,
)


def config():
    file = Path(__file__).resolve().parents[1] / "configs/v3_pointnet_ground.json"
    return json.loads(file.read_text(encoding="utf8"))


def test_frozen_drive_holdout_and_guard_band():
    splits = split_frames(config())
    assert {k: len(v) for k, v in splits.items()} == {
        "train": 160, "buffer": 30, "validation": 81, "test": 150}
    assert splits["train"][-1] == ("04", 159)
    assert splits["validation"][0] == ("04", 190)
    assert splits["test"][0] == ("07", 327)
    assert splits["test"][-1] == ("07", 476)
    assert len(set().union(*splits.values())) == 421


@pytest.mark.parametrize("split,ranges", [("buffer", {"04": [159, 180]}),
                                          ("test", {"04": [350, 360]})])
def test_reject_split_leakage(split, ranges):
    settings = config()
    settings["splits"][split] = ranges
    with pytest.raises(ValueError):
        split_frames(settings)


def test_roi_raw_row_alignment_bounds_and_instance_bits(tmp_path):
    base = tmp_path / "sequences/04"
    (base / "velodyne").mkdir(parents=True)
    (base / "labels").mkdir()
    scan = np.array([[-10, -12, -2.5, .1], [35.1, 0, 0, .2], [0, 0, 0, .3],
                     [35, 12, 2, .4]], dtype="<f4")
    labels = np.array([40 + (3 << 16), 99, 0, 72 + (1 << 16)], dtype="<u4")
    scan.tofile(base / "velodyne/000000.bin")
    labels.tofile(base / "labels/000000.label")
    features, ids, rows = load_roi_frame(tmp_path, ("04", 0), config())
    np.testing.assert_array_equal(rows, [0, 2, 3])
    np.testing.assert_array_equal(ids, [40, 0, 72])
    np.testing.assert_allclose(features[[0, 2], :3], [[-1] * 3, [1] * 3])
    np.testing.assert_array_equal(features[:, 3], scan[rows, 3])
    assert features.dtype == np.float32
    labels[:2].tofile(base / "labels/000000.label")
    with pytest.raises(ValueError, match="labels for"):
        load_roi_frame(tmp_path, ("04", 0), config())


def test_targets_ignore_both_unknowns_and_expand_semantics():
    ids = np.array([0, 1, 40, 44, 48, 49, 60, 72, 10, 70])
    result = ground_targets(ids, "expanded")
    np.testing.assert_array_equal(result, [-1, -1, 1, 1, 1, 1, 1, 1, 0, 0])
    assert result.dtype == np.float32


def test_sample_changes_by_epoch_and_is_reproducible():
    a = training_rows(200, 100, 5, 1, ("04", 100))
    np.testing.assert_array_equal(a, training_rows(200, 100, 5, 1, ("04", 100)))
    assert not np.array_equal(a, training_rows(200, 100, 5, 2, ("04", 100)))
    assert len(np.unique(a)) == 100
    assert np.all(training_rows(2, 8, 5, 1, ("04", 0)) < 2)


def test_smoke_balances_classes_without_unknowns_or_duplicate_rows():
    y = np.array([1] * 100 + [0] * 20 + [-1] * 5)
    ix = overfit_rows(y, 32, 123)
    assert len(np.unique(ix)) == 32
    assert np.sum(y[ix] == 0) == np.sum(y[ix] == 1) == 16
    with pytest.raises(ValueError):
        overfit_rows(y, 44, 123)
