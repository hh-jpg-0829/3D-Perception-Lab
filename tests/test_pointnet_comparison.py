import importlib.util
from pathlib import Path

import pytest


script = Path(__file__).resolve().parents[1] / "scripts/compare_pointnet_ground.py"
spec = importlib.util.spec_from_file_location("pointnet_comparison", script)
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


def synthetic_counts():
    keys = {("04", 1): "validation", ("07", 1): "test", ("07", 2): "test"}
    values = {}
    for seq, frame in keys:
        for method in comparison.METHODS:
            values[seq, frame, method] = dict(tp=frame, fn=4-frame, fp=0, tn=10, ignored=2)
    return keys, values


def test_comparison_keeps_sequences_and_weights_frames():
    keys, values = synthetic_counts()
    values["07", 2, "raw"].update(tp=10, fn=1)
    values["07", 2, "voxel_0.25"].update(tp=10, fn=1)
    values["07", 2, "pointnet"].update(tp=10, fn=1)
    summary = comparison.summarize(comparison.paired_results(keys, values))
    test = next(row for row in summary if row["split"] == "test" and row["method"] == "raw")
    assert test["frames"] == 2
    assert test["micro_iou"] == pytest.approx(11/15)
    assert test["frame_iou_mean"] == pytest.approx((1/4 + 10/11)/2)


def test_comparison_fails_when_truth_counts_disagree():
    keys, values = synthetic_counts()
    values["04", 1, "pointnet"]["ignored"] += 1
    with pytest.raises(ValueError, match="support differs"):
        comparison.paired_results(keys, values)
