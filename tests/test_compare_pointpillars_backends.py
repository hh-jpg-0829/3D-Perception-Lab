import csv
import json

import numpy as np
import pytest

from scripts.compare_pointpillars_backends import PROTOCOL, compare_frame, run


CONFIG = json.loads(PROTOCOL.read_bytes())


def obj(x=0.0, label="Car", score=.75, yaw=.3):
    return {"class": label, "score": score, "box_lidar": [x, 2, 0, 4, 1.7, 1.5, yaw]}


def test_reorder_and_yaw_wrap():
    a, b = obj(1, yaw=np.pi - .0001), obj(10)
    stats, pairs = compare_frame("000001", [a, b], [b, obj(1, yaw=-np.pi + .0001)], CONFIG)
    assert stats["parity"] and stats["matched_relative_order_changed"]
    assert [(p["ref_index"], p["other_index"]) for p in pairs] == [(0, 1), (1, 0)]
    assert pairs[0]["dyaw_rad"] == pytest.approx(.0002)


def test_class_change_and_threshold_crossing_remain_visible():
    a, b = obj(0, score=.499), obj(.0001, "Pedestrian", score=.501)
    stats, pairs = compare_frame("0", [a], [b], CONFIG)
    assert not stats["parity"] and stats["class_changes"] == stats["matched"] == 1
    assert stats["display_crossings"] == stats["numeric_outside"] == 1
    assert pairs[0]["other_class"] == "Pedestrian"


def test_maximum_cardinality_before_distance_and_closed_gate():
    # Greedy closest pair 1->0 would block the only valid pairing for the first box.
    stats, pairs = compare_frame("0", [obj(0), obj(.95)], [obj(.85), obj(1.95)], CONFIG)
    assert stats["matched"] == 2 and stats["ambiguous_pairs"] == 2
    assert [p["other_index"] for p in pairs] == [0, 1]
    assert stats["numeric_outside"] == 2


def test_dimensions_directed_yaw_and_ungated_confidence():
    a, b = obj(), obj(yaw=.3 + np.pi, score=.1)
    b["box_lidar"][3] += .02
    stats, pairs = compare_frame("0", [a], [b], CONFIG)
    assert stats["matched"] == 1 and stats["numeric_outside"] == 1
    assert pairs[0]["directed_yaw_abs_rad"] == pytest.approx(np.pi)
    assert pairs[0]["dimension_linf_m"] == pytest.approx(.02)


@pytest.mark.parametrize(("a", "b", "expected"), [([], [], True), ([obj()], [], False), ([], [obj()], False)])
def test_empty_sets(a, b, expected):
    stats, _ = compare_frame("0", a, b, CONFIG)
    assert stats["parity"] is expected
    assert stats["matched"] == 0 and stats["max_score_abs"] is None


def test_unmatched_and_published_floor():
    stats, pairs = compare_frame("0", [obj(score=.103)], [obj(x=1.00001)], CONFIG)
    assert stats["matched"] == 0 and stats["ref_only"] == stats["other_only"] == 1
    assert stats["unmatched_near_floor"] == 1
    assert pairs[0]["near_floor"] and not pairs[1]["near_floor"]


def test_failed_frame_is_unscored_even_with_stale_json(tmp_path):
    for label, status in (("a", "ok"), ("b", "failed")):
        folder = tmp_path / label
        folder.mkdir()
        (folder / "summary.json").write_text(json.dumps({"checkpoint_sha256": CONFIG["checkpoint_sha256"]}))
        (folder / "000000.json").write_text(json.dumps([obj()]))
        (folder / "frames.csv").write_text(f"frame,status,boxes,error\n000000,{status},1,example\n")
    report = run(tmp_path / "a", tmp_path / "b", 1, tmp_path / "comparison")
    assert not report["parity"] and report["compared"] == 0 and report["unscored_frames"] == ["000000"]
    with (tmp_path / "comparison" / "frames.csv").open() as f:
        [row] = csv.DictReader(f)
    assert row["status"] == "not_compared" and "example" in row["error"]


def test_malformed_box_cannot_pass():
    a = obj()
    a["box_lidar"][3] = -1
    with pytest.raises(ValueError, match="positive"):
        compare_frame("0", [a], [a], CONFIG)
