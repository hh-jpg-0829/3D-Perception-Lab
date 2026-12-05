"""Synthetic coverage for reusing canonical Clean predictions without re-inference."""
import csv
import hashlib
from types import SimpleNamespace

import pytest

from scripts import v5_fullval_continue as continuation


def example():
    token = "synthetic-token"
    sweep = dict(sample_data_token="sd", lidar_path="samples/LIDAR_TOP/sd.pcd.bin", time_lag=0.)
    frame = dict(sample_token=token, scene_name="scene-A", seed=continuation.frozen.seed_for_token(token, 7),
                 reference_lidar_path=sweep["lidar_path"], lidar_timestamp_us=9, measured_lidar_sweeps=1,
                 planned_sweeps=[sweep.copy() for _ in range(9)], boxes=0,
                 reader_sweeps=[dict(sweep, points_after_ego_filter=1) for _ in range(9)])
    info = dict(lidar_path=sweep["lidar_path"], lidar_timestamp_us=9, measured_lidar_sweeps=1,
                sweeps=[dict(sweep, transform_matrix=None) for _ in range(9)])
    return token, frame, info


def test_prefix_matches_actual_token_plan_and_padding_and_never_runs_predict(monkeypatch):
    token, frame, info = example()
    index = SimpleNamespace(scenes={"scene-A": [token]}, get=lambda table, t: dict(timestamp=10))
    anchors = [dict(sample_token=token, sample_timestamp_us="10", scene_name="scene-A")]
    frames, boxes = {token: frame}, {token: []}
    ids, files = continuation.prefix_inputs(anchors, frames, boxes, {token: info}, index, 7)
    assert files == {info["lidar_path"]}
    def no_forward(*args):
        raise AssertionError("A reused token must not cause a detector forward")
    monkeypatch.setattr(continuation.full, "predict", no_forward)
    record = continuation.select_record(token, 0, "scene-A", ids, frames, boxes, None, None, None, index, 7)
    assert record == dict(frame=frame, predictions=[], origin="reused_canonical_frozen_prefix")
    boxes[token].append({"injected": True})
    with pytest.raises(ValueError, match="Changed frozen"):
        continuation.select_record(token, 0, "scene-A", ids, frames, boxes, None, None, None, index, 7)


@pytest.mark.parametrize("mutation", ["future", "wrong_path", "missing_slot", "wrong_seed", "scene"])
def test_no_prefix_if_any_recorded_input_changes(mutation):
    token, frame, info = example()
    if mutation == "future":
        info["sweeps"][3]["time_lag"] = -0.05
    if mutation == "wrong_path":
        info["lidar_path"] = "samples/LIDAR_TOP/different.pcd.bin"
    if mutation == "missing_slot":
        frame["reader_sweeps"].pop()
    if mutation == "wrong_seed":
        frame["seed"] += 10
    if mutation == "scene":
        frame["scene_name"] = "scene-B"
    index = SimpleNamespace(scenes={"scene-A": [token]}, get=lambda table, t: dict(timestamp=10))
    anchors = [dict(sample_token=token, sample_timestamp_us="10", scene_name="scene-A")]
    with pytest.raises(ValueError, match="Canonical"):
        continuation.prefix_inputs(anchors, {token: frame}, {token: []}, {token: info}, index, 7)


def test_fresh_prediction_uses_original_predict_and_is_tagged(monkeypatch):
    def predict(model, data, idx, names, index, scene, seed):
        assert (idx, scene, seed) == (3, "s", 7)
        return dict(sample_token="fresh", boxes=0), []
    monkeypatch.setattr(continuation.full, "predict", predict)
    r = continuation.select_record("fresh", 3, "s", {"old": "sha"}, {}, {}, None, None, None, None, 7)
    assert r["origin"] == "fresh_inference" and r["frame"]["sample_token"] == "fresh"


def test_materialization_sizes_digests_and_missing_file(tmp_path):
    names = {"samples/LIDAR_TOP/a.pcd.bin", "sweeps/LIDAR_TOP/b.pcd.bin"}
    prefix = {"samples/LIDAR_TOP/a.pcd.bin"}
    receipt = tmp_path/"v1.0-trainval01_blobs.csv"
    with receipt.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["relative_filename", "bytes", "sha256", "status"])
        writer.writeheader()
        for i, name in enumerate(sorted(names)):
            p = tmp_path/name
            p.parent.mkdir(parents=True, exist_ok=True)
            data = bytes([i])*20
            p.write_bytes(data)
            writer.writerow(dict(relative_filename=name, bytes=20, sha256=hashlib.sha256(data).hexdigest(),
                                 status="WRITTEN"))
    sizes = dict.fromkeys(prefix, 20)
    r = continuation.validate_files(tmp_path, names, prefix, sizes, [receipt])
    assert r["all"]["bytes"] == 40 and r["prefix"]["files"] == 1
    with pytest.raises(ValueError, match="Missing materialization"):
        continuation.validate_files(tmp_path, names | {"sweeps/LIDAR_TOP/lost.pcd.bin"}, prefix, sizes, [receipt])
    (tmp_path/next(iter(prefix))).write_bytes(bytes([99])*20)
    with pytest.raises(ValueError, match="content/size"):
        continuation.validate_files(tmp_path, names, prefix, sizes, [receipt])


def test_verify_six_sensor_tables_including_poses_against_receipt_only(tmp_path):
    meta = tmp_path/"v1.0-trainval"
    meta.mkdir()
    receipt = tmp_path/"meta.csv"
    with receipt.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=["relative_filename", "bytes", "sha256", "status"])
        w.writeheader()
        for table in [*continuation.full.TABLES, "sample_annotation"]:
            data = b"[]"
            if table != "sample_annotation":
                (meta/(table+".json")).write_bytes(data)
            w.writerow(dict(relative_filename="v1.0-trainval/"+table+".json", bytes=2,
                            sha256=hashlib.sha256(data).hexdigest(), status="WRITTEN"))
    assert set(continuation.verify_metadata(meta, receipt)) == set(continuation.full.TABLES)
    (meta/"ego_pose.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="ego_pose"):
        continuation.verify_metadata(meta, receipt)
