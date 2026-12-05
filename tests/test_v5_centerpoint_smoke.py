"""Offline, synthetic regression coverage of the V5 detector adapter."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from scripts import v5_centerpoint_smoke as smoke


@pytest.fixture
def sample_files(tmp_path):
    # Exactly the real split dimensions, with synthetic tokens and no annotation table.
    scenes = [dict(token=f"s{i:03d}", name=f"scene-{i:03d}") for i in range(150)]
    samples = [dict(token=f"key{i:04d}", scene_token=scenes[i % 150]["token"], timestamp=i*10)
               for i in range(6019)]
    first, second = samples[0], samples[150]
    identity = [1.0, 0, 0, 0]
    calibration = dict(token="cal", rotation=identity, translation=[1, 0, 0], sensor_token="lid")
    poses = [dict(token=f"p{i}", translation=[i, 0, 0], rotation=identity) for i in range(3)]
    scans = []
    for i, (sample, stamp, is_key) in enumerate(((first, 9, True), (second, 500, False),
                                                 (second, 1508, True))):
        folder = "samples" if is_key else "sweeps"
        scans.append(dict(token=f"d{i}", sample_token=sample["token"], timestamp=stamp,
                          ego_pose_token=f"p{i}", calibrated_sensor_token="cal", is_key_frame=is_key,
                          filename=f"{folder}/LIDAR_TOP/d{i}.pcd.bin", prev=f"d{i-1}" if i else "",
                          next=f"d{i+1}" if i<2 else ""))
    for name, rows in dict(scene=scenes, sample=samples, ego_pose=poses, calibrated_sensor=[calibration],
                           sensor=[dict(token="lid", channel="LIDAR_TOP")], sample_data=scans).items():
        (tmp_path / f"{name}.json").write_text(json.dumps(rows), encoding="utf8")
    ordered = sorted((f'scene-{s["scene_token"][1:]}', s["timestamp"], s["token"]) for s in samples)
    anchors = [dict(scene_name=n, sample_timestamp_us=t, sample_token=s) for n, t, s in ordered[:100]]
    anchors[0].update(lidar_timestamp_us=9, measured_lidar_sweeps=1)
    anchors[1].update(lidar_timestamp_us=1508, measured_lidar_sweeps=3)
    return tmp_path, [s["name"] for s in scenes], anchors


def matrix(record, inverse):
    transform = np.eye(4)
    transform[:3, 3] = np.array(record["translation"]) * (-1 if inverse else 1)
    return transform


def test_causal_history_matches_framework_padding_and_relative_pose(sample_files):
    root, names, anchors = sample_files
    index = smoke.SensorIndex(root, root, anchors, names)
    assert set(index.tables) == {"sample", "sample_data", "calibrated_sensor", "sensor", "ego_pose"}
    first = smoke.make_info(index, anchors[0], matrix)
    assert "gt_boxes" not in first
    assert first["sweeps"] == [dict(lidar_path=first["lidar_path"], sample_data_token="d0",
                                    transform_matrix=None, time_lag=0.0)] * 9
    second = smoke.make_info(index, anchors[1], matrix)
    assert [s["sample_data_token"] for s in second["sweeps"]] == ["d1"] + ["d0"] * 8
    assert second["sweeps"][0]["time_lag"] == pytest.approx(.001008)
    assert np.allclose(second["sweeps"][0]["transform_matrix"][:3, 3], [-1, 0, 0])
    assert np.allclose(second["sweeps"][1]["transform_matrix"][:3, 3], [-2, 0, 0])
    assert index.get_sample_data_path("d1") == str(root / "sweeps/LIDAR_TOP/d1.pcd.bin")


def test_reject_changed_manifest_and_future_history(sample_files):
    root, names, anchors = sample_files
    with pytest.raises(ValueError, match="first 100"):
        smoke.SensorIndex(root, root, anchors[::-1], names)
    index = smoke.SensorIndex(root, root, anchors, names)
    index.tables["sample_data"]["d1"]["timestamp"] = 1509
    with pytest.raises(ValueError, match="noncausal"):
        smoke.make_info(index, anchors[1], matrix)


def test_three_column_cloud_manifest_derives_sweep_count_and_sensor_time(sample_files):
    root, names, anchors = sample_files
    minimal = [{k: a[k] for k in ("scene_name", "sample_token", "sample_timestamp_us")}
               for a in anchors]
    index = smoke.SensorIndex(root, root, minimal, names)
    info = smoke.make_info(index, minimal[1], matrix)
    assert info["lidar_timestamp_us"] == 1508
    assert info["measured_lidar_sweeps"] == 3
    assert len(info["sweeps"]) == 9


def test_path_and_measured_count_guards(sample_files):
    root, names, anchors = sample_files
    index = smoke.SensorIndex(root, root, anchors, names)
    with pytest.raises(ValueError, match="measured history"):
        smoke.make_info(index, dict(anchors[1], measured_lidar_sweeps=10), matrix)
    with pytest.raises(ValueError, match="path"):
        smoke.lidar_filename(dict(is_key_frame=True, filename="samples/LIDAR_TOP/../leak.pcd.bin"))
    with pytest.raises(KeyError):
        index.get("sample_annotation", "anything")


def test_weight_audit_rejects_partial_matching_and_extra_keys():
    class FakeModel:
        def state_dict(self):
            return dict(weight=1, running_mean=0)

        def _load_state_dict(self, disk, *, strict):
            assert not strict
            return self.state_dict(), {k: v for k, v in disk.items() if k in self.state_dict() and v}

        def load_state_dict(self, values, *, strict):
            assert strict and set(values) == set(self.state_dict())

    good = dict(weight=1, running_mean=1)
    assert smoke.audit_weights(FakeModel(), good)["valid"]
    report = smoke.audit_weights(FakeModel(), dict(weight=1, running_mean=0, extra=3))
    assert not report["valid"] and report["missing"] == ["running_mean"] and report["extra"] == ["extra"]


@pytest.mark.parametrize("omit_slot", [False, True])
def test_records_real_reader_order_and_checks_padding_multiplicity(omit_slot):
    class Reader:
        def get_sweep(self, sweep_info):
            n = int(sweep_info["sample_data_token"])
            return np.zeros((n, 4)), np.full((n, 1), sweep_info["time_lag"])

        def get_lidar_with_sweeps(self, index, max_sweeps=1):
            sweeps = self.infos[index]["sweeps"]
            order = np.random.choice(len(sweeps), max_sweeps-1, replace=False)
            for j in order[:len(order)-int(omit_slot)]:
                self.get_sweep(sweeps[j])
            return np.zeros((1, 5), dtype=np.float32)

    data = smoke.audited_dataset(Reader)()
    planned = [dict(sample_data_token=str(i), lidar_path=f"sweeps/LIDAR_TOP/{i}.pcd.bin",
                    time_lag=i * .05) for i in (1, 2, 3, 3, 3, 3, 3, 3, 3)]
    data.infos = [dict(sweeps=planned)]
    expected_rng = np.random.RandomState(53)
    expected_order = expected_rng.choice(9, 9, replace=False)
    state = np.random.get_state()
    try:
        np.random.seed(53)
        if omit_slot:
            with pytest.raises(ValueError, match="padding"):
                data.get_lidar_with_sweeps(0, max_sweeps=10)
            assert len(data.reader_sweeps) == 8
        else:
            data.get_lidar_with_sweeps(0, max_sweeps=10)
            assert data.reader_sweeps == [dict(planned[j], points_after_ego_filter=int(
                planned[j]["sample_data_token"])) for j in expected_order]
            assert [s["sample_data_token"] for s in data.reader_sweeps] != [
                s["sample_data_token"] for s in planned]
        assert np.random.random_sample() == expected_rng.random_sample()
    finally:
        np.random.set_state(state)


def test_token_seed_repeatable_and_failures_do_not_become_predictions(monkeypatch, tmp_path):
    assert smoke.seed_for_token("a", 3) == smoke.seed_for_token("a", 3)
    assert smoke.seed_for_token("a", 3) != smoke.seed_for_token("b", 3)
    def failed_setup(args, report, results):
        raise ValueError("Missing calibration")
    monkeypatch.setattr(smoke, "run", failed_setup)
    out = tmp_path / "new"
    monkeypatch.setattr(sys, "argv", ["smoke", "--dataroot", ".", "--anchors", "fake.csv",
                                     "--checkpoint", "fake.pth", "--output", str(out), "--limit", "1"])
    with pytest.raises(ValueError, match="calibration"):
        smoke.main()
    summary = json.loads((out / "summary.json").read_text(encoding="utf8"))
    assert (summary["status"], summary["completed"], summary["failed_frames"], summary["unattempted"]) == (
        "failed", 0, 0, 1)
    assert summary["official_metrics_computed"] is False
    assert json.loads((out / "smoke_predictions.json").read_text(encoding="utf8"))["results"] == {}
    with pytest.raises(FileExistsError):
        smoke.main()


def test_official_devkit_reads_synthetic_results_and_checks_tokens(tmp_path):
    pytest.importorskip("nuscenes")
    results = {"empty": [], "s": [dict(sample_token="s", translation=[1., 2., 0.],
                                       size=[2., 4., 1.], rotation=[1., 0., 0., 0.],
                                       velocity=[1., 0.], detection_name="car", detection_score=.8,
                                       attribute_name="vehicle.moving")]}
    output = tmp_path / "predictions.json"
    smoke.write_json(output, dict(meta=smoke.SENSOR_FLAGS, results=results))
    read = smoke.verify_prediction_file(output, {"empty": 0, "s": 1})
    assert (read["sample_tokens"], read["boxes"], read["sha256"]) == (2, 1, smoke.sha256(output))
    with pytest.raises(ValueError, match="tokens"):
        smoke.verify_prediction_file(output, {"s": 1})
    with pytest.raises(ValueError, match="count"):
        smoke.verify_prediction_file(output, {"empty": 0, "s": 0})
    results["s"][0]["sample_token"] = "other"
    other = tmp_path / "mismatched.json"
    smoke.write_json(other, dict(meta=smoke.SENSOR_FLAGS, results=results))
    with pytest.raises(ValueError, match="sample_token mismatch"):
        smoke.verify_prediction_file(other, {"empty": 0, "s": 1})


def test_reader_failure_prevents_completed_status_and_preserves_json(tmp_path, monkeypatch):
    def synthetic_inference(args, report, results):
        results["key"] = []
    def reject(path, expected):
        assert json.loads(path.read_bytes())["results"] == {"key": []}
        assert expected == {"key": 0}
        raise ValueError("Reader rejected detection format")
    monkeypatch.setattr(smoke, "run", synthetic_inference)
    monkeypatch.setattr(smoke, "verify_prediction_file", reject)
    output = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["smoke", "--dataroot", ".", "--anchors", "a.csv",
                                     "--checkpoint", "demo.pth", "--output", str(output), "--limit", "1"])
    with pytest.raises(ValueError, match="Reader rejected"):
        smoke.main()
    summary = json.loads((output / "summary.json").read_bytes())
    assert summary["status"] == "failed" and summary["devkit_readback"]["status"] == "failed"
    assert summary["completed"] == 1 and summary["official_metrics_computed"] is False
