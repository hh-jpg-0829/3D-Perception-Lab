"""Synthetic full-val admission checks without importing the evaluator or opening GT."""
import json
from importlib.util import find_spec
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest

from scripts import v5_score_fullval as score


def metrics(ap=.5003, nds=.607):
    return dict(mean_ap=ap, nd_score=nds, mean_dist_aps=dict.fromkeys(score.CLASSES, .4),
                tp_errors=dict(zip(score.TP_NAMES, (.42, .2, .1, .3, .5))))


@pytest.mark.parametrize("ap,nds,passes", [
    (.5003, .607, True), (.4903, .617, True), (.51031, .607, False), (.5003, .59699, False)])
def test_both_absolute_percentage_point_gates(ap, nds, passes):
    r = score.compact_metrics(metrics(ap, nds))
    assert r["admit_next_stage"] == passes
    assert r["reference_percent"] == {"mAP": 50.03, "NDS": 60.70}
    assert r["signed_delta_pp"]["mAP"] == pytest.approx(100*ap-50.03)
    assert r["official_tp_errors"] == {"mATE": .42, "mASE": .2, "mAOE": .1, "mAVE": .3, "mAAE": .5}
    assert set(r["class_ap_fraction"]) == score.CLASSES


def test_reject_percentage_as_fraction_and_missing_class():
    with pytest.raises(ValueError, match="fractions"):
        score.compact_metrics(metrics(ap=50.03))
    raw = metrics()
    raw["mean_dist_aps"].pop("traffic_cone")
    with pytest.raises(ValueError, match="per-class"):
        score.compact_metrics(raw)


def box(token):
    return dict(sample_token=token, translation=[0, 1, 2], size=[1, 1, 1], velocity=[0, 0],
                rotation=[1, 0, 0, 0], detection_name="car", detection_score=.9, attribute_name="vehicle.parked")


def raw(results):
    return json.dumps(dict(meta=score.SENSOR_FLAGS, results=results)).encode()


def test_empty_predictions_keep_frame_and_500_is_closed_limit():
    expected = {"k": "s1", "j": "s2"}
    r = score.validate_predictions(raw({"k": [box("k")]*500, "j": []}), expected)
    assert r == dict(samples=2, scenes=2, boxes=500, boxes_by_class={"car": 500}, empty_samples=1)
    with pytest.raises(ValueError, match="500"):
        score.validate_predictions(raw({"k": [box("k")]*501, "j": []}), expected)
    with pytest.raises(ValueError, match="missing=1, unexpected=1"):
        score.validate_predictions(raw({"k": [], "x": []}), expected)
    with pytest.raises(ValueError, match="token"):
        score.validate_predictions(raw({"k": [box("j")], "j": []}), expected)
    with pytest.raises(ValueError, match="Duplicate key"):
        score.validate_predictions(raw({}).replace(b'"results": {}', b'"results": {"k":[],"k":[]}'), {"k": "s"})


def test_freeze_rejects_wrong_weights_and_fails_before_gt(tmp_path, monkeypatch):
    h = "a"*64
    report = dict(status="completed", planned=6019, completed=6019, scenes=150, failed_frames=0,
                  unattempted=0, devkit_readback=dict(status="passed", sha256=h), smoke_overlap=dict(frames=100),
                  config_sha256=score.PILLAR_CONFIG_SHA256, base_config_sha256=score.BASE_CONFIG_SHA256,
                  checkpoint_sha256="unrelated")
    hashes = {"cfg": score.PILLAR_CONFIG_SHA256, "base": score.BASE_CONFIG_SHA256, "w": score.PILLAR_WEIGHT_SHA256}
    monkeypatch.setattr(score, "sha256", hashes.get)
    with pytest.raises(ValueError, match="checkpoint"):
        score.validate_receipt(report, "cfg", "base", "w", h)
    report.update(checkpoint_sha256=score.PILLAR_WEIGHT_SHA256)
    score.validate_receipt(report, "cfg", "base", "w", h)
    with pytest.raises(ValueError, match="readback"):
        score.validate_receipt(report, "cfg", "base", "w", "wrong")
    report["failed_frames"] = 1
    (tmp_path/"inference.json").write_text(json.dumps(report), encoding="utf-8")
    (tmp_path/"p.json").write_bytes(raw({}))
    worker = Mock(side_effect=AssertionError("Must not read GT"))
    monkeypatch.setattr(score.subprocess, "run", worker)
    args = ["--predictions", str(tmp_path/"p.json"), "--inference-summary", str(tmp_path/"inference.json"),
            "--dataroot", str(tmp_path/"missing_data"), "--config", "cfg", "--dataset-config", "base",
            "--checkpoint", "w", "--output", str(tmp_path/"out")]
    assert score.main(args) == 1
    worker.assert_not_called()
    assert json.loads((tmp_path/"out"/"clean_metrics.json").read_bytes())["status"] == "failed"


def test_official_shape_split_uses_only_scene_and_sample(tmp_path):
    names = [f"scene-{i}" for i in range(150)]
    scenes = [dict(token=name, name=name) for name in names]
    samples = [dict(token=f"k{i}", scene_token=names[i % 150]) for i in range(6019)]
    (tmp_path/"scene.json").write_text(json.dumps(scenes), encoding="utf-8")
    (tmp_path/"sample.json").write_text(json.dumps(samples), encoding="utf-8")
    assert len(score.expected_tokens(tmp_path, names)) == 6019
    (tmp_path/"sample.json").write_text(json.dumps(samples[:-1]), encoding="utf-8")
    with pytest.raises(ValueError, match="6019"):
        score.expected_tokens(tmp_path, names)


@pytest.mark.skipif(find_spec("nuscenes") is None, reason="official devkit available in nuScenes environment")
def test_actual_devkit_worker_on_two_synthetic_annotations(tmp_path):
    # The real devkit recognizes the name as a val scene. Its contents here are
    # entirely artificial; this fixture cannot pass the 6,019-frame outer gate.
    from PIL import Image

    root = tmp_path/"data"
    table_root = root/"v1.0-trainval"
    table_root.mkdir(parents=True)
    Image.new("L", (2, 2)).save(root/"map.png")
    tables = dict(category=[dict(token="cat", name="vehicle.car")],
                  attribute=[dict(token="att", name="vehicle.parked")], visibility=[],
                  instance=[dict(token="inst", category_token="cat")],
                  sensor=[dict(token="sensor", modality="lidar", channel="LIDAR_TOP")],
                  calibrated_sensor=[dict(token="cal", sensor_token="sensor")],
                  ego_pose=[dict(token="ego", translation=[0., 0., 0.])],
                  log=[dict(token="log")], map=[dict(token="map", log_tokens=["log"], filename="map.png")],
                  scene=[dict(token="s", name="scene-0003", log_token="log")],
                  sample=[], sample_data=[], sample_annotation=[])
    predictions = {}
    for i in range(2):
        token = f"syn{i}"
        b = box(token)
        predictions[token] = [b]
        tables["sample"].append(dict(token=token, scene_token="s", timestamp=i*500_000))
        tables["sample_data"].append(dict(token="sd"+token, sample_token=token, is_key_frame=True,
                                          calibrated_sensor_token="cal", ego_pose_token="ego"))
        tables["sample_annotation"].append(dict(token=f"a{i}", instance_token="inst", sample_token=token,
                                                translation=b["translation"], size=b["size"], rotation=b["rotation"],
                                                attribute_tokens=["att"], num_lidar_pts=5, num_radar_pts=0,
                                                prev="a0" if i else "", next="" if i else "a1"))
    for key, rows in tables.items():
        (table_root/(key+".json")).write_text(json.dumps(rows), encoding="utf-8")
    pred = tmp_path/"pred.json"
    pred.write_bytes(raw(predictions))
    out = tmp_path/"official"
    run = subprocess.run([sys.executable, "-B", str(Path(score.__file__).resolve()), "_devkit_worker",
                          str(root), str(pred), str(out)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    metrics = json.loads((out/"metrics_summary.json").read_bytes())
    assert metrics["mean_dist_aps"]["car"] == pytest.approx(1.0)
    assert (out/"metrics_details.json").stat().st_size > 0
