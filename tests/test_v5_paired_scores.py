"""Synthetic checks for the post-inference paired score and pilot control gate."""
import csv
import json
from copy import deepcopy
from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import v5_paired_inputs as inputs, v5_paired_scores as scoring


@pytest.mark.parametrize("altered", [None, *scoring.PILOT_EVIDENCE])
def test_three_pilot_evidence_files_are_frozen(tmp_path, altered):
    manifest = {"evidence_sha256": {}}
    for name in scoring.PILOT_EVIDENCE:
        path = tmp_path / name
        path.write_text("frame,count\n001,1\n", encoding="utf-8")
        manifest["evidence_sha256"][name] = scoring.sha(path)
    if altered:
        (tmp_path / altered).write_text("frame,count\n001,2\n", encoding="utf-8")
        with pytest.raises(ValueError, match="pilot evidence"):
            scoring.verify_pilot_evidence(tmp_path, manifest)
    else:
        assert scoring.verify_pilot_evidence(tmp_path, manifest) == manifest["evidence_sha256"]


@pytest.mark.parametrize("change", [None, "tampered_gt", "tampered_map", "missing_table", "extra_path",
                                    "wrong_receipt", "map_catalog", "duplicate"])
def test_scoring_materialization_matches_frozen_receipt(tmp_path, change):
    root = tmp_path / "raw"
    version = scoring.det.frozen.VERSION
    maps = [f"maps/{i:032x}.png" for i in range(4)]
    names = [f"{version}/{t}.json" for t in sorted(scoring.EVAL_TABLES)] + maps
    (root / version).mkdir(parents=True)
    (root / "maps").mkdir()
    records = []
    for name in names:
        path = root / name
        payload = b"[]" if name.endswith(".json") else b"synthetic map bytes"
        if name == f"{version}/map.json":
            catalog = maps if change != "map_catalog" else maps[:-1] + [maps[0]]
            payload = json.dumps([{"filename": m} for m in catalog]).encode()
        path.write_bytes(payload)
        records.append(dict(relative_filename=name, bytes=len(payload), sha256=scoring.sha(path), status="WRITTEN"))
    if change == "missing_table":
        records = [r for r in records if not r["relative_filename"].endswith("/instance.json")]
    if change == "duplicate":
        records.append(records[0])
    if change == "extra_path":
        records.append(dict(records[0], relative_filename="../private.json"))
    receipt = tmp_path / scoring.META_RECEIPT
    with receipt.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    digest = scoring.sha(receipt)
    if change == "wrong_receipt":
        digest = "0"*64
    if change == "tampered_gt":
        (root / version / "sample_annotation.json").write_bytes(b"{}")
    if change == "tampered_map":
        (root / maps[1]).write_bytes(b"*ynthetic map bytes")
    if change:
        with pytest.raises(ValueError):
            scoring.verify_scoring_metadata(root, receipt, digest)
    else:
        result = scoring.verify_scoring_metadata(root, receipt, digest)
        assert result["metadata_receipt_sha256"] == digest and set(result["files"]) == set(names)
        assert len(result["files"]) == 17


def frame_fixture():
    poses = np.eye(4)
    pts = np.array([[10.,0.,1.,.8,0.],[20.,0.,1.,.6,0.],[-2.,0.,0.,.1,0.]],"<f4")
    ref = 1_000_000
    scans = [inputs.LidarScan(str(i),"s",ref-50_000*i,pts.copy(),poses,poses) for i in range(10)]
    rr = np.zeros((2,18))
    rr[:,0],rr[:,8],rr[:,11] = [10.,20.],[2.,-1.],3
    radar = inputs.RadarScan("rr","s",500_000,500_000,rr,poses,poses)
    slots = [s.token for s in scans[1:]][::-1]
    paired = inputs.build_paired_inputs(scans,[radar],reader_tokens=slots,seed=7)
    frame = dict(sample_token="s0", official_stack_sha256=paired.audit["input_sha256"]["Clean"],
                 official_stack_shape=list(paired.inputs["Clean"].shape), reference_lidar_timestamp_us=ref,
                 seed=7, reader_sweeps=[dict(sample_data_token=k,time_lag=int(k)*.05,lidar_path=k) for k in slots],
                 paired=deepcopy(paired.audit), arms=dict.fromkeys(scoring.det.PILOT))
    return frame, paired.lineage


def test_lineage_matches_actual_shapes_causal_assignments_and_shuffled_ids():
    frame, lin = frame_fixture()
    r = scoring.lineage_check(frame,lin,scoring.det.PILOT,lambda _:3)
    assert r["appended"] == r["gated"] == r["nn"] == 10
    assert r["removed"] == 10


@pytest.mark.parametrize("bad",["source","seed","budget","mask","radar_age","time","bytes","rowid"])
def test_control_gate_flags_mismatch(bad):
    frame, lin = frame_fixture()
    raw_size = 3
    if bad == "source":
        lin["source"][0,1] = lin["source"][1,1]
    if bad == "seed":
        frame["seed"] = 99
    if bad == "budget":
        frame["paired"]["counts"][inputs.STATIC] += 1
    if bad == "mask":
        lin["shuffled_velocity_radar"][0] = [-1,-1]
    if bad == "radar_age":
        scan,r,measured,_ = frame["paired"]["radar_reads"][0]
        frame["paired"]["radar_reads"][0] = (scan,r,measured,1_000_001)
    if bad == "time":
        lin["history_dt_seconds"][0] += .05
    if bad == "bytes":
        frame["official_stack_sha256"] = "a"*64
    if bad == "rowid":
        raw_size = 1
    with pytest.raises(ValueError):
        scoring.lineage_check(frame,lin,scoring.det.PILOT,lambda _:raw_size)


def test_losses_and_unsupported_dynamic_scene_remain_in_tables():
    products = {}
    for arm, val in zip(scoring.det.PILOT,[.7,.6,.65,.60,.61,.62]):
        raw = dict(mean_ap=val, nd_score=val, tp_errors=dict.fromkeys(scoring.base.TP_NAMES, .2),
                   mean_dist_aps=dict.fromkeys(scoring.base.CLASSES,val),
                   label_tp_errors={c:dict.fromkeys(scoring.base.TP_NAMES,np.nan)
                                    for c in scoring.base.CLASSES})
        stats = [dict(stratum=s,gt=2,supported_classes=1,mean_ap=val,recall_mean_threshold=.4,ate_at_2m=.1)
                 for s in scoring.sector.STRATA]
        scenes = [dict(stratum="dynamic", scene="supported", frames="40", gt="2", mean_ap=str(val),
                       recall_mean_threshold=".4",ate_at_2m=".1"),
                  dict(stratum="dynamic", scene="empty", frames="37", gt="0", mean_ap="",
                       recall_mean_threshold="",ate_at_2m="")]
        products[arm] = raw,dict(frames=77, scenes=2, metrics=stats),scenes
    out = scoring.compact_tables(scoring.det.PILOT,products,"pilot")
    comparison, = [r for r in out["paired_deltas.csv"] if r["arm"]==inputs.GATED and r["reference"]==inputs.STATIC]
    assert comparison["map_delta_pp"] == pytest.approx(-5.)
    assert all(r["mean_ap_delta_pp"] is None for r in out["scene_comparisons.csv"] if r["scene"]=="empty")
    assert len(out["class_metrics.csv"]) == 60 and len(out["paired_results.csv"]) == 6


def test_pilot_receipt_withheld_after_failed_arm_worker(tmp_path, monkeypatch):
    from importlib import metadata
    monkeypatch.setattr(metadata,"version",lambda _: "synthetic")
    run = tmp_path/"run"
    run.mkdir()
    (run/"summary.json").write_text("{}",encoding="utf-8")
    out = tmp_path/"scored"
    out.mkdir()
    summary = dict(scope="pilot", clean_score_sha256="s", pilot_manifest_sha256="p", lock_sha256="l",
                   arms=list(scoring.det.PILOT))
    monkeypatch.setattr(scoring,"audit_run",lambda args:(summary,{"scene":["token"]},{"checked_frames":1,
                                                                                     "evaluation_data":{}}))
    def failed(*args):
        raise ValueError("synthetic control failure")
    monkeypatch.setattr(scoring,"score_arm",failed)
    with pytest.raises(ValueError, match="control failure"):
        scoring.run_score(SimpleNamespace(run=run,output=out,reserve_gib=0.))
    assert not (out/"pilot_controls.json").exists() and not (out/"score_summary.json").exists()
    assert len(list((out/"attempts").iterdir())) == 1


@pytest.mark.skipif(find_spec("nuscenes") is None,reason="official devkit available in nuScenes environment")
def test_custom_official_worker_selects_all_frames_of_only_requested_scene(tmp_path):
    from PIL import Image
    root = tmp_path/"fake"
    meta = root/"v1.0-trainval"
    meta.mkdir(parents=True)
    Image.new("L",(2,2)).save(root/"map.png")
    db = dict(category=[dict(token="cat",name="vehicle.car")], attribute=[dict(token="att",name="vehicle.parked")],
              visibility=[],instance=[],sensor=[dict(token="L",modality="lidar",channel="LIDAR_TOP")],
              calibrated_sensor=[dict(token="c",sensor_token="L")],ego_pose=[dict(token="e",translation=[0.,0.,0.])],
              log=[dict(token="log")],map=[dict(token="map",log_tokens=["log"],filename="map.png")],
              scene=[],sample=[],sample_data=[],sample_annotation=[])
    preds = {}
    for scene in ("one","two"):
        db["scene"].append(dict(token=scene,name=scene,log_token="log"))
        db["instance"].append(dict(token=scene+"i",category_token="cat"))
        for i in range(2):
            t = scene+str(i)
            db["sample"].append(dict(token=t,scene_token=scene,timestamp=500_000*i))
            db["sample_data"].append(dict(token=t+"sd",sample_token=t,is_key_frame=True,calibrated_sensor_token="c",ego_pose_token="e"))
            b = dict(sample_token=t,translation=[1.,0.,2.],size=[2.,2.,1.],rotation=[1.,0.,0.,0.])
            db["sample_annotation"].append(dict(b,token=t+"a",instance_token=scene+"i",attribute_tokens=["att"],
                                                num_lidar_pts=3,num_radar_pts=0,prev=scene+"0a" if i else "",
                                                next="" if i else scene+"1a"))
            if scene=="one":
                preds[t] = [dict(b,detection_name="car",velocity=[0.,0.],detection_score=.9,attribute_name="vehicle.parked")]
    for k,v in db.items():
        (meta/(k+".json")).write_text(json.dumps(v),encoding="utf-8")
    p = tmp_path/"pred.json"
    p.write_text(json.dumps(dict(meta=scoring.det.meta(inputs.GATED),results=preds)),encoding="utf-8")
    out = tmp_path/"official"
    assert scoring.evaluate_official(root,p,out,["one"]) == 2
    assert not (meta/"splits.json").exists()
    metrics = json.loads((out/"metrics_summary.json").read_bytes())
    assert metrics["mean_dist_aps"]["car"] == pytest.approx(1.) and metrics["meta"]["use_radar"]
