"""Offline fixtures for frozen detector handoff integrity and process boundaries."""
import csv
import io
import json
import shutil
import tarfile
from types import SimpleNamespace

from PIL import Image
import pytest

from scripts import v23_full_centerpoint as cp


def recipes():
    methods=["static","M7_seed_7"]
    roster={"t1":("scene-1","lidar-1"),"t2":("scene-1","lidar-2")}
    rows=[]
    for method in methods:
        for budget in (512,1024):
            for token,(scene,anchor) in roster.items():
                first=token=="t1"
                rows.append(dict(arm=method,budget=budget,sample_token=token,split="val",dataset_version="v1.0-trainval",
                    format=cp.FORMAT,scene=scene,anchor_lidar_token=anchor,status="fallback_visible_only" if first else "ok",
                    reason="no_history" if first else "",relative_path="" if first else "donor.npy",
                    donor_sha256="" if first else "e"*64,visible_path="visible.npy",visible_sha256="d"*64,
                    sha256="c"*64,points=100 if first else budget+100))
    return rows,roster,methods


def test_roster_preserves_visible_only_frames_and_common_budgets():
    rows,roster,methods=recipes()
    matrix=cp.input_matrix(rows,roster,methods,[512,1024])
    assert len(matrix)==4
    assert all(set(frames)==set(roster) for frames in matrix.values())
    assert all(frames["t1"]["status"]=="fallback_visible_only" for frames in matrix.values())
    assert cp.modalities("M1_seed_7")==cp.frozen.SENSOR_FLAGS
    assert cp.modalities("M7_seed_7")["use_camera"] and cp.modalities("M7_seed_7")["use_radar"]
    assert cp.modalities("static_matched")["use_radar"] and not cp.modalities("static")["use_radar"]


@pytest.mark.parametrize("change",["missing","duplicate","foreign","sensor","empty-fallback","fake-donor","unregistered"])
def test_invalid_export_cannot_silently_remove_or_replace_frames(change):
    rows,roster,methods=recipes()
    if change=="missing":
        rows.pop()
    elif change=="duplicate":
        rows.append(rows[0])
    elif change=="foreign":
        rows[0]["sample_token"]="other"
    elif change=="sensor":
        rows[0]["anchor_lidar_token"]="same-time-camera"
    elif change=="empty-fallback":
        rows[0]["points"]=0
    elif change=="fake-donor":
        rows[0]["relative_path"]="donor.npy"
    else:
        rows[0]["arm"]="unregistered"
    with pytest.raises(ValueError):
        cp.input_matrix(rows,roster,methods,[512,1024])


def test_export_keeps_fallback_detections_and_checks_both_ledger_and_shard(tmp_path):
    arm,budget,identity="static",512,"frozen"
    rows=[dict(sample_token="a",scene="s",arm=arm,budget=budget,source_sha256="a"*64,points=82,
               status="fallback_visible_only",reason="no_history",boxes=[{"sample_token":"a"}],inference_ms=3.),
          dict(sample_token="b",scene="s",arm=arm,budget=budget,source_sha256="b"*64,points=700,
               status="inference_error",source_status="ok",reason="RuntimeError",boxes=[])]
    blob=dict(protocol=identity,records=rows,records_sha256=cp.digest(rows))
    cp.save_new(tmp_path/"scenes/s.json",blob)
    for _ in range(2):
        cp.save_prediction_export(tmp_path,identity,arm,budget,{"s":["a","b"]})
    assert cp.load(tmp_path/"predictions.json")["results"]=={"a":[{"sample_token":"a"}],"b":[]}
    assert cp.load(tmp_path/"inference_receipt.json")["status"]=={"fallback_visible_only":1,"inference_error":1}
    with (tmp_path/"frames.csv").open(encoding="utf8",newline="") as f:
        assert [r["source_status"] for r in csv.DictReader(f)]==["fallback_visible_only","ok"]
    (tmp_path/"frames.csv").write_text("tampered\n",encoding="utf8")
    with pytest.raises(ValueError,match="CSV"):
        cp.save_prediction_export(tmp_path,identity,arm,budget,{"s":["a","b"]})
    rows[0]["points"]-=1
    with pytest.raises(ValueError,match="shard"):
        cp.check_shard(blob,identity,["a","b"],arm,budget)


def make_overlap_fixture(root,smoke_frames,mutate=False):
    methods=["static"]
    cp.save_new(root/"inference_protocol.json",dict(methods=methods,budgets=[512,1024],smoke_frames=smoke_frames))
    for budget in (512,1024):
        directory=root/f"static__{budget}"
        n=100 if smoke_frames else 6019
        results={str(i):[] for i in range(n)}
        if mutate:
            results["3"]=[{"sample_token":"3"}]
        pred=directory/"predictions.json"
        cp.save_new(pred,dict(meta=cp.modalities("static"),results=results))
        cp.save_new(directory/"inference_receipt.json",dict(frames=n,status={"ok":n},prediction_sha256=cp.frozen.sha256(pred)))


@pytest.mark.parametrize("mutate",[False,True])
def test_independent_smoke_full_overlap(tmp_path,mutate):
    args=SimpleNamespace(smoke=tmp_path/"smoke",inference=tmp_path/"full",output=tmp_path/"overlap.json")
    make_overlap_fixture(args.smoke,100)
    make_overlap_fixture(args.inference,0,mutate)
    if mutate:
        with pytest.raises(ValueError,match="differs"):
            cp.compare_smoke(args)
    else:
        cp.compare_smoke(args)
        cp.compare_smoke(args)
        assert [r["identical_samples"] for r in cp.load(args.output)["comparisons"]]==[100,100]


def test_only_required_devkit_map_is_extracted(tmp_path,monkeypatch):
    import v5_archive_members as archives
    space=shutil.disk_usage(tmp_path)
    monkeypatch.setattr(archives.shutil,"disk_usage",lambda _:type(space)(16<<30,1<<30,15<<30))
    root=tmp_path/"data"
    mapname="maps/"+"a"*32+".png"
    metadata=root/"v1.0-trainval/map.json"
    metadata.parent.mkdir(parents=True)
    metadata.write_text(json.dumps([{"filename":mapname}]),encoding="utf8")
    stream=io.BytesIO()
    Image.new("L",(2,3),42).save(stream,format="PNG")
    payload=stream.getvalue()
    archive=tmp_path/"metadata.tgz"
    with tarfile.open(archive,"w:gz") as tar:
        for name in [mapname,"misc/private.txt"]:
            m=tarfile.TarInfo(name)
            m.size=len(payload)
            tar.addfile(m,io.BytesIO(payload))
    args=SimpleNamespace(root=root,archive=archive,output=tmp_path/"verified")
    cp.prepare_maps(args)
    assert (root/mapname).read_bytes()==payload and not (root/"misc/private.txt").exists()
    assert cp.load(args.output/"map_hashes.json")=={mapname:cp.frozen.sha256(root/mapname)}


def scene_metric(frames,ap,recall,ate):
    return dict(frames=frames,mean_ap=ap,recall_mean_threshold=recall,ate_at_2m=ate)


def test_paired_sector_bootstrap_uses_whole_scenes_and_metric_specific_denominators():
    candidate={"a":scene_metric(1,.5,0.,.6),"b":scene_metric(99,.8,.3,None),
               "c":scene_metric(5,None,None,.5),"d":scene_metric(9,None,None,None)}
    reference={"a":scene_metric(1,.1,.0,.9),"b":scene_metric(99,.6,.4,.8),
               "c":scene_metric(5,None,None,.1),"d":scene_metric(9,None,None,None)}
    rows=cp.sector_scene_bootstrap("gated",512,candidate,reference)
    assert rows==cp.sector_scene_bootstrap("gated",512,dict(reversed(list(candidate.items()))),reference)
    ap,recall,ate=rows
    assert all(r["total_scenes"]==4 and r["paired_scenes"]==2 and r["executed_draws"]==10000 for r in rows)
    assert (ap["mean_delta"],ap["ci95_lower"],ap["ci95_upper"])==pytest.approx((30,20,40))
    assert (recall["mean_delta"],recall["ci95_lower"],recall["ci95_upper"])==pytest.approx((-5,-10,0))
    assert (ate["mean_delta"],ate["ci95_lower"],ate["ci95_upper"])==pytest.approx((.05,-.3,.4))
    assert ap["delta_unit"]=="pp" and ate["delta_unit"]=="m" and ap["bootstrap_seed"]==20261207
    assert ap["missing_scene_names"]=="c|d" and ate["missing_scene_names"]=="b|d"
    assert ate["candidate_missing"]=="b|d" and ate["static_missing"]=="d"


def test_paired_sector_bootstrap_retains_null_and_single_scene_outcomes():
    rows=cp.sector_scene_bootstrap("gated",1024,{"a":scene_metric(9,None,None,0.)},
                                  {"a":scene_metric(9,None,None,.1)})
    assert rows[0]["mean_delta"] is None and rows[0]["paired_scenes"]==0
    assert rows[2]["mean_delta"]==pytest.approx(-.1) and rows[2]["paired_scenes"]==1
    assert all(r["ci95_lower"] is None and r["ci95_upper"] is None and r["executed_draws"]==0 for r in rows)


def test_paired_sector_bootstrap_rejects_unpaired_rosters_or_frame_counts():
    a=scene_metric(9,.1,.3,.4)
    with pytest.raises(ValueError,match="roster"):
        cp.sector_scene_bootstrap("gated",512,{"a":a},{"b":a})
    with pytest.raises(ValueError,match="frame counts"):
        cp.sector_scene_bootstrap("gated",512,{"a":a},{"a":{**a,"frames":8}})
