from copy import deepcopy
import json

import pytest

from perception_lab.world_model.full_windows import index_scene, keyframe_windows, split_trainval


def records(prefix, delay=0):
    return [dict(token=f"{prefix}{i}", sample_token=f"q{i}", timestamp=1000000 + i*49000 + delay,
                 prev=f"{prefix}{i-1}" if i else "", next=f"{prefix}{i+1}" if i < 30 else "",
                 is_key_frame=i % 10 == 0) for i in range(31)]


def test_split_order_independent_disjoint_and_complete():
    train = [f"s{i}" for i in range(700)]
    val = [f"v{i}" for i in range(150)]
    split = split_trainval(train,val)
    assert [len(split[k]) for k in ("train", "dev", "val")] == [630,70,150]
    assert set(split["train"]).isdisjoint(split["dev"])
    assert set(split["train"] + split["dev"]) == set(train)
    assert split == split_trainval(train[::-1],val[::-1])
    val[0] = train[0]
    with pytest.raises(ValueError):
        split_trainval(train,val)


def test_history_targets_masks_and_timing():
    lidar, cam, radar = records("l"), records("c", 500), records("r",-2000)
    ordered = index_scene({"name":"demo"},lidar,cam,radar)
    pairs, counts = keyframe_windows(ordered,"dev")
    assert counts == {"anchors":4,"windows":2,"incomplete_lidar_window":2}
    inputs, targets = pairs[0]
    assert inputs["anchor"] == targets["anchor"] == "l10"
    assert [r["lidar"] for r in inputs["history"]] == ["l4","l6","l8","l10"]
    assert inputs["history"][-1]["cam"] == "c9"
    assert inputs["history"][-1]["radar"] == "r10"
    assert all(max(r["cam_us"],r["radar_us"]) <= r["lidar_us"] for r in inputs["history"])
    assert [r["annotation_sample"] for r in targets["targets"]] == ["q10",None,None,"q20"]
    assert [r["delta_us"] for r in targets["targets"]] == [0,98000,294000,490000]
    assert "targets" not in inputs
    # Future frame identity changes cannot affect the earlier input token bundle.
    altered = deepcopy(lidar)
    altered[12]["sample_token"] = "other-target"
    assert keyframe_windows(index_scene({"name":"demo"},altered,cam,radar),"dev")[0][0][0] == inputs


def test_boundaries_and_missing_modality():
    lidar = records("l")
    cam = records("c", 900000)
    radar = records("r")
    windows, counts = keyframe_windows(index_scene({"name":"demo"},lidar,cam,radar),"dev")
    assert not windows and counts["incomplete_causal_modalities"] == 2
    lidar[0]["prev"] = "other-scene"
    with pytest.raises(ValueError,match="cross-scene"):
        index_scene({"name":"demo"},lidar,cam,radar)


def test_file_audit_distinguishes_metadata_from_real_payloads(tmp_path):
    from scripts.v23_full_dataset_audit import audit

    meta = tmp_path / "v1.0-mini"
    meta.mkdir()
    channels = ("LIDAR_TOP","CAM_FRONT","RADAR_FRONT")
    tables = {"scene":[{"name":"demo","token":"scene","nbr_samples":4}],
              "sample":[{"token":f"q{i}","scene_token":"scene"} for i in range(0,31,10)],
              "sensor":[], "calibrated_sensor":[], "ego_pose":[{"token":"p"}],
              "sample_annotation":[], "sample_data":[]}
    for ch in channels:
        tables["sensor"].append({"token":ch,"channel":ch})
        tables["calibrated_sensor"].append(dict(token=ch, sensor_token=ch,
            translation=[0,0,0], rotation=[1,0,0,0], camera_intrinsic=[[1,0,1],[0,1,1],[0,0,1]]))
        for i,row in enumerate(records(ch)):
            name = f"{'samples' if row['is_key_frame'] else 'sweeps'}/{ch}/{i}.bin"
            row.update(filename=name,width=0,height=0,sample_token=f"q{(i+9)//10*10}",
                       calibrated_sensor_token=ch,ego_pose_token="p")
            tables["sample_data"].append(row)
    for name, data in tables.items():
        (meta / f"{name}.json").write_text(json.dumps(data))
    for dirname in ("index","missing","verified"):
        (tmp_path / dirname).mkdir()
    audit(tmp_path,"v1.0-mini",tmp_path/"index",metadata_only=True)
    assert not json.loads((tmp_path/"index"/"audit.json").read_text())["payload_size_verified"]
    with pytest.raises(FileNotFoundError):
        audit(tmp_path,"v1.0-mini",tmp_path/"missing")
    assert not (tmp_path/"missing"/"audit.json").exists()
    for row in tables["sample_data"]:
        path = tmp_path / row["filename"]
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_bytes(bytes(20))
    audit(tmp_path,"v1.0-mini",tmp_path/"verified")
    result = json.loads((tmp_path/"verified"/"audit.json").read_text())
    assert result["payload_size_verified"] and result["unique_payloads"] == 93
    assert result["windows_by_split"]["mini_smoke"]["windows"] == 2
    assert (tmp_path/"verified"/"inputs.jsonl").read_bytes() == (tmp_path/"index"/"inputs.jsonl").read_bytes()


def test_shared_physical_file_quarantine_is_symmetric_and_retains_own_pose():
    from scripts.v23_full_dataset_audit import alias_quarantine, touches_quarantined_file

    rows = [dict(token=k, sample_token=k, timestamp=1, ego_pose_token="p"+k,
                 calibrated_sensor_token="c"+k) for k in ("a", "b", "c", "d")]
    owners = {"a":"train","b":"dev","c":"val","d":"val"}
    blocked, manifest = alias_quarantine({"rad1":rows[:2],"rad2":rows[2:]},
                                         {k:k for k in owners}, owners)
    assert blocked == {"a","b"} and len(manifest) == 2
    assert [(e["ego_pose_token"],e["calibrated_sensor_token"]) for e in manifest[0]["records"]] == [
        ("pa","ca"),("pb","cb")]
    targets = {"targets":[{"lidar":"z"}]}
    for token in ("a", "b", "c", "d"):
        inputs = {"history":[{"lidar":"x","cam":"y","radar":token}]}
        assert touches_quarantined_file(inputs,targets,blocked) == (token in ("a","b"))
    assert touches_quarantined_file(inputs,{"targets":[{"lidar":"a"}]},blocked)
    rows[0]["timestamp"] += 1
    with pytest.raises(ValueError,match="Inconsistent"):
        alias_quarantine({"rad1":rows[:2]},{k:k for k in owners},owners)
