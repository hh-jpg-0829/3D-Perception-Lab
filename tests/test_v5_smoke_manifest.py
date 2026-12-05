"""Synthetic nuScenes tables; no dataset, annotation, devkit or sensor file needed."""
import json

import pytest

from scripts.v5_smoke_manifest import load_split, plan


def metadata(root):
    tables = {name: [] for name in ("scene", "sample", "sample_data", "sensor", "calibrated_sensor")}
    for ch in ("LIDAR_TOP", "RADAR_FRONT"):
        tables["sensor"].append(dict(token=ch, channel=ch))
        tables["calibrated_sensor"].append(dict(token=ch, sensor_token=ch))
    # Put the earlier-clock scene last by name. RADAR timestamps overlap across scenes.
    for name, total, base in (("scene-Z", 3, 0), ("scene-A", 99, 0), ("train", 2, 0)):
        tables["scene"].append(dict(name=name, token=name))
        for i in range(total):
            at = base + 100*i
            s = f"{name}-s{i}"
            tables["sample"].append(dict(token=s, scene_token=name, timestamp=at))
            for k in range(2*i, 2*i+2):
                token = f"{name}-l{k}"
                is_key = k % 2 == 0
                folder = "samples" if is_key else "sweeps"
                tables["sample_data"].append(
                    dict(token=token, sample_token=s, calibrated_sensor_token="LIDAR_TOP",
                         timestamp=base+50*k, is_key_frame=is_key,
                         filename=f"{folder}/LIDAR_TOP/{token}.pcd.bin",
                         prev=f"{name}-l{k-1}" if k else "",
                         next=f"{name}-l{k+1}" if k+1 < 2*total else ""))
            if i == 1:
                tables["sample_data"].append(dict(
                    token=name+"-r", sample_token=s, calibrated_sensor_token="RADAR_FRONT",
                    timestamp=at, is_key_frame=True, filename=f"samples/RADAR_FRONT/{name}.pcd"))
    for name, rows in tables.items():
        (root/(name+".json")).write_text(json.dumps(rows[::-1]), encoding="utf-8")
    return tables


def test_exact_count_past_radar_and_physical_history(tmp_path):
    metadata(tmp_path)
    names = ["scene-Z", "scene-A"]
    windows, sweeps, members, full = plan(tmp_path, names)
    assert len(windows) == 100 and full == 102
    assert windows[0]["sample_token"] == "scene-A-s0"
    assert windows[-1]["sample_token"] == "scene-Z-s0"
    assert windows[-1]["missing_causal_radar"] == windows[-1]["measured_lidar_sweeps"] == 1
    second = [r for r in sweeps if r["sample_token"] == "scene-A-s1"]
    assert [r["lidar_timestamp_us"] for r in second] == [100, 50, 0]
    assert [r["radar_token"] for r in second] == ["scene-A-r", "", ""]
    last_a = [r for r in sweeps if r["sample_token"] == "scene-A-s98"]
    assert [r["lidar_age_us"] for r in last_a] == list(range(0, 500, 50))
    assert all(r["radar_token"] == "" or r["radar_timestamp_us"] <= r["lidar_timestamp_us"] for r in sweeps)
    paths = [r["relative_filename"] for r in members]
    assert paths == sorted(set(paths))
    assert not any("train-" in p or "scene-Z-r" in p for p in paths)
    assert sum(r["window_references"] for r in members) == len(sweeps) + sum(bool(r["radar_token"]) for r in sweeps)


def test_invalid_link_fails_before_emitting_a_window(tmp_path):
    tables = metadata(tmp_path)
    first = next(r for r in tables["sample_data"] if r["token"] == "scene-Z-l0")
    first["prev"] = "scene-A-l1"
    (tmp_path/"sample_data.json").write_text(json.dumps(tables["sample_data"]), encoding="utf-8")
    with pytest.raises(ValueError, match="cross-scene"):
        plan(tmp_path, ["scene-A", "scene-Z"])


def test_refuse_unofficial_val_list_and_short_manifest(tmp_path):
    names = tmp_path/"val.json"
    names.write_text('["scene-A", "scene-Z"]', encoding="utf-8")
    with pytest.raises(ValueError, match="official"):
        load_split(names)
    metadata(tmp_path)
    with pytest.raises(ValueError, match="only 99"):
        plan(tmp_path, ["scene-A"])
