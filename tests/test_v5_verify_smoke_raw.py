"""Offline raw binary fixtures with explicit sample/pose/calibration references."""
import json

import numpy as np
import pytest

from scripts.v5_verify_smoke_raw import RADAR_FIELDS, RADAR_FLOATS, inspect, inspect_radar


def radar_bytes(count, empty=False):
    kinds = ["F" if name in RADAR_FLOATS else "I" for name in RADAR_FIELDS]
    sizes = ["4" if k == "F" else ("2" if name == "id" else "1")
             for name, k in zip(RADAR_FIELDS, kinds)]
    header = ("# Fixture\nVERSION 0.7\nFIELDS "+" ".join(RADAR_FIELDS)+"\nSIZE "+" ".join(sizes)
              +"\nTYPE "+" ".join(kinds)+"\nCOUNT "+" ".join(["1"]*18)
              +f"\nWIDTH {count}\nHEIGHT 1\nPOINTS {count}\nDATA binary\n").encode("ascii")
    dtype = np.dtype([(n, "<"+k.lower()+s) for n, k, s in zip(RADAR_FIELDS, kinds, sizes)])
    values = np.zeros(count, dtype=dtype)
    values["vx_comp"] = np.nan if empty else 5.0
    return header + values.tobytes() + bytes(4096-len(header))


def fixture(root):
    meta = root/"v1.0-trainval"
    meta.mkdir()
    sensor_names = ["LIDAR_TOP", "RADAR_FRONT"]
    identity = dict(translation=[0, 0, 0], rotation=[1, 0, 0, 0])
    def row(token, channel, time, key, prev="", nxt=""):
        rel = f"{'samples' if key else 'sweeps'}/{channel}/{token}.pcd"
        if channel == "LIDAR_TOP":
            rel += ".bin"
        p = root/rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(np.zeros((2, 5), "<f4").tobytes() if channel == "LIDAR_TOP" else radar_bytes(1, token == "r"))
        return dict(token=token, calibrated_sensor_token=channel, ego_pose_token=token, sample_token="anchor",
                    timestamp=time, is_key_frame=key, filename=rel, prev=prev, next=nxt)
    rows = [row("a", sensor_names[0], 100, True, "b"), row("b", sensor_names[0], 95, False, nxt="a"),
            row("r", sensor_names[1], 98, True), row("future", sensor_names[1], 101, False)]
    tables = dict(scene=[dict(token="s", name="scene")], sample=[dict(token="anchor", scene_token="s", timestamp=101)],
                  sensor=[dict(token=n, channel=n) for n in sensor_names],
                  calibrated_sensor=[dict(token=n, sensor_token=n, **identity) for n in sensor_names],
                  sample_data=rows, ego_pose=[dict(token=r["token"], **identity) for r in rows])
    for name, values in tables.items():
        (meta/(name+".json")).write_text(json.dumps(values), encoding="utf-8")
    anchors = [dict(sample_token="anchor", sample_timestamp_us="101", scene_name="scene")]
    members = [dict(relative_filename=r["filename"]) for r in rows[:3]]
    out = root/"out"
    out.mkdir()
    return meta, anchors, members, out


def test_raw_counts_singleton_empty_and_equal_time_bound(tmp_path):
    m, anchors, members, out = fixture(tmp_path)
    result = inspect(tmp_path, m, anchors, members, out, 1)
    assert result["passed"] and result["anchors_with_valid_raw_history"] == 1
    assert result["lidar_files_ok"] == 2 and result["lidar_points"] == 4
    assert result["radar_empty_sentinel_files"] == result["sweeps_without_past_radar"] == 1
    assert result["short_histories"] == 1 and result["radar_records_without_state_filter"] == 0
    assert "future" not in (out/"sweep_checks.csv").read_text()


@pytest.mark.parametrize("failure", ["nan_lidar", "partial_lidar", "bad_pose", "missing_member", "wrong_anchor"])
def test_raw_refuses_corruption_and_mismatched_freeze(tmp_path, failure):
    m, anchors, members, out = fixture(tmp_path)
    path = tmp_path/members[0]["relative_filename"]
    if failure == "nan_lidar":
        path.write_bytes(np.full(5, np.nan, "<f4").tobytes())
    if failure == "partial_lidar":
        path.write_bytes(bytes(21))
    if failure == "bad_pose":
        poses = json.loads((m/"ego_pose.json").read_bytes())
        poses[0]["rotation"] = [0, 0, 0, 0]
        (m/"ego_pose.json").write_text(json.dumps(poses), encoding="utf-8")
    if failure == "missing_member":
        members.pop()
    if failure == "wrong_anchor":
        anchors[0]["sample_timestamp_us"] = "999"
    result = inspect(tmp_path, m, anchors, members, out, 1)
    assert not result["passed"] and result["errors"]


def test_pcd_schema_bytes_and_sentinel(tmp_path):
    p = tmp_path/"r.pcd"
    p.write_bytes(radar_bytes(2))
    assert inspect_radar(p) == (2, False)
    p.write_bytes(radar_bytes(2, empty=True))
    with pytest.raises(ValueError, match="Nonfinite"):
        inspect_radar(p)
    p.write_bytes(radar_bytes(2)[:-1])
    with pytest.raises(ValueError, match="trailing"):
        inspect_radar(p)
