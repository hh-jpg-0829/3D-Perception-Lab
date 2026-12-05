"""Synthetic checks of the full-val gate, box matching, resume and serialization."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from scripts import v5_fullval_clean as full


def box(token, x=1.0, score=.75):
    return dict(sample_token=token, detection_name="car", attribute_name="vehicle.moving",
                translation=[x, 0., 0.], size=[2., 4., 1.], velocity=[1., 0.],
                rotation=[1., 0., 0., 0.], detection_score=score)


def frame(token, n):
    result = dict.fromkeys(full.INPUT_AUDIT)
    result.update(sample_token=token, boxes=n, reader_sweeps=["x", "y"])
    return result


def test_smoke_comparison_matches_order_sign_and_small_numeric_noise():
    source = [box("a", 3.), box("a", 6.)]
    other = deepcopy(source[::-1])
    other[0]["rotation"][0] = -1.0
    other[0]["translation"][0] += .0005
    err = full.compare_frame(frame("a", 2), frame("a", 2), source, other)
    assert err["rotation"] == 0 and err["translation"] == pytest.approx(.0005)


@pytest.mark.parametrize("failure", ["score", "count", "class", "input"])
def test_smoke_gate_blocks_unmatched_predictions_and_input(failure):
    source = [box("a")]
    other = deepcopy(source)
    f = frame("a", 1)
    if failure == "score":
        other[0]["detection_score"] -= .01
    elif failure == "count":
        other.clear()
    elif failure == "class":
        other[0]["detection_name"] = "truck"
    else:
        f["reader_sweeps"].reverse()
    with pytest.raises(ValueError, match="smoke"):
        full.compare_frame(frame("a", 1), f, source, other)


def make_scene(root, name="scene-0001"):
    tokens = ["s", "empty"]
    with full.new_scene(root, name, "lock") as out:
        for t, boxes in zip(tokens, [[box("s")], []]):
            out.write(full.compact(dict(frame=frame(t, len(boxes)), predictions=boxes)) + b"\n")
    return root / name / "frames.jsonl.gz", tokens


def test_scene_atomicity_on_interrupt_and_resume_receipt(tmp_path):
    with pytest.raises(RuntimeError):
        with full.new_scene(tmp_path, "scene-0001", "lock") as output:
            output.write(b"partial")
            raise RuntimeError("interrupted")
    assert not (tmp_path / "scene-0001").exists()
    path, tokens = make_scene(tmp_path)
    assert full.scene_receipt(path, tokens, "lock") == full.frozen.sha256(path)
    with pytest.raises(ValueError, match="Missing frames"):
        full.scene_receipt(path, tokens + ["missing"], "lock")
    with pytest.raises(ValueError, match="checksum"):
        full.scene_receipt(path, tokens, "different lock")
    with pytest.raises(FileExistsError):
        make_scene(tmp_path)
    path.write_bytes(path.read_bytes()[:-4])
    with pytest.raises(ValueError, match="checksum"):
        full.scene_receipt(path, tokens, "lock")


def test_raw_identity_detects_same_size_bit_change_and_truncation(tmp_path):
    raw = tmp_path / "lidar"
    raw.write_bytes(bytes(20))
    infos = [dict(lidar_path="lidar", sweeps=[dict(lidar_path="lidar")] * 9)]
    orig = full.scan_identity(tmp_path, infos)
    assert orig["files"] == 1 and orig["bytes"] == 20
    raw.write_bytes(bytes(range(20)))
    assert orig != full.scan_identity(tmp_path, infos)
    raw.write_bytes(b"xyz")
    with pytest.raises(ValueError, match="Invalid raw"):
        full.scan_identity(tmp_path, infos)


def test_stream_export_reserve_integrity_readback_and_refusal_to_overwrite(tmp_path):
    pytest.importorskip("nuscenes")
    path, tokens = make_scene(tmp_path)
    scenes = [(path, tokens)]
    with pytest.raises(OSError, match="Insufficient"):
        full.export_clean(tmp_path, scenes, "lock", 1 << 62)
    assert not (tmp_path / "clean_baseline_results.json").exists()
    verified = full.export_clean(tmp_path, scenes, "lock", 0)
    assert verified["sample_tokens"] == 2 and verified["boxes"] == 1
    assert verified == full.export_clean(tmp_path, scenes, "lock", 0)
    output = tmp_path / "clean_baseline_results.json"
    output.write_bytes(b"other contents")
    with pytest.raises(ValueError, match="differs"):
        full.export_clean(tmp_path, scenes, "lock", 0)
    assert output.read_bytes() == b"other contents"


def test_freeze_lock_and_non_admission_of_missing_smoke(tmp_path):
    p = tmp_path / "lock.json"
    full.freeze_json(p, {"x":"a"})
    full.freeze_json(p, {"x":"a"})
    with pytest.raises(ValueError, match="differs"):
        full.freeze_json(p, {"x":"b"})
    assert full.read_json(p) == {"x":"a"}
    (tmp_path / "summary.json").write_text(json.dumps(dict(status="completed", planned=1, completed=1)))
    with pytest.raises(ValueError, match="smoke gate"):
        full.smoke_reference(tmp_path, ["a"])


def test_six_table_index_requires_complete_scene_chains_and_exact_partition(tmp_path):
    scenes, samples, scans = [], [], []
    for i in range(150):
        name = f"scene-{i:04d}"
        n = 41 if i < 19 else 40
        tokens = [f"{name}-key{j:02d}" for j in range(n)]
        scenes.append(dict(name=name, token=name, nbr_samples=n, first_sample_token=tokens[0],
                           last_sample_token=tokens[-1]))
        for j, token in enumerate(tokens):
            samples.append(dict(token=token, scene_token=name, timestamp=j, prev=tokens[j-1] if j else "",
                                next=tokens[j+1] if j+1 < n else ""))
            scans.append(dict(token="s"+token, is_key_frame=True, sample_token=token,
                              calibrated_sensor_token="cal", ego_pose_token="p",
                              filename=f"samples/LIDAR_TOP/{token}.pcd.bin"))
    tables = dict(scene=scenes, sample=samples[::-1], sample_data=scans, sensor=[dict(token="sensor", channel="LIDAR_TOP")],
                  ego_pose=[dict(token="p")], calibrated_sensor=[dict(token="cal", sensor_token="sensor")])
    for name, rows in tables.items():
        (tmp_path / f"{name}.json").write_bytes(full.compact(rows))
    split = [s["name"] for s in scenes]
    index = full.FullIndex(tmp_path, tmp_path, split)
    assert len(index.scenes) == 150 and sum(map(len, index.scenes.values())) == 6019
    assert list(index.scenes) == sorted(split) and index.scenes[split[0]][0] == samples[0]["token"]
    assert index.get("sample", samples[0]["token"])["data"] == {"LIDAR_TOP":scans[0]["token"]}
    samples[1]["prev"] = "crossed-boundary"
    (tmp_path / "sample.json").write_bytes(full.compact(samples))
    with pytest.raises(ValueError, match="Incomplete or broken"):
        full.FullIndex(tmp_path, tmp_path, split)
