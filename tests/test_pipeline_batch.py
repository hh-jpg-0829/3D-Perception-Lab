"""Offline batch CLI with synthetic XYZI, a missing scan and explicit timing/equivalence outputs."""

import csv
import json
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]


def test_batch_runs_normal_entrypoint_and_keeps_incomplete_coverage(tmp_path):
    benchmark = run_path(str(ROOT/"scripts/run_perception_pipeline.py"))["benchmark"]
    seq = tmp_path/"99"
    seq.mkdir()
    # Four rows outside the road-height prior form a small, legitimate noise-only scan.
    sample = np.array([[0,0,0,.1],[.01,0,0,.3],[1,1,0,.5],[2,0,0,.8]], dtype="<f4")
    sample.tofile(seq/"000010.bin")
    scope = tmp_path/"scope.json"
    scope.write_text(json.dumps({"sequences":{"99":{"scans":[10,11]}},
                                 "dataset_layout":{"scan":"{sequence}/{frame:06d}.bin"}}), encoding="utf-8")
    output = tmp_path/"experiment"
    assert not benchmark(tmp_path, scope, ROOT/"configs/perception_kitti.yaml",output)
    with (output/"per_frame.csv").open() as stream:
        valid, missing = csv.DictReader(stream)
    assert (valid["status"],valid["raw_points"],valid["nonground_points"]) == ("ok","4","4")
    assert valid["noise_voxels"] == valid["voxel_points"] == "3"
    assert valid["voxel_equivalent"] == "True" and float(valid["max_centroid_error_m"]) == 0
    assert float(valid["end_to_end_ms"]) >= float(valid["load_ms"])
    assert missing["status"] == "input_issue" and missing["end_to_end_ms"] == ""
    with (output/"coverage.csv").open() as stream:
        all_scans = next(r for r in csv.DictReader(stream) if r["sequence"] == "all")
    assert all_scans["attempted"] == all_scans["succeeded"] == all_scans["input_issues"] == "1"
    assert all_scans["voxel_equivalence_failures"] == all_scans["failed"] == "0"
    with (output/"summary.csv").open() as stream:
        measured = [r for r in csv.DictReader(stream) if r["metric"] == "end_to_end_ms"]
    assert all(r["n"]=="1" and r["mean"]==r["p95"]==r["median"] for r in measured)
    with Image.open(output/"aabb_99_000010.png") as image:
        image.verify()
    with pytest.raises(FileExistsError):
        benchmark(tmp_path, scope, ROOT/"configs/perception_kitti.yaml",output)
