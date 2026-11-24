"""Check complete-ROI comparisons with synthetic below-ground/above-ground XYZI."""

import csv
import json
from pathlib import Path
from runpy import run_path

import numpy as np


def test_paired_complete_roi_order_and_equivalence(tmp_path):
    project = Path(__file__).resolve().parents[1]
    run = run_path(str(project/"scripts/benchmark_voxel_roi.py"))["run"]
    scope = tmp_path/"scope.json"
    scope.write_text(json.dumps({"sequences":{"99":{"scans":[0,1]}},
                                 "dataset_layout":{"scan":"{sequence}/{frame:06d}.bin"}}),encoding="utf-8")
    scans = tmp_path/"99"
    scans.mkdir()
    points = np.array([[0,0,-1.7,.5],[1,0,1,.75],[1.001,0,1,1],[36,0,0,0]],dtype="<f4")
    for i in range(2):
        points.tofile(scans/f"{i:06d}.bin")
    out = tmp_path/"out"
    assert run(tmp_path,scope,project/"configs/perception_kitti.yaml",out)
    with (out/"per_frame.csv").open() as stream:
        observations=list(csv.DictReader(stream))
    assert [r["first_method"] for r in observations] == ["reference","accelerated"]
    assert all(r["roi_points"]=="3" and r["reference_voxels"]=="2"
               and r["different_elements"]=="0" and r["exactly_equal"]=="True" for r in observations)
    with (out/"summary.csv").open() as stream:
        records=list(csv.DictReader(stream))
    assert all(r["n"]=="2" and r["failed"]=="0" and r["unequal_frames"]=="0" for r in records)
