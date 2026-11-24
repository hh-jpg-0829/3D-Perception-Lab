"""Synthetic point labels, aligned masks and micro/macro aggregation tests."""

import csv
import json
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

from perception_lab.evaluation.ground_metrics import distribution, ground_counts, ground_scores
from perception_lab.pointcloud import load_semantickitti_label


def test_decode_little_endian_instances_and_match_raw_point_count(tmp_path):
    path = tmp_path / "synthetic.label"
    path.write_bytes(bytes.fromhex("280002003000ffff01000000"))
    labels = load_semantickitti_label(path, expected_points=3)
    assert labels.dtype == np.uint32
    np.testing.assert_array_equal(labels, [40, 48, 1])
    with pytest.raises(ValueError, match="3 labels for 2"):
        load_semantickitti_label(path, expected_points=2)


@pytest.mark.parametrize("content", [b"", b"abc", b"abcde"])
def test_bad_label_lengths(tmp_path, content):
    path = tmp_path/"sample.label"
    path.write_bytes(content)
    with pytest.raises(ValueError):
        load_semantickitti_label(path)


def test_definitions_ignore_unlabeled_and_outlier_on_both_sides():
    ids = np.array([0,1,40,44,60,48,49,72,10])
    predicted = np.array([1,0,1,0,0,1,1,0,1], dtype=bool)
    assert ground_counts(predicted, ids, "strict") == dict(tp=1, fp=3, fn=2, tn=1, ignored=2)
    assert ground_counts(predicted, ids, "expanded") == dict(tp=3, fp=1, fn=3, tn=0, ignored=2)
    assert ground_scores(0,0,3) == dict(precision=None, recall=0, iou=0)
    assert ground_scores(0,0,0) == dict(precision=None, recall=None, iou=None)
    assert distribution([None,None]) == dict(n=0, mean=None, median=None, p95=None)
    assert distribution([0, None, 1]) == dict(n=2, mean=.5, median=.5, p95=.95)


@pytest.mark.parametrize(("mask","ids"), [([True, False], [40]), ([0], [40]), ([True], [70000])])
def test_require_aligned_bool_mask_and_decoded_integers(mask, ids):
    with pytest.raises(ValueError):
        ground_counts(np.array(mask), np.array(ids), "strict")


@pytest.fixture()
def benchmark_module():
    return run_path(str(Path(__file__).resolve().parents[1]/"scripts/benchmark_ground.py"))


def test_macro_and_micro_disagree_on_unequal_frame_sizes(benchmark_module):
    runs = []
    scores = []
    for frame, tp, fn in [(0, 1, 0), (1, 0, 9)]:
        for method in ("single","piecewise"):
            key = dict(sequence="07", frame=str(frame), split="validation", method=method)
            runs.append(key | dict(status="ok", fit_ms=1))
            scores.append(key | dict(definition="strict", tp=tp, fp=0, fn=fn, tn=0, ignored=0)
                          | ground_scores(tp,0,fn))
    coverage, quality = benchmark_module["summaries"](runs,scores)
    q = next(r for r in quality if r["sequence"]=="all" and r["split"]=="all_selected"
             and r["method"]=="single" and r["definition"]=="strict" and r["population"]=="paired_successful")
    assert q["micro_iou"] == .1 and q["frame_iou_mean"] == .5
    assert q["frame_precision_n"] == 1 and q["frame_iou_n"] == 2
    assert all(r["paired_success"]==2 for r in coverage)


def test_reject_overlapping_partition_before_reading_data(benchmark_module):
    with pytest.raises(ValueError, match="Overlap"):
        benchmark_module["frame_plan"]({"sequences":{"07":{"scans":[0,3]}}},
                                       {"sequences":{"07":{"dev":[0,2],"validation":[2,3]}}}, "all")


def test_actual_benchmark_handles_input_gap_and_preserves_roi_alignment(tmp_path, benchmark_module):
    scope = {"sequences":{"77":{"scans":[6,7]}},
             "dataset_layout":{"scan":"{sequence}/{frame:06d}.bin", "labels":"{sequence}/{frame:06d}.label"}}
    settings = {"sequences":{"77":{"dev":[6,6],"validation":[7,7]}}, "seed":11,
                "roi_min":[-10,-12,-2.5], "roi_max":[35,12,2], "ground":{"min_support":3,"max_iterations":10}}
    scope_file = tmp_path/"scope.json"
    config_file = tmp_path/"config.json"
    scope_file.write_text(json.dumps(scope), encoding="utf-8")
    config_file.write_text(json.dumps(settings), encoding="utf-8")
    seq = tmp_path/"77"
    seq.mkdir()
    xyz = [[0,0,-1.7,0],[100,0,0,0],[1,0,-1.7,0],[0,1,-1.7,0],[2,1,-1.7,0]]
    np.array(xyz,dtype="<f4").tofile(seq/"000006.bin")
    np.array([40,10,40,40,40],dtype="<u4").tofile(seq/"000006.label")
    output = tmp_path/"result"
    assert not benchmark_module["benchmark"](tmp_path,scope_file,config_file,output,"all")
    with (output/"per_frame.csv").open() as f:
        records = list(csv.DictReader(f))
    assert len(records)==4
    assert all(r["tp"]=="4" and r["fp"]=="0" for r in records)
    with (output/"coverage.csv").open() as f:
        coverage = [r for r in csv.DictReader(f) if r["split"]=="all_selected"]
    assert all(r["requested"]=="2" and r["attempted"]=="1" and r["input_issues"]=="1"
               and r["fit_failed"]=="0" for r in coverage)
    assert (output/"lowest_iou_piecewise_expanded.png").is_file()
    with pytest.raises(FileExistsError):
        benchmark_module["benchmark"](tmp_path,scope_file,config_file,output,"all")
