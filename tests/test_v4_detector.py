"""Synthetic tests for reproducible Object sampling and KITTI-style 3D operating points."""
import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("v4_detector"), importlib.import_module("v4_detector_score")


def test_frames_are_selected_by_split_position_only(scripts):
    detector, _ = scripts
    assert detector.subset_ids(list("badfceg"), 3) == ["b", "d", "c"]
    with pytest.raises(ValueError):
        detector.subset_ids(["a", "a"], 1)
    with pytest.raises(ValueError):
        detector.subset_ids(["a"], 2)


def test_operating_point_prefers_valid_detection_and_handles_exact_boundary(scripts):
    _, scorer = scripts
    overlaps = np.array([[.99,0,0], [.8,0,0], [0,.7,0], [0,0,.8]])
    states, fp = scorer.operating_matches(overlaps, np.array([0,0,0]), np.array([1,0,0,0]),
                                          np.array([.3,.10,.9,.09]), .7, .1)
    np.testing.assert_array_equal(states, [1,0,0])
    np.testing.assert_array_equal(fp, [2])


def test_ignored_gt_consumes_its_detection_and_empty_scans_remain_scoreable(scripts):
    _, scorer = scripts
    states, fp = scorer.operating_matches(np.array([[.9,.95]]), np.array([1,0]), np.array([0]),
                                          np.array([.4]), .5, .1)
    np.testing.assert_array_equal(states, [-1,0])
    assert fp.size == 0
    states, fp = scorer.operating_matches(np.empty((0,1)), np.array([0]), np.array([],int),
                                          np.array([]), .5, .1)
    assert states.tolist() == [0] and fp.size == 0
    assert scorer.rate(0,0) is None


def test_sparse_support_uses_kitti_bottom_center_and_rotated_dimensions(scripts, tmp_path, monkeypatch):
    _, scorer = scripts
    monkeypatch.setattr(scorer, "TRAIN", tmp_path)
    (tmp_path/"calib").mkdir()
    (tmp_path/"velodyne").mkdir()
    (tmp_path/"calib"/"000000.txt").write_text(
        "Tr_velo_to_cam: 1 0 0 0 0 1 0 0 0 0 1 0\nR0_rect: 1 0 0 0 1 0 0 0 1\n")
    np.array([[0, 0, 10, 1], [0,-1,11.5,1], [1.5,-1,10,1], [0,.3,10,1]],np.float32).tofile(
        tmp_path/"velodyne"/"000000.bin")
    gt = dict(name=["Car","DontCare"],location=[[0,0,10],[0,0,0]],
              dimensions=[[4,2,2],[-1,-1,-1]],rotation_y=[np.pi/2,0])
    assert scorer.support_counts("000000",gt) == [2,-1]
