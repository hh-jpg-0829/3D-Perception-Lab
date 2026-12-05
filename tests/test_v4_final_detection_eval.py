"""Synthetic regression checks for the bridge to the unchanged KITTI matcher."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from run_v4_detection_eval import moderate_assign, overlaps_for_frame, packed_parts


def anno(names, boxes):
    data = np.asarray(boxes, dtype=float).reshape(-1,7)
    return dict(name=np.asarray(names,dtype=str), location=data[:,:3],
                dimensions=data[:,3:6], rotation_y=data[:,6])


def test_dontcare_column_and_camera_vertical_overlap():
    box = [2,1,10,4,2,2,0]
    gt = anno(["DontCare","Car"], [[-1]*7,box])
    det = anno(["Car","Car"], [box,[2,2,10,4,2,2,0]])
    bev, spatial = overlaps_for_frame(det,gt)
    np.testing.assert_allclose(bev, [[0,1],[0,1]])
    np.testing.assert_allclose(spatial, [[0,1],[0,1/3]])


def test_invalid_dimensions_on_nonignored_label_are_not_silently_dropped():
    with pytest.raises(ValueError):
        overlaps_for_frame(anno([],[]), anno(["Car"], [[2,1,10,-1,2,2,0]]))


def test_block_batching_retains_only_matching_frame_blocks():
    small = [np.zeros((0,1)),np.array([[.3,.6],[.7,.9]]),np.zeros((3,0))]
    raw, packed, nd, ng = packed_parts(small,[2,1])
    np.testing.assert_array_equal(nd,[0,2,3])
    np.testing.assert_array_equal(ng,[1,2,0])
    np.testing.assert_allclose(packed[0],[[0,.3,.6],[0,.7,.9]])
    assert packed[1].shape == (3,0)
    assert raw is small
    with pytest.raises(ValueError,match="Incomplete"):
        packed_parts(small,[1,1])


def test_matching_threshold_ties_and_ignored_detections():
    overlap = np.array([[.95,0,0],[.8,0,0],[0,.7,0],[0,0,.91],[0,0,.99]])
    states, fp = moderate_assign(overlap,np.array([0,0,0]),np.array([1,0,0,1,0]),
                                 np.array([.9,.1,.95,.9,.09]),.7,.1)
    # Valid detection outranks an ignored one. Exact score is included and
    # exact minimum IoU is excluded. Ignored-only match removes an eligible GT.
    np.testing.assert_array_equal(states,[1,-1,-2])
    np.testing.assert_array_equal(fp,[2])


def test_ignored_gt_consumes_detection_before_later_valid_gt():
    states, fp = moderate_assign(np.array([[.8,.95]]),np.array([1,0]),np.array([0]),
                                 np.array([.8]),.7,.1)
    np.testing.assert_array_equal(states,[-2,-1])
    assert not len(fp)
