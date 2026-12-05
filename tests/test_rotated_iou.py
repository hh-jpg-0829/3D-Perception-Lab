"""Offline analytic boxes, deterministic properties, and a numeric regression fixture."""
from pathlib import Path
import sys

import numpy as np
import pytest

from perception_lab.evaluation.rotated_iou import kitti_box_overlap, kitti_box_overlaps, rotate_iou_gpu_eval

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from v4_iou_properties import measure, property_rows, rigid, slice_reference


BOX = np.array([0., 1., 0., 4., 2., 2., 0.])


@pytest.mark.parametrize("shift,expected", [
    ((0,0,0), (1,1)), ((10,0,0), (0,0)), ((1,0,0), (.6,.6)),
    ((0,2,0), (1,0)), ((0,1,0), (1,1/3)), ((4,0,0), (0,0)),
    ((4-1e-9,0,0), (1e-9/(8-1e-9), 1e-9/(8-1e-9)))])
def test_axis_aligned_boxes(shift, expected):
    np.testing.assert_allclose(measure(BOX, rigid(BOX, 0, shift)), expected, rtol=0, atol=3e-15)


@pytest.mark.parametrize("yaw", [np.pi/2, -np.pi/2, 5*np.pi/2, 1e-11, -1.2, 300.])
def test_camera_yaw_and_independent_integration(yaw):
    b = BOX.copy()
    b[6] = yaw
    expected = slice_reference(BOX, b)
    np.testing.assert_allclose(measure(BOX, b), expected, atol=1e-12)
    if np.isclose(np.cos(yaw), 0):
        np.testing.assert_allclose(expected, [1/3,1/3], atol=2e-15)


@pytest.mark.parametrize("scale,shift", [(1e-6,0), (1.,1e9), (1e6,-1e12)])
def test_units_and_origin(scale, shift):
    a = BOX.copy()
    a[:6] *= scale
    a[:3] += shift
    b = a.copy()
    b[0] += scale
    np.testing.assert_allclose(measure(a, b), [.6,.6], rtol=2e-15)


def test_camera_fixture_000089_translation_and_rotation():
    # Reproduces the recorded numeric defect from 14 constants, with no dataset access.
    a = np.array([2.68,1.69,12.49,3.89,1.59,1.59,-1.59])
    b = np.array([2.706380844116211,1.6580016613006592,12.520407676696777,
                  3.9066052436828613,1.608087182044983,1.6567600965499878,-7.86983060836792])
    ref = slice_reference(a, b)
    np.testing.assert_allclose(ref, [.9452684,.8989716], atol=2e-7, rtol=0)
    for yaw, shift in ((0,[0.,0.,0.]), (0,[-2.68,0.,-12.49]), (.8,[3.,2.,15.])):
        np.testing.assert_allclose(measure(rigid(a,yaw,shift), rigid(b,yaw,shift)), ref,
                                   atol=2e-14, rtol=0)


def test_matrix_api_and_pinned_cuda_criteria_order():
    a = np.array([[0.,0.,4.,2.,0.]])
    b = np.array([[0.,0.,2.,2.,0.]])
    for criterion, expected in ((-1,.5), (0,1.), (1,.5), (2,4.)):
        np.testing.assert_array_equal(rotate_iou_gpu_eval(a,b,criterion,0), [[expected]])
    for x in kitti_box_overlaps(np.empty((0,7)), np.array([BOX])):
        assert x.shape == (0,1) and x.dtype == np.float64
    for metric, expected in (("bev", 1.), ("3d", 1.), ("area", 8.)):
        np.testing.assert_array_equal(kitti_box_overlap([BOX], [BOX], metric), [[expected]])


@pytest.mark.parametrize("index,value", [(0,np.nan), (6,np.inf), (1,-np.inf), (4,0.), (5,-1.)])
def test_invalid_values(index, value):
    b = BOX.copy()
    b[index] = value
    with pytest.raises(ValueError):
        kitti_box_overlap([BOX], [b])


def test_bad_shapes_and_metric():
    with pytest.raises(ValueError):
        kitti_box_overlap(BOX, [BOX])
    with pytest.raises(ValueError):
        kitti_box_overlap([BOX], [BOX], "xy")
    with pytest.raises(ValueError):
        rotate_iou_gpu_eval([[0.,1.,-1.,2.,0.]], np.empty((0,5)))


def test_1024_fixed_box_pairs_all_properties():
    rows = list(property_rows())
    assert len(rows) == 1024
    assert any(r["iou_3d"] == 0 for r in rows) and any(r["iou_3d"] > 0 for r in rows)
