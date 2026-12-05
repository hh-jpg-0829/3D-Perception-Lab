"""Offline observed-only recovery controls."""
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from perception_lab.robustness.v4_recovery import (
    DEFAULT_CONFIG, METHODS, RecoveryResult, _surface_support, geometry_metrics,
    lineage_metrics, recover_scan,
)


def points(x):
    xyz = np.array(x, np.float32).reshape(-1, 3)
    return np.column_stack((xyz, np.ones(len(xyz), np.float32)))


@pytest.mark.parametrize("method", METHODS)
def test_empty_and_input_ownership(method):
    blank = points([])
    result = recover_scan(blank, method)
    assert result.points.shape == (0, 4) and result.input_index.shape == (0,)
    data = points([[1, 2, 3], [1.01, 2.02, 3]])
    before = data.copy()
    result = recover_scan(data, method)
    retained = result.input_index >= 0
    np.testing.assert_array_equal(result.points[retained], data[result.input_index[retained]])
    assert not np.shares_memory(result.points, data)
    np.testing.assert_array_equal(before, data)


def test_sor_suppresses_isolated_point_and_singleton_abstains():
    scan = points([[1 + x / 100, 0, 0] for x in range(16)] + [[30, 0, 0]])
    result = recover_scan(scan, "sor")
    assert np.array_equal(result.input_index, np.arange(16))
    assert np.array_equal(recover_scan(scan[-1:], "sor").input_index, [0])


def test_ror_closed_radius_excludes_self_and_accepts_coincident_neighbors():
    scan = points([[0, 0, 0], [0.5, 0, 0], [4, 0, 0], [4, 0, 0]])
    cfg = replace(DEFAULT_CONFIG, ror_min_neighbors=1)
    assert np.array_equal(recover_scan(scan, "ror", config=cfg).input_index, [0, 1, 2, 3])
    assert not len(recover_scan(scan[:1], "ror", config=cfg).input_index)


def test_voxel_keeps_nearest_observed_xyzi_and_breaks_exact_tie_by_row():
    scan = points([[0.25, 0, 0], [0.75, 0, 0], [2.0, 0, 0], [2.125, 0, 0], [2.75, 0, 0]])
    scan[:, 3] = np.arange(5)
    result = recover_scan(scan, "voxel_representative", config=replace(DEFAULT_CONFIG, voxel_m=1.0))
    np.testing.assert_array_equal(result.input_index, [0, 3])
    np.testing.assert_array_equal(result.points, scan[[0, 3]])


def observed_patch():
    row, col = np.mgrid[25:44, 420:439]
    use = ~((row == 32) & (col == 430))
    pitch = np.deg2rad(-25 + (row[use] + 0.5) * 28 / 64)
    theta = (col[use] + 0.5) * 2 * np.pi / 1024 - np.pi
    return points(np.column_stack((10 * np.cos(pitch) * np.cos(theta),
                                   10 * np.cos(pitch) * np.sin(theta), 10 * np.sin(pitch))))


def test_angular_recovery_fills_only_supported_hole_with_new_identity():
    scan = observed_patch()
    result = recover_scan(scan, "range_fill")
    assert np.array_equal(result.input_index, np.r_[np.arange(len(scan)), -1])
    assert np.linalg.norm(result.points[-1, :3]) == pytest.approx(10, abs=2e-5)
    assert result.points[-1, 3] == 1
    rows = np.arange(len(scan), dtype=np.int64)
    rows[0] = -1
    metrics = lineage_metrics(rows, result)
    assert metrics["recovered_added"] == 1 and metrics["retained_injected"] == 1
    assert metrics["point_retention"] == 1 and metrics["injected_rejection"] == 0


def test_wrap_azimuth_but_not_pitch_or_depth_discontinuity():
    depth = np.zeros((8, 9), np.float32)
    cfg = replace(DEFAULT_CONFIG, rows=8, columns=9)
    depth[4, -1] = depth[4, 1] = 10
    depth[-1, 4] = depth[1, 4] = 10
    candidate = np.full_like(depth, 10)
    assert _surface_support(depth, candidate, cfg)[4, 0]
    assert not _surface_support(depth, candidate, cfg)[0, 4]
    depth[4, 1] = 20
    assert not _surface_support(depth, candidate, cfg)[4, 0]


def test_paired_metric_units_and_directions():
    ref = points([[0, 0, 0], [2, 0, 0]])
    estimate = points([[0, 0, 0]])
    result = geometry_metrics(ref, estimate)
    assert result == pytest.approx(dict(chamfer_m=0.5, precision=1, recall=0.5,
                                        f_score=2 / 3, bev_iou=0.5))
    reverse = geometry_metrics(estimate, ref)
    assert reverse["precision"] == 0.5 and reverse["recall"] == 1


def test_signed_bev_cells_and_closed_metric_tolerance():
    ref = points([[-0.25, 0, 0], [0, -0.25, 0]])
    out = points([[-0.25, 0, 0.25], [0, -0.25, 0.25]])
    metrics = geometry_metrics(ref, out, tolerance=0.25)
    assert metrics["f_score"] == metrics["bev_iou"] == 1
    assert metrics["chamfer_m"] == 0.25


def test_empty_or_missing_reference_gates():
    empty = points([])
    assert all(v is None for v in geometry_metrics(empty, empty).values())
    result = geometry_metrics(points([[0, 0, 0]]), empty)
    assert result["chamfer_m"] is None and result["recall"] == result["bev_iou"] == 0
    with pytest.raises(TypeError):
        geometry_metrics(None, empty)


@pytest.mark.parametrize("bad", [np.zeros((2, 3)), np.array([[0, np.inf, 0, 0]])])
def test_invalid_data_rejected(bad):
    with pytest.raises(ValueError):
        recover_scan(bad, "sor")


def test_lineage_does_not_count_generated_points_as_retention():
    scan = np.zeros((2, 4), np.float32)
    result = RecoveryResult(scan, np.array([0, -1], dtype=np.int64))
    met = lineage_metrics(np.array([10, -1], dtype=np.int64), result)
    assert met["point_retention"] == 0.5 and met["original_retention"] == met["injected_rejection"] == 1
    with pytest.raises(ValueError):
        lineage_metrics(np.arange(2, dtype=np.int64), RecoveryResult(scan, np.array([0, 0])))


def test_config_freeze_and_unknown_method():
    path = Path(__file__).resolve().parents[1] / "configs" / "v4_recovery.json"
    assert asdict(DEFAULT_CONFIG) == json.loads(path.read_text(encoding="utf-8"))
    with pytest.raises(ValueError):
        recover_scan(points([]), "unknown")
    with pytest.raises(ValueError):
        replace(DEFAULT_CONFIG, pitch_max_deg=-26.0)
