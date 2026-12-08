"""Synthetic guard tests for the independent gated-only Radar optimization."""

from pathlib import Path
import sys

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import v23_full_perf_radar as perf


def radar_inputs(points, ids):
    rigid = np.eye(4)
    scan = perf.v5.LidarScan("scan", "scene", 10, None, rigid, rigid)
    radar = perf.v5.RadarScan("radar", "scene", 9, 9, points, rigid, rigid, ids)
    ref = perf.v5.LidarScan("anchor", "scene", 20, None, rigid, rigid)
    return scan, radar, ref


def test_gated_only_preserves_exact_boundary_speed_height_and_tie_behavior():
    points = np.zeros((6, 18))
    points[:, 0] = [0, 2, 0, 20, 9, 1]
    points[:, 8] = [2, .5, 0, 40, 41, 1]
    points[:, 3] = [0, 2, 1, 6, 0, 0]
    points[:, 11] = 3
    points[5, 14] = 1
    xyz = np.array([[1, 0, .25], [3.5, 0, .3], [3.5001, 0, .3], [0, 0, .249999],
                    [20, 0, .26], [9, 0, .4]])
    data = radar_inputs(points, np.array([30, 3, 1, 4, 5, 6]))
    baseline = perf.v5.associations(xyz, *data)
    optimized = perf.gated_associations(xyz, *data)
    perf.assert_exact(baseline[:3], optimized[:3])
    np.testing.assert_array_equal(optimized[2], [1, 1, -1, -1, 3, -1])
    assert baseline[3][3] == 2
    assert optimized[3] is None


def test_gated_only_matches_empty_and_rejects_duplicate_original_radar_ids():
    xyz = np.zeros((2, 3))
    empty = radar_inputs(np.empty((0, 18)), None)
    perf.assert_exact(perf.v5.associations(xyz, *empty)[:3], perf.gated_associations(xyz, *empty)[:3])
    duplicate = radar_inputs(np.zeros((2, 18)), np.array([2, 2]))
    for method in (perf.v5.associations, perf.gated_associations):
        with pytest.raises(ValueError, match="radar row IDs"):
            method(xyz, *duplicate)
