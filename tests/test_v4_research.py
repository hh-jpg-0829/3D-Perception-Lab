"""Synthetic contract probes, not estimates of sensor or model performance."""
from dataclasses import replace

import numpy as np
import pytest

from perception_lab.robustness.v4_recovery import PastScan, RecoveryResult
from perception_lab.robustness.v4_research import GeometryAssessment, LocalEstimate, run_research_recovery


def scan():
    return np.array([[1, 0, 0, .2], [2, 0, 0, .4]], dtype=np.float32)


def geometry(observed, *, history):
    return GeometryAssessment(np.array([True, False]), np.array([.02, np.nan]),
                              np.array([.6, .5]), np.array([.1, .4]))


def restore(observed, assessment, *, history):
    support = np.flatnonzero(assessment.supported)
    points = np.concatenate((observed[support], [[1.5, 0, 0, .3]])).astype(np.float32)
    return LocalEstimate(RecoveryResult(points, np.r_[support, np.int64(-1)]), np.array([.03, .24]))


def test_composition_with_abstention_and_estimated_past():
    data = scan()
    pose = np.eye(4)
    pose[0, 3] = 1
    past = (PastScan(scan(), pose, 1.2), PastScan(scan(), np.eye(4), .1))
    seen = []

    def check_geometry(observed, *, history):
        assert [s.age_seconds for s in history] == [1.2, .1]
        assert history[0].current_from_past[0, 3] == 1
        for value in [observed, history[0].points, history[0].current_from_past]:
            assert not value.flags.writeable
        seen.append("geometry")
        return geometry(observed, history=history)

    def check_restore(observed, assessment, *, history):
        assert seen == ["geometry"] and not assessment.supported.flags.writeable
        assert np.isnan(assessment.range_residual_m[1])
        return restore(observed, assessment, history=history)

    evidence = run_research_recovery(data, geometry=check_geometry, local_recovery=check_restore, history=past)
    np.testing.assert_equal(evidence.result.input_index, [0, -1])
    np.testing.assert_equal(evidence.echo_confidence, [.6, .5])
    np.testing.assert_equal(evidence.anomaly_probability, [.1, .4])
    np.testing.assert_equal(evidence.output_sigma_m, [.03, .24])
    assert data.flags.writeable and pose.flags.writeable


@pytest.mark.parametrize("ages", [(0,), (-.1,), (np.nan,), (np.inf,), (True,), (.2, .2), (.1, .2)])
def test_reject_current_future_nonfinite_and_unsorted_history(ages):
    with pytest.raises(ValueError, match="ages"):
        run_research_recovery(scan(), geometry=geometry, local_recovery=restore,
                              history=[PastScan(scan(), np.eye(4), age) for age in ages])


@pytest.mark.parametrize("pose", [np.eye(3), np.diag([-1, 1, 1, 1]), np.diag([1, 1, 1, 2]),
                                  np.diag([1, .95, 1, 1]), np.diag([1, 1, np.nan, 1])])
def test_reject_nonrigid_or_invalid_past_pose(pose):
    with pytest.raises(ValueError):
        run_research_recovery(scan(), geometry=geometry, local_recovery=restore, history=[PastScan(scan(), pose, 1)])


@pytest.mark.parametrize("name,value", [
    ("echo_confidence", np.array([0., 1.1])), ("anomaly_probability", np.array([0., np.nan])),
    ("echo_confidence", np.zeros((2, 1))), ("supported", np.array([1, 0])),
    ("range_residual_m", np.array([np.inf, np.nan])), ("range_residual_m", np.array([1., 2.])),
])
def test_invalid_assessment_blocks_local_step(name, value):
    def bad(observed, *, history):
        return replace(geometry(observed, history=history), **{name: value})

    def never(*args, **kwargs):
        pytest.fail("local step received an invalid assessment")

    with pytest.raises(ValueError):
        run_research_recovery(scan(), geometry=bad, local_recovery=never)


@pytest.mark.parametrize("rows,sigma", [
    (np.array([0, 2]), [.1, .1]), (np.array([-2, 0]), [.1, .1]),
    (np.array([0, 0]), [.1, .1]), (np.array([0, -1], np.int32), [.1, .1]),
    (np.array([0, -1]), [-.1, .1]), (np.array([0, -1]), [np.inf, .1]), (np.array([0, -1]), [.1]),
])
def test_reject_invalid_output_ids_or_sigma(rows, sigma):
    def bad(observed, assessment, *, history):
        return LocalEstimate(RecoveryResult(observed.copy(), rows), np.array(sigma))
    with pytest.raises(ValueError):
        run_research_recovery(scan(), geometry=geometry, local_recovery=bad)


def test_allow_no_measurements_and_reject_wrong_real_scan_shape():
    empty = np.empty((0, 4), np.float32)
    geom = GeometryAssessment(np.empty(0, bool), *(np.empty(0) for _ in range(3)))
    est = LocalEstimate(RecoveryResult(empty.copy(), np.empty(0, np.int64)), np.empty(0))
    evidence = run_research_recovery(empty, geometry=lambda *a, **kw: geom, local_recovery=lambda *a, **kw: est)
    assert evidence.result.points.shape == (0, 4)
    with pytest.raises(ValueError):
        run_research_recovery(np.zeros((2, 3), np.float32), geometry=geometry, local_recovery=restore)
