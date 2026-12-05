"""Checked composition points for future R3 estimators; no learned weights."""
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from perception_lab.geometry.homogeneous import _as_rigid_transform
from perception_lab.pointcloud.kitti import validate_point_cloud
from .v4_recovery import PastScan, RecoveryEvidence, RecoveryResult


@dataclass(frozen=True)
class GeometryAssessment:
    """Per observed row: support flag, measured minus expected range (m), and two scores."""
    supported: np.ndarray
    range_residual_m: np.ndarray
    echo_confidence: np.ndarray
    anomaly_probability: np.ndarray


class GeometryConsistency(Protocol):
    def __call__(self, observed: np.ndarray, *, history: tuple[PastScan, ...]) -> GeometryAssessment: ...


@dataclass(frozen=True)
class LocalEstimate:
    result: RecoveryResult
    output_sigma_m: np.ndarray


class LocalStructureRecovery(Protocol):
    def __call__(self, observed: np.ndarray, assessment: GeometryAssessment, *,
                 history: tuple[PastScan, ...]) -> LocalEstimate: ...


def _readonly(array):
    # A read-only view of a writable caller's ndarray can be made writable again.
    # An immutable bytes backing also protects the source from a careless callback.
    return np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(array.shape)


def _scan(points):
    validate_point_cloud(points, allow_empty=True)
    if points.dtype != np.float32:
        raise ValueError("observed and restored point clouds must be float32 XYZI")
    return _readonly(points)


def _history(scans):
    checked = []
    previous_age = np.inf
    for item in scans:
        age = np.asarray(item.age_seconds)
        if age.shape != () or age.dtype.kind not in "fiu" or not 0 < float(age) < previous_age:
            raise ValueError("history ages must be finite, positive, strictly descending seconds")
        previous_age = float(age)
        checked.append(PastScan(_scan(item.points), _readonly(_as_rigid_transform(item.current_from_past)),
                                previous_age))
    return tuple(checked)


def _vector(array, size, name, kinds):
    if not isinstance(array, np.ndarray) or array.shape != (size,) or array.dtype.kind not in kinds:
        raise ValueError(f"{name} must have shape ({size},) and dtype kind in {kinds}")
    return _readonly(array)


def _probability(values, size, name):
    values = _vector(values, size, name, "f")
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError(f"{name} must lie in [0, 1]")
    return values


def _assessment(value, size):
    supported = _vector(value.supported, size, "supported", "b")
    residual = _vector(value.range_residual_m, size, "range_residual_m", "f")
    if not np.isfinite(residual[supported]).all() or not np.isnan(residual[~supported]).all():
        raise ValueError("residual must be finite on supported rows and NaN on unsupported rows")
    return GeometryAssessment(supported, residual, _probability(value.echo_confidence, size, "echo_confidence"),
                              _probability(value.anomaly_probability, size, "anomaly_probability"))


def assess_and_recover(observed, *, geometry: GeometryConsistency,
                       local_recovery: LocalStructureRecovery, history=()):
    """Return the checked geometry and recovery outputs without recomputing geometry."""
    observed = _scan(observed)
    past = _history(history)
    assessment = _assessment(geometry(observed, history=past), len(observed))
    estimate = local_recovery(observed, assessment, history=past)
    out = _scan(estimate.result.points)
    rows = _vector(estimate.result.input_index, len(out), "input_index", "i")
    if rows.dtype != np.int64 or np.any(rows < -1) or np.any(rows >= len(observed)):
        raise ValueError("input_index must be int64 and identify an observed row or -1")
    retained = rows[rows >= 0]
    if len(np.unique(retained)) != len(retained):
        raise ValueError("each retained observation must have a unique row")
    if not np.array_equal(out[rows >= 0], observed[retained]):
        raise ValueError("changed coordinates or intensity cannot be reported as retained observations")
    sigma = _vector(estimate.output_sigma_m, len(out), "output_sigma_m", "f")
    if not np.isfinite(sigma).all() or np.any(sigma < 0):
        raise ValueError("output_sigma_m must be finite and nonnegative")
    evidence = RecoveryEvidence(RecoveryResult(out, rows), assessment.echo_confidence,
                                assessment.anomaly_probability, sigma)
    return assessment, evidence


def run_research_recovery(observed, *, geometry: GeometryConsistency,
                          local_recovery: LocalStructureRecovery, history=()) -> RecoveryEvidence:
    """Use observed XYZI and past estimated poses. Original identities and targets are unavailable."""
    _, evidence = assess_and_recover(observed, geometry=geometry, local_recovery=local_recovery,
                                     history=history)
    return evidence
