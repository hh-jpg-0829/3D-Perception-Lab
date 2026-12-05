"""Single-scan, uncalibrated range consistency and audited point provenance."""
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from scipy.spatial import cKDTree

from .v4_recovery import DEFAULT_CONFIG, RecoveryConfig, RecoveryEvidence, recover_scan
from .v4_research import GeometryAssessment, LocalEstimate, assess_and_recover


class SourceKind(IntEnum):
    OBSERVATION = 0
    SIMULATED_REWRITE = 1
    SIMULATED_INJECTION = 2
    RECOVERY_GENERATED = 3


@dataclass(frozen=True)
class RangeConsistency:
    """Compare range to median of nearby directions. Scores have no probability calibration."""
    neighbors: int = 8
    min_neighbors: int = 3
    angle_deg: float = 1.0
    abs_scale_m: float = 0.25
    relative_scale: float = 0.02

    def __post_init__(self):
        for n in (self.neighbors, self.min_neighbors):
            if type(n) is not int or n < 1:
                raise ValueError("neighbor counts must be positive integers")
        if self.min_neighbors > self.neighbors:
            raise ValueError("min_neighbors exceeds neighbors")
        if not np.isfinite([self.angle_deg, self.abs_scale_m, self.relative_scale]).all():
            raise ValueError("range consistency scales must be finite")
        if not 0 < self.angle_deg < 90 or self.abs_scale_m <= 0 or self.relative_scale < 0:
            raise ValueError("invalid angle or range scale")

    def __call__(self, observed, *, history):
        xyz = observed[:, :3].astype(np.float64)
        radial = np.linalg.norm(xyz, axis=1)
        rows = np.flatnonzero(radial > 0)
        supported = np.zeros(len(observed), bool)
        residual = np.full(len(observed), np.nan)
        confidence = np.full(len(observed), 0.5)
        if len(rows) > self.min_neighbors:
            directions = xyz[rows] / radial[rows, None]
            tree = cKDTree(directions)
            chord = 2 * np.sin(0.5 * np.deg2rad(self.angle_deg))
            k = min(self.neighbors + 1, len(rows))
            _, adjacent = tree.query(directions, k=k, distance_upper_bound=chord)
            # Separate every self row even if duplicate directions have equal distance.
            usable = (adjacent < len(rows)) & (adjacent != np.arange(len(rows))[:, None])
            usable &= np.cumsum(usable, axis=1) <= self.neighbors
            counts = np.count_nonzero(usable, axis=1)
            valid = counts >= self.min_neighbors
            kept = rows[valid]
            safe_ids = np.minimum(adjacent[valid], len(rows) - 1)
            ranges = np.where(usable[valid], radial[rows[safe_ids]], np.inf)
            ranges.sort(axis=1)
            n = counts[valid]
            j = np.arange(len(kept))
            expected = 0.5 * (ranges[j, (n - 1) // 2] + ranges[j, n // 2])
            supported[kept] = True
            residual[kept] = radial[kept] - expected
            scale = np.maximum(self.abs_scale_m, self.relative_scale * expected)
            confidence[kept] = np.exp(-np.abs(residual[kept]) / scale)
        return GeometryAssessment(supported, residual, confidence, 1.0 - confidence)


@dataclass(frozen=True)
class RangeRecovery:
    """R1 supported range fill; expose an uncalibrated local error scale in metres."""
    config: RecoveryConfig = DEFAULT_CONFIG

    def __call__(self, observed, assessment, *, history):
        result = recover_scan(observed, "range_fill", config=self.config)
        rows = result.input_index
        kept = rows >= 0
        sigma = np.empty(len(rows), np.float64)
        # Explicit fallback when an angular reference is absent. This proxy is not
        # a calibrated standard deviation, even though the legacy field says sigma.
        existing = np.where(assessment.supported, np.abs(assessment.range_residual_m),
                            self.config.depth_abs_m)
        sigma[kept] = existing[rows[kept]]
        if np.any(~kept):
            sigma[~kept] = cKDTree(observed[:, :3]).query(result.points[~kept, :3])[0]
        return LocalEstimate(result, sigma)


@dataclass(frozen=True)
class TracedRecovery:
    assessment: GeometryAssessment
    evidence: RecoveryEvidence
    original_index: np.ndarray
    source_kind: np.ndarray

    @property
    def downstream_points(self):
        return self.evidence.result.points

    @property
    def recovery_candidates(self):
        return self.evidence.result.points[self.source_kind == SourceKind.RECOVERY_GENERATED]


def trace_research_frame(observed, *, source_index=None, changed_indices=(), history=(),
                         geometry=RangeConsistency(), local_recovery=RangeRecovery()):
    """Join R0 identities after inference. Predictors only see current/past observations.

    Without external provenance, original_index labels the supplied observation rows.
    A callback which adjusts retained coordinates must emit a new candidate (-1).
    """
    count = len(observed)
    source = np.arange(count, dtype=np.int64) if source_index is None else np.asarray(source_index)
    if source.shape != (count,) or source.dtype != np.int64 or np.any(source < -1):
        raise ValueError("source_index must be int64 observed-to-original indices or -1")
    measured = source[source >= 0]
    if len(np.unique(measured)) != len(measured):
        raise ValueError("duplicate original source rows")
    changed = np.asarray(changed_indices)
    if changed.ndim != 1 or (changed.size and changed.dtype.kind not in "iu"):
        raise ValueError("changed_indices must be a vector of integer observed rows")
    changed = changed.astype(np.int64)
    if (np.any(changed < 0) or np.any(changed >= count) or
            len(np.unique(changed)) != len(changed) or np.any(source[changed] < 0)):
        raise ValueError("invalid or duplicated rewritten observed rows")
    assessment, evidence = assess_and_recover(observed, history=history, geometry=geometry,
                                              local_recovery=local_recovery)
    rows = evidence.result.input_index
    kept = rows >= 0
    input_kind = np.where(source >= 0, SourceKind.OBSERVATION, SourceKind.SIMULATED_INJECTION)
    input_kind[changed] = SourceKind.SIMULATED_REWRITE
    kinds = np.full(len(rows), SourceKind.RECOVERY_GENERATED, np.uint8)
    kinds[kept] = input_kind[rows[kept]]
    original = np.full(len(rows), -1, np.int64)
    original[kept] = source[rows[kept]]
    return TracedRecovery(assessment, evidence, original, kinds)
