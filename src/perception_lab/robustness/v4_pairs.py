"""Paired, offline KITTI scan corruptions with explicit observation-to-source lineage."""

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from perception_lab.pointcloud.kitti import validate_point_cloud


@dataclass(frozen=True)
class ScanPair:
    """Row indices start at zero. Generated observations have source_index == -1."""

    points: np.ndarray
    source_index: np.ndarray
    deleted_indices: np.ndarray   # clean-file rows missing from the observation
    added_indices: np.ndarray     # generated rows in the observation
    changed_indices: np.ndarray   # observed original rows selected for perturbation
    metadata: dict

    @property
    def is_generated(self):
        return self.source_index == -1


@lru_cache(maxsize=1)
def _protocol():
    path = Path(__file__).resolve().parents[3] / "configs" / "v4_conditions.json"
    return json.loads(path.read_text(encoding="utf8"))


def _parameters(condition, overrides):
    defaults = _protocol()["conditions"].get(condition)
    if defaults is None:
        raise ValueError(f"Unknown corruption: {condition}")
    if overrides is not None and not isinstance(overrides, dict):
        raise TypeError("params must be a dictionary")
    values = {**defaults, **(overrides or {})}
    if values.keys() != defaults.keys():
        raise ValueError(f"Unsupported parameter for {condition}: {values.keys() - defaults.keys()}")
    for key, value in values.items():
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (float, int, np.integer, np.floating)):
            raise ValueError(f"Invalid number for {key}")
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
        if key in ("probability", "fraction", "intensity_quantile", "drop_fraction") and value > 1:
            raise ValueError(f"{key} must be in [0, 1]")
        if key == "width_deg" and value > 360:
            raise ValueError("width_deg must be in [0, 360]")
        if key == "draws":
            if not isinstance(value, (int, np.integer)) or value > 64:
                raise ValueError("draws must be an integer from 0 to 64")
            values[key] = int(value)
        else:
            values[key] = float(value)
    return values


def _inferred_rings(points):
    # Robo3D estimates rings from yaw wraps in the file's original acquisition order.
    yaw_fraction = 0.5 * (-np.arctan2(points[:, 1], -points[:, 0]) / np.pi + 1)
    wrap = np.zeros(len(points), dtype=bool)
    wrap[1:] = (yaw_fraction[:-1] > 0.8) & (yaw_fraction[1:] < 0.2)
    return np.minimum(np.cumsum(wrap, dtype=np.int64), 63)


def corrupt_scan(points, condition, *, seed, params=None):
    """Generate one float32 XYZI observation; keep the caller's original scan untouched.

    Seed is the concrete per-frame uint32 seed. Beam and crosstalk use the
    upstream MT19937 operations. The benchmark caller records the frame ID,
    input hash, seed and returned metadata along with this pair's index arrays.
    """
    validate_point_cloud(points, allow_empty=True)
    if points.dtype != np.float32:
        raise TypeError("Expected float32 XYZI")
    if (isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer))
            or not 0 <= seed <= 2**32 - 1):
        raise ValueError("seed must be an unsigned 32-bit integer")
    params = _parameters(condition, params)
    seed = int(seed)
    rng = np.random.RandomState(seed)
    n = len(points)
    keep = np.ones(n, dtype=bool)
    changed = np.empty(0, dtype=np.int64)
    new_points = None
    modified = None
    meta = dict(version=_protocol()["version"], condition=condition, seed=seed,
                params=params, raw_count=n, provenance=_protocol()["provenance"][condition])

    if condition == "random_dropout":
        keep = rng.random_sample(n) >= params["probability"]
    elif condition == "sector_dropout":
        start_deg = rng.uniform(0, 360)
        azimuth = np.degrees(np.arctan2(points[:, 1].astype(np.float64), points[:, 0]))
        keep = (azimuth - start_deg) % 360 >= params["width_deg"]
        meta["start_deg"] = start_deg
    elif condition == "beam_missing":
        rings = _inferred_rings(points)
        draws = rng.choice(np.arange(4, 59), params["draws"], replace=True)
        keep = ~np.isin(rings, draws)
        meta.update(drawn_rings=draws.tolist(), occupied_rings=int(np.unique(rings).size),
                    removed_occupied_rings=np.intersect1d(rings, draws).tolist())
    elif condition == "incomplete_echo":
        cutoff = float(np.quantile(points[:, 3], params["intensity_quantile"])) if n else None
        eligible = np.flatnonzero(points[:, 3] <= cutoff) if n else changed
        count = int(len(eligible) * params["drop_fraction"])
        keep[rng.choice(eligible, count, replace=False)] = False
        meta.update(intensity_cutoff=cutoff, eligible_count=int(len(eligible)))
    elif condition == "outlier_injection":
        count = int(n * params["fraction"])
        if count:
            xyz = points[:, :3].astype(np.float64)
            new_points = np.empty((count, 4), dtype=np.float32)
            new_points[:, :3] = rng.uniform(xyz.min(0), xyz.max(0), size=(count, 3))
            new_points[:, 3] = rng.choice(points[:, 3], size=count, replace=True)
    elif condition in ("gaussian_noise", "cross_talk"):
        modified = points.copy()
        if condition == "gaussian_noise":
            if params["sigma_m"] > 0:
                changed = np.arange(n, dtype=np.int64)
                with np.errstate(over="raise", invalid="raise"):
                    modified[:, :3] += rng.normal(size=(n, 3)) * params["sigma_m"]
        else:
            count = int(n * params["fraction"])
            selected = rng.choice(n, count, replace=False)
            if params["sigma_xyzi"] > 0:
                with np.errstate(over="raise", invalid="raise"):
                    modified[selected] += rng.normal(size=(count, 4)) * params["sigma_xyzi"]
                changed = np.sort(selected).astype(np.int64)

    removed = np.flatnonzero(~keep).astype(np.int64)
    ids = np.flatnonzero(keep).astype(np.int64)
    observed = points[ids] if modified is None else modified
    added = np.empty(0, dtype=np.int64)
    if new_points is not None:
        added = np.arange(len(observed), len(observed) + len(new_points), dtype=np.int64)
        observed = np.concatenate((observed, new_points))
        ids = np.concatenate((ids, np.full(len(added), -1, dtype=np.int64)))
    meta.update(observed_count=len(observed), deleted_count=len(removed),
                added_count=len(added), changed_count=len(changed))
    return ScanPair(observed, ids, removed, added, changed, meta)
