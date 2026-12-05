"""Single-scan recovery and observed-scan geometry metrics (metres).

The public IP-Basic reference is pinned in _vendor/ip_basic. Its native domain
is camera depth. Both spherical adapters below are project implementations.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from perception_lab.pointcloud.kitti import validate_point_cloud
from perception_lab.pointcloud.processing import voxel_downsample_with_inverse


@dataclass(frozen=True)
class RecoveryConfig:
    sor_neighbors: int = 12
    sor_stddev: float = 1.5
    ror_radius_m: float = 0.5
    ror_min_neighbors: int = 3
    voxel_m: float = 0.20
    rows: int = 64
    columns: int = 1024
    pitch_min_deg: float = -25.0
    pitch_max_deg: float = 3.0
    max_depth_m: float = 100.0
    support_pixels: int = 2
    depth_abs_m: float = 0.40
    depth_rel: float = 0.05

    def __post_init__(self):
        for name in ("sor_neighbors", "ror_min_neighbors", "rows", "columns", "support_pixels"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("sor_stddev", "ror_radius_m", "voxel_m", "max_depth_m", "depth_abs_m", "depth_rel"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not -90 <= self.pitch_min_deg < self.pitch_max_deg <= 90:
            raise ValueError("invalid pitch interval")
        if self.columns <= 2 * self.support_pixels or self.rows <= self.support_pixels:
            raise ValueError("angular grid too small for support window")
        if self.max_depth_m <= 0.2:
            raise ValueError("max_depth_m must exceed inversion cutoff")


DEFAULT_CONFIG = RecoveryConfig()
METHODS = ("no_processing", "sor", "ror", "voxel_representative", "range_fill")
UPSTREAM_METHOD = "ipbasic_official"


@dataclass(frozen=True)
class RecoveryResult:
    points: np.ndarray
    input_index: np.ndarray  # int64 indices into the observed scan; -1 = synthesized here


@dataclass(frozen=True)
class PastScan:
    """Optional R3 context. Pose maps a past observed scan to the current frame."""
    points: np.ndarray
    current_from_past: np.ndarray
    age_seconds: float


@dataclass(frozen=True)
class RecoveryEvidence:
    """Optional R3 outputs. Confidence/anomaly are per input; sigma is per output in metres."""
    result: RecoveryResult
    echo_confidence: np.ndarray
    anomaly_probability: np.ndarray
    output_sigma_m: np.ndarray


class RecoveryEstimator(Protocol):
    """Extension contract for future geometric/temporal estimators; history is past-only."""
    def __call__(self, observed: np.ndarray, *, history: tuple[PastScan, ...] = ()) -> RecoveryEvidence: ...


def _input(points):
    validate_point_cloud(points, allow_empty=True)
    if points.size and np.max(np.abs(points.astype(np.float64, copy=False))) > np.finfo(np.float32).max:
        raise ValueError("XYZI exceeds float32 range")
    return points.astype(np.float32, copy=False)


def _voxel_rows(points, size):
    centers, group = voxel_downsample_with_inverse(points, size)
    delta = points[:, :3].astype(np.float64) - centers[group, :3]
    squared = np.einsum("ij,ij->i", delta, delta)
    # Stable tie break by original observed row, then restore acquisition order.
    order = np.lexsort((np.arange(len(points)), squared, group))
    first = np.r_[True, np.diff(group[order]) != 0]
    return np.sort(order[first])


def _range_image(points, cfg):
    xyz = points[:, :3].astype(np.float64)
    radial = np.linalg.norm(xyz, axis=1)
    pitch = np.degrees(np.arctan2(xyz[:, 2], np.hypot(xyz[:, 0], xyz[:, 1])))
    inside = ((radial > 0.1) & (radial < cfg.max_depth_m - 0.1)
              & (pitch >= cfg.pitch_min_deg) & (pitch <= cfg.pitch_max_deg))
    selected = np.flatnonzero(inside)
    az = np.arctan2(xyz[selected, 1], xyz[selected, 0])
    col = np.floor((az + np.pi) * cfg.columns / (2 * np.pi)).astype(np.int64) % cfg.columns
    row = np.floor((pitch[selected] - cfg.pitch_min_deg) * cfg.rows
                   / (cfg.pitch_max_deg - cfg.pitch_min_deg)).astype(np.int64).clip(0, cfg.rows - 1)
    cell = row * cfg.columns + col
    image = np.zeros((cfg.rows, cfg.columns), dtype=np.float32)
    intensity = np.zeros_like(image)
    if len(selected):
        order = np.lexsort((selected, radial[selected], cell))
        winners = order[np.r_[True, np.diff(cell[order]) != 0]]
        image.flat[cell[winners]] = radial[selected[winners]]
        intensity.flat[cell[winners]] = points[selected[winners], 3]
    return image, intensity


def _ipbasic_scipy(depth, max_depth):
    """Independent SciPy implementation of IP-Basic fast, Gaussian, no extrapolation."""
    inv = np.where(depth > 0.1, max_depth - depth, 0).astype(np.float32)
    yy, xx = np.ogrid[-2:3, -2:3]
    inv = ndimage.maximum_filter(inv, footprint=abs(yy) + abs(xx) <= 2,
                                 mode="constant", cval=-np.inf)
    inv = ndimage.maximum_filter(inv, size=5, mode="constant", cval=-np.inf)
    inv = ndimage.minimum_filter(inv, size=5, mode="constant", cval=np.inf)
    enlarged = ndimage.maximum_filter(inv, size=7, mode="constant", cval=-np.inf)
    inv = np.where(inv < 0.1, enlarged, inv)
    inv = ndimage.median_filter(inv, size=5, mode="nearest")
    kernel = np.array([1, 4, 6, 4, 1], dtype=np.float32) / 16
    smoothed = ndimage.convolve1d(inv, kernel, axis=1, mode="mirror")
    smoothed = ndimage.convolve1d(smoothed, kernel, axis=0, mode="mirror")
    inv = np.where(inv > 0.1, smoothed, inv)
    return np.where(inv > 0.1, max_depth - inv, inv)


def _surface_support(depth, candidate, cfg):
    """Require consistent measurements on opposite sides along one angular axis."""
    accepted = np.zeros(depth.shape, bool)
    for axis in (0, 1):
        neighbors = []
        for sign in (-1, 1):
            nearest = np.zeros_like(depth)
            for hop in range(1, cfg.support_pixels + 1):
                shift = sign * hop
                shifted = np.roll(depth, shift, axis=axis)
                if axis == 0 and shift > 0:
                    shifted[:shift] = 0
                elif axis == 0:
                    shifted[shift:] = 0
                nearest = np.where((nearest == 0) & (shifted > 0), shifted, nearest)
            neighbors.append(nearest)
        a, b = neighbors
        threshold = np.maximum(cfg.depth_abs_m, cfg.depth_rel * np.minimum(a, b))
        accepted |= ((a > 0) & (b > 0) & (abs(a - b) <= threshold)
                     & (abs(a - candidate) <= threshold) & (abs(b - candidate) <= threshold))
    return accepted


def _range_fill(points, cfg, *, official):
    depth, reflectance = _range_image(points, cfg)
    if not depth.any():
        return np.empty((0, 4), np.float32)
    # Finite operator support, periodic azimuth, physical non-periodic elevation.
    pad = 16
    wrapped = np.pad(depth, ((0, 0), (pad, pad)), mode="wrap")
    if official:
        from ._vendor.ip_basic.depth_map_utils import fill_in_fast
        dense = fill_in_fast(wrapped.copy(), max_depth=cfg.max_depth_m,
                             extrapolate=False, blur_type="gaussian")
    else:
        dense = _ipbasic_scipy(wrapped, cfg.max_depth_m)
    dense = dense[:, pad:-pad]
    missing = (depth == 0) & (dense > 0.1) & (dense < cfg.max_depth_m - 0.1)
    if not official:
        missing &= _surface_support(depth, dense, cfg)
    rows, cols = np.nonzero(missing)
    if not len(rows):
        return np.empty((0, 4), np.float32)
    closest = ndimage.distance_transform_edt(wrapped == 0, return_distances=False, return_indices=True)
    donor_row = closest[0, rows, cols + pad]
    donor_col = (closest[1, rows, cols + pad] - pad) % cfg.columns
    angle = (cols + 0.5) * 2 * np.pi / cfg.columns - np.pi
    pitch = np.radians(cfg.pitch_min_deg + (rows + 0.5) * (cfg.pitch_max_deg - cfg.pitch_min_deg) / cfg.rows)
    ranges = dense[rows, cols]
    xy = ranges * np.cos(pitch)
    return np.column_stack((xy * np.cos(angle), xy * np.sin(angle),
                            ranges * np.sin(pitch), reflectance[donor_row, donor_col])).astype(np.float32)


def recover_scan(points, method, *, config=DEFAULT_CONFIG):
    """Process only the observed XYZI. All returned arrays are independent of the input."""
    if method not in (*METHODS, UPSTREAM_METHOD):
        raise ValueError(f"unknown recovery method {method!r}")
    points = _input(points)
    ids = np.arange(len(points), dtype=np.int64)
    if len(points) == 0 or method == "no_processing":
        return RecoveryResult(points.copy(), ids)
    if method in ("range_fill", UPSTREAM_METHOD):
        new = _range_fill(points, config, official=method == UPSTREAM_METHOD)
        return RecoveryResult(np.concatenate((points, new)), np.r_[ids, np.full(len(new), -1, dtype=np.int64)])
    if method == "voxel_representative":
        ids = _voxel_rows(points, config.voxel_m)
    else:
        tree = cKDTree(points[:, :3])
        if method == "ror":
            # k includes self. Comparing exact kth distance keeps a closed boundary.
            distances = tree.query(tree.data, k=[config.ror_min_neighbors + 1])[0][:, 0]
            ids = ids[distances <= config.ror_radius_m]
        elif len(points) > 1:
            k = min(config.sor_neighbors + 1, len(points))
            distances = tree.query(tree.data, k=k)[0][:, 1:].mean(axis=1)
            ids = ids[distances <= distances.mean() + config.sor_stddev * distances.std(ddof=1)]
    return RecoveryResult(points[ids], ids)


def lineage_metrics(source_index, result):
    """Audit only. Identity is never used by recover_scan to select points."""
    source = np.asarray(source_index)
    rows = np.asarray(result.input_index)
    if source.ndim != 1 or source.dtype.kind != "i" or np.any(source < -1):
        raise ValueError("invalid observed-to-original signed index")
    if rows.ndim != 1 or len(rows) != len(result.points) or rows.dtype.kind != "i" or np.any(rows < -1):
        raise ValueError("invalid recovered-to-observed signed index")
    kept = rows[rows >= 0]
    if np.any(kept >= len(source)) or len(np.unique(kept)) != len(kept):
        raise ValueError("retained input rows must be unique and in bounds")
    real = int(np.count_nonzero(source >= 0))
    injected = len(source) - real
    retained_real = int(np.count_nonzero(source[kept] >= 0))
    retained_injected = len(kept) - retained_real
    return dict(input_count=len(source), output_count=len(rows), recovered_added=len(rows) - len(kept),
                retained_original=retained_real, retained_injected=retained_injected,
                point_retention=len(kept) / len(source) if len(source) else None,
                original_retention=retained_real / real if real else None,
                injected_rejection=(injected - retained_injected) / injected if injected else None)


def _bev_cells(xyz, cell):
    grid = np.floor(xyz[:, :2] / cell)
    if np.any(np.abs(grid) > np.iinfo(np.int32).max):
        raise ValueError("BEV coordinates exceed int32 grid")
    packed = grid.astype(np.int32).view(np.uint32).astype(np.uint64)
    return np.unique((packed[:, 0] << 32) | packed[:, 1])


def geometry_metrics(reference_xyzi, estimated_xyzi, *, tolerance=0.20, bev_cell=0.25):
    """Evaluate against the paired, pre-corruption measurement, not unobserved surfaces.

    Symmetric Chamfer is one half of the sum of mean Euclidean NN distances in
    metres. Precision is estimate-to-reference; recall is reference-to-estimate.
    An empty query denominator or undefined Chamfer/BEV union is returned as None.
    """
    if not np.isfinite([tolerance, bev_cell]).all() or min(tolerance, bev_cell) <= 0:
        raise ValueError("metric scales must be finite and positive")
    reference = _input(reference_xyzi)[:, :3].astype(np.float64)
    estimate = _input(estimated_xyzi)[:, :3].astype(np.float64)
    ref_cells, est_cells = _bev_cells(reference, bev_cell), _bev_cells(estimate, bev_cell)
    intersection = len(np.intersect1d(ref_cells, est_cells, assume_unique=True))
    union = len(ref_cells) + len(est_cells) - intersection
    iou = intersection / union if union else None
    if not len(reference) or not len(estimate):
        return dict(chamfer_m=None, precision=0.0 if len(estimate) else None,
                    recall=0.0 if len(reference) else None, f_score=0.0 if union else None, bev_iou=iou)
    to_ref = cKDTree(reference).query(estimate)[0]
    to_est = cKDTree(estimate).query(reference)[0]
    precision = float(np.mean(to_ref <= tolerance))
    recall = float(np.mean(to_est <= tolerance))
    return dict(chamfer_m=float((to_ref.mean() + to_est.mean()) / 2), precision=precision, recall=recall,
                f_score=2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                bev_iou=iou)
