"""Experimental plane-only paths for the fixed P3 lidar feature extractor."""
from math import cos, radians

import numpy as np

from perception_lab.pointcloud.ground import GroundConfig, GroundSegment, _height, _inputs
from perception_lab.pointcloud.plane import (
    _MAX_LOCAL_ROUNDS, _MIN_EDGE_LENGTH, _MIN_NORMALIZED_AREA, _consensus, _least_squares_plane,
)


def ordered_triplet_planes(pool, rng, draws):
    """Preserve the reference sample stream; construct all planes in a single NumPy call."""
    picks = np.stack([rng.choice(len(pool), size=3, replace=False) for _ in range(draws)])
    samples = pool[picks]
    order = np.lexsort((samples[:, :, 2], samples[:, :, 1], samples[:, :, 0]), axis=1)
    canonical = np.take_along_axis(samples, order[:, :, None], axis=1)
    p, q, r = canonical.transpose(1, 0, 2)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        u, v = q-p, r-p
        lengths = np.column_stack([np.hypot.reduce(edge, axis=1) for edge in (u, v, r-q)])
        scale = lengths.max(axis=1, keepdims=True)
        normal = np.cross(u/scale, v/scale)
        area = np.linalg.norm(normal, axis=1)
        normal /= area[:, None]
        offset = -np.einsum("ij,ij->i", normal, p)
    valid = ((lengths.min(axis=1) > _MIN_EDGE_LENGTH) & np.isfinite(scale[:, 0])
             & (area > _MIN_NORMALIZED_AREA) & np.isfinite(offset))
    return np.column_stack((normal[valid], offset[valid]))


def orthogonal_scatter_plane(points):
    """Fit bounded lidar coordinates via 3x3 eigenvectors; use SVD for ambiguous spectra."""
    if len(points) < 3:
        return None
    center = points.mean(axis=0)
    centered = points-center
    try:
        eigenvalues, axes = np.linalg.eigh(centered.T @ centered)
    except np.linalg.LinAlgError:
        return _least_squares_plane(points)
    # Gram squares the condition number. Near-collinearity or a repeated smallest
    # eigenvalue is better handled by the original SVD solver and its rank test.
    if eigenvalues[1]-eigenvalues[0] <= 1e-10*eigenvalues[2]:
        return _least_squares_plane(points)
    normal = axes[:, 0]
    return np.append(normal, -normal @ center)


def _fit_region(points, config, rng, reference, boundary, previous, refine):
    if len(points) < config.min_support:
        return None
    pool = points[points[:, 2] <= config.seed_z_max]
    if len(pool) < 3:
        pool = points
    min_vertical = cos(radians(config.max_tilt_deg))

    def eligible(plane):
        if plane is None or abs(plane[2]) < min_vertical:
            return False
        if not config.min_height <= _height(plane, reference) <= config.max_height:
            return False
        return (previous is None or
                abs(_height(plane, boundary)-_height(previous, boundary)) <= config.max_boundary_jump)

    best_plane = None
    best = record = (0, -np.inf)
    for candidate in ordered_triplet_planes(pool, rng, config.max_iterations):
        if not eligible(candidate):
            continue
        score, mask = _consensus(points, candidate, config.distance_threshold, minimum_count=record[0])
        if score[0] < config.min_support or score <= record:
            continue
        record = score
        for _ in range(_MAX_LOCAL_ROUNDS):
            plane = refine(points[mask])
            if not eligible(plane):
                break
            updated, support = _consensus(points, plane, config.distance_threshold, minimum_count=score[0])
            if updated <= score:
                break
            unchanged = np.array_equal(mask, support)
            candidate, score, mask = plane, updated, support
            if unchanged:
                break
        if score > best:
            best = score
            best_plane = candidate if candidate[2] > 0 else -candidate
    return best_plane


def fit_observed_p3_planes(xyz, *, scatter=True):
    """Return the three upward oriented planes for the P3 ROI, using only this scan.

    This path has P3's fixed seed and fixed metres-based ROI. It omits generating
    the binary geometry mask, which the PointNet feature extractor does not consume.
    """
    points = _inputs(xyz, 0)
    if np.any(np.abs(points) > 100):
        raise ValueError("P3 expects cropped local coordinates in metres")
    config = GroundConfig()
    edges = config.x_edges
    x = points[:, 0]
    streams = np.random.SeedSequence(0).spawn(3)
    refine = orthogonal_scatter_plane if scatter else _least_squares_plane
    previous = global_plane = None
    tried_global = False
    segments = []
    for zone, (left, right) in enumerate(zip(edges, edges[1:])):
        include = (x >= left) & ((x <= right) if zone == 2 else (x < right))
        reference = 0. if zone == 0 else (left+right)*0.5
        plane = _fit_region(points[include], config, np.random.default_rng(streams[zone]),
                            reference, left, previous, refine)
        source = "local"
        if plane is None:
            if previous is None:
                if not tried_global:
                    entire = points[(x >= edges[0]) & (x <= edges[-1])]
                    global_plane = _fit_region(entire, config, np.random.default_rng(0),
                                               0., 0., None, refine)
                    tried_global = True
                plane, source = global_plane, "global"
            else:
                plane, source = previous, "previous"
            if plane is None or not config.min_height <= _height(plane, reference) <= config.max_height:
                plane, source = None, "none"
        segments.append(GroundSegment(plane, source))
        previous = plane
    return tuple(segments)
