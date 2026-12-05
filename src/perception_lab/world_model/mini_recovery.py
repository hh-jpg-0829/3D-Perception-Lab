"""Causal history propagation and current-scan selection in the front ego frame."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .mini_geometry import Z_EDGES, cells, sector_rows


@dataclass
class Candidates:
    xyz: np.ndarray
    source: np.ndarray  # [sweep index, original LiDAR row]
    warped: np.ndarray

    def take(self, index):
        return Candidates(self.xyz[index], self.source[index], self.warped[index])


def representatives(result, voxel_m):
    voxels = np.floor(result.xyz / voxel_m).astype(np.int32)
    keep = np.unique(voxels, axis=0, return_index=True)[1]
    return result.take(np.sort(keep))


def history_candidates(data, scene, anchor, cfg, *, velocity_mode="normal", deduplicate=True):
    """Associate in the historical ego-aligned XY plane, then advect to t in metres."""
    all_xyz, all_ids, all_moved = [], [], []
    for offset in (-2, -4, -6):  # newest representative wins voxel ties
        j = anchor + offset
        if j < 0:
            continue
        xyz = data.raw_lidar(scene, j, anchor)[:, :3].copy()
        moved = np.zeros(len(xyz), dtype=bool)
        if velocity_mode != "static":
            radar = data.raw_radar(scene, j, anchor)
            if len(radar):
                velocity = radar[:, 4:6].copy()
                if velocity_mode == "zero":
                    velocity.fill(0)
                elif velocity_mode == "shuffle":
                    rng = np.random.default_rng(20261204 + j)
                    velocity = velocity[rng.permutation(len(velocity))]
                elif velocity_mode != "normal":
                    raise ValueError(f"Unknown velocity mode {velocity_mode}")
                distance, row = cKDTree(radar[:, :2]).query(xyz[:, :2])
                associated = velocity[row]
                moved = ((distance <= cfg["radar_association_m"]) &
                         (np.linalg.norm(associated, axis=1) > cfg["dynamic_speed_mps"]))
                elapsed = (data.timestamp(scene, anchor) - data.timestamp(scene, j)) * 1e-6
                xyz[moved, :2] += associated[moved] * elapsed
        rows, _ = cells(xyz)
        rows = rows[sector_rows(xyz[rows])]
        all_xyz.append(xyz[rows])
        all_ids.append(np.column_stack((np.full(len(rows), j, dtype=np.int64), rows)))
        all_moved.append(moved[rows])
    if not all_xyz:
        return Candidates(np.empty((0, 3)), np.empty((0, 2), dtype=int), np.empty(0, bool))
    result = Candidates(np.concatenate(all_xyz), np.concatenate(all_ids), np.concatenate(all_moved))
    return representatives(result,cfg["history_voxel_m"]) if deduplicate else result


def dynamic_box_mask(xyz, boxes, speed_threshold):
    mask = np.zeros(len(xyz), dtype=bool)
    for box in boxes:
        speed = box["speed"]
        if speed is None or not np.isfinite(speed) or speed <= speed_threshold:
            continue
        w, length, height = box["size"]
        local = (xyz - box["center"]) @ box["rotation"]
        mask |= (np.abs(local) <= np.array([length, w, height]) / 2).all(axis=1)
    return mask


def in_free_voxels(xyz, traversed):
    mask = np.zeros(len(xyz), dtype=bool)
    rows, ij = cells(xyz)
    z = np.searchsorted(Z_EDGES, xyz[rows, 2], side="right") - 1
    # Recovery includes road returns below the first observation slab.
    observed_band = (z >= 0) & (z < len(Z_EDGES) - 1)
    mask[rows[observed_band]] = traversed[ij[observed_band, 0], ij[observed_band, 1], z[observed_band]]
    return mask


def geometry_score(estimated, truth, free_voxels, margin):
    """Bidirectional nearest-surface distances and the number of evidenced free insertions."""
    a = cKDTree(truth).query(estimated)[0] if len(estimated) and len(truth) else np.full(len(estimated), np.inf)
    b = cKDTree(estimated).query(truth)[0] if len(estimated) and len(truth) else np.full(len(truth), np.inf)
    hits_a, hits_b = int((a <= margin).sum()), int((b <= margin).sum())
    p = hits_a / len(a) if len(a) else None
    r = hits_b / len(b) if len(b) else None
    f = 2*p*r/(p+r) if p and r else (0.0 if len(a) or len(b) else None)
    conflict = int(in_free_voxels(estimated, free_voxels).sum())
    return dict(n_out=len(a), n_ref=len(b), hit_out=hits_a, hit_ref=hits_b, precision=p, recall=r,
                fscore=f, chamfer_m=float((a.mean()+b.mean())/2) if len(a) and len(b) else None,
                free_insertions=conflict, free_rate=conflict/len(a) if len(a) else None)


def posterior_rank(candidates, probabilities, measured_free):
    """Rank eligible source rows by occupancy × (1 − uncertainty) with deterministic ties."""
    rows, ij = cells(candidates.xyz)
    if len(rows) != len(candidates.xyz):
        raise ValueError("Candidate outside the recovery volume")
    indexes = (ij[:, 0], ij[:, 1])
    occ = probabilities["posterior_occ"][indexes].astype(np.float32)
    uncertainty = probabilities["posterior_uncertainty"][indexes].astype(np.float32)
    if not np.isfinite(occ).all() or not np.isfinite(uncertainty).all():
        raise ValueError("Nonfinite posterior")
    blocked = in_free_voxels(candidates.xyz, measured_free)
    score = occ * (1 - uncertainty)
    ordered = np.lexsort((candidates.source[:, 1], candidates.source[:, 0], -score))
    return ordered[~blocked[ordered]], uncertainty, blocked


def diverse_order(order, ij, cap=2):
    """Take one row per 0.25 m BEV cell each round, in descending original rank."""
    if not isinstance(cap, (int, np.integer)) or cap < 1:
        raise ValueError("BEV cap must be a positive integer")
    remaining = order
    rounds = []
    for _ in range(cap):
        if not len(remaining):
            break
        _, first = np.unique(ij[remaining], axis=0, return_index=True)
        take = np.zeros(len(remaining), dtype=bool)
        take[first] = True
        rounds.append(remaining[take])
        remaining = remaining[~take]
    return np.concatenate(rounds) if rounds else order[:0]
