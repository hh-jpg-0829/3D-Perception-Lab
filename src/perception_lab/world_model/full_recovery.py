"""One causal point domain for current-scan recovery and frozen-detector inputs."""
from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np

from .mini_geometry import GRID, Z_EDGES, cells, sector_rows
from .mini_recovery import in_free_voxels


@dataclass(frozen=True)
class HistoricalSweep:
    token: str
    timestamp_us: int
    xyzi: np.ndarray          # All original LiDAR rows, already in anchor ego coordinates.
    radar_token: str
    radar_row: np.ndarray     # Native radar PCD row, or -1 for rejected association.
    velocity_xy: np.ndarray   # Compensated planar velocity expressed in anchor ego, m/s.
    radar_us: int | None = None
    association_m: np.ndarray | None = None


@dataclass(frozen=True)
class FrozenPool:
    tokens: tuple
    radar_tokens: tuple
    source: np.ndarray        # (newest-first historical sweep slot, original LiDAR row)
    xyzi: np.ndarray
    age_s: np.ndarray
    motion_xy: np.ndarray
    radar_row: np.ndarray
    sha256: str

    @property
    def motion_valid(self):
        return self.radar_row >= 0


def freeze_history(sweeps, anchor_us, *, voxel_m=.12):
    """Freeze ROI, 30° sector and voxel representatives before applying any velocity."""
    if not np.isfinite(voxel_m) or voxel_m <= 0 or not sweeps:
        raise ValueError("Expected positive candidate voxel and at least one historical sweep")
    tokens = tuple(s.token for s in sweeps)
    if len(set(tokens)) != len(tokens):
        raise ValueError("Historical LiDAR tokens must be distinct")
    sources, features, ages, radar_rows, velocities = [], [], [], [], []
    previous = anchor_us
    for slot, sweep in enumerate(sweeps):
        xyzi = np.asarray(sweep.xyzi)
        n = len(xyzi)
        radar_ids = np.asarray(sweep.radar_row)
        velocity = np.asarray(sweep.velocity_xy)
        if (sweep.timestamp_us >= previous or xyzi.shape != (n,4) or not np.isfinite(xyzi).all()
                or velocity.shape != (n,2) or not np.isfinite(velocity).all()
                or radar_ids.shape != (n,) or radar_ids.dtype.kind not in "iu" or (radar_ids < -1).any()
                or ((radar_ids == -1)[:,None] & (velocity != 0)).any()):
            raise ValueError("Invalid or noncausal historical observation")
        previous = sweep.timestamp_us
        rows, _ = cells(xyzi[:,:3])
        rows = rows[sector_rows(xyzi[rows,:3])]
        sources.append(np.column_stack((np.full(len(rows),slot),rows)).astype("<i8"))
        features.append(xyzi[rows].astype("<f4"))
        ages.append(np.full(len(rows),(anchor_us-sweep.timestamp_us)*1e-6,dtype="<f8"))
        radar_rows.append(radar_ids[rows])
        velocities.append(velocity[rows])
    source, xyzi, age, radar_ids, velocity = map(np.concatenate,(sources,features,ages,radar_rows,velocities))
    voxels = np.floor(xyzi[:,:3] / voxel_m).astype(np.int64)
    chosen = np.sort(np.unique(voxels,axis=0,return_index=True)[1])  # newest sweep, then original row
    source, xyzi, age, radar_ids, velocity = (a[chosen] for a in (source,xyzi,age,radar_ids,velocity))
    h = sha256(json.dumps(tokens,separators=(",",":")).encode())
    for array in (source,xyzi,age):
        h.update(array.tobytes())
    return FrozenPool(tokens,tuple(s.radar_token for s in sweeps),source,xyzi,age,velocity,radar_ids,h.hexdigest())


def projected_xyz(pool, mode, seed=0):
    """Keep associations fixed. Shuffle distinct measured velocity IDs, not LiDAR rows."""
    xyz = pool.xyzi[:,:3].copy()
    if mode in ("static","zero"):
        return xyz
    if mode not in ("gated","shuffle"):
        raise ValueError(f"Unknown velocity mode {mode}")
    rows = np.flatnonzero(pool.motion_valid)
    velocity = pool.motion_xy[rows]
    if mode == "shuffle" and len(rows):
        unique_tokens = {t:i for i,t in enumerate(sorted(set(pool.radar_tokens)))}
        slot_to_radar = np.array([unique_tokens[t] for t in pool.radar_tokens])
        identity = np.column_stack((slot_to_radar[pool.source[rows,0]],pool.radar_row[rows]))
        _, first, inverse = np.unique(identity,axis=0,return_index=True,return_inverse=True)
        inverse = inverse.reshape(-1)
        velocity = velocity[first[np.random.default_rng(seed).permutation(len(first))]][inverse]
    xyz[rows,:2] += velocity * pool.age_s[rows,None]
    return xyz


@dataclass(frozen=True)
class Selection:
    rows: np.ndarray
    xyz: np.ndarray
    budget: int
    eligible: int
    status: str
    free_rejections: int


def physical_common_domain(positions, damaged_free):
    """Common observable support for a paired physical intervention, excluded from model rankings."""
    admissible = None
    for xyz in positions:
        rows, _ = cells(xyz)
        allowed = np.zeros(len(xyz),bool)
        allowed[rows] = sector_rows(xyz[rows]) & ~in_free_voxels(xyz,damaged_free)[rows]
        admissible = allowed if admissible is None else admissible & allowed
    if admissible is None:
        raise ValueError("Need the physical arms to determine their common support")
    return admissible


def select_budget(pool, xyz, damaged_free, budget, *, seed, posterior=None, common_domain=None):
    """Rank one frozen domain, abstaining when a fair exact-budget result is impossible."""
    xyz = np.asarray(xyz)
    damaged_free = np.asarray(damaged_free)
    if (xyz.shape != (len(pool.source),3) or not np.isfinite(xyz).all() or
            damaged_free.shape != (*GRID.shape,len(Z_EDGES)-1) or damaged_free.dtype != bool or
            budget not in (512,1024)):
        raise ValueError("Unexpected coordinates, damaged free mask or benchmark budget")
    rows, ij = cells(xyz)
    blocked = in_free_voxels(xyz,damaged_free)
    in_sector = sector_rows(xyz[rows])
    valid = in_sector & ~blocked[rows]
    if common_domain is not None:
        common_domain = np.asarray(common_domain)
        if common_domain.dtype != bool or common_domain.shape != (len(xyz),) or posterior is not None:
            raise ValueError("Shared support is only defined for the paired physical control")
        valid &= common_domain[rows]
    eligible, ij = rows[valid], ij[valid]
    # The physical arms use identical preassigned priorities for common source IDs.
    priority = np.random.default_rng(seed).random(len(pool.source))[eligible]
    if posterior is None:
        order = np.argsort(priority,kind="stable")
    else:
        occ, uncertainty = (np.asarray(posterior[k]) for k in ("posterior_occ","posterior_uncertainty"))
        for array in (occ,uncertainty):
            if (array.shape != GRID.shape or not np.isfinite(array).all()
                    or np.any((array<0)|(array>1))):
                raise ValueError("Posterior must be a finite probability map")
        # Motion confidence enters through gated physical positions above; an unmatched
        # candidate keeps its static position and retains its occupancy ranking opportunity.
        q = ij[:,0], ij[:,1]
        order = np.lexsort((priority,-(occ[q]*(1-uncertainty[q]))))
    enough = len(eligible) >= budget
    chosen = eligible[order[:budget]] if enough else eligible[:0]
    return Selection(chosen,xyz[chosen],budget,len(eligible),"ok" if enough else "insufficient_candidates",
                     int(np.count_nonzero(in_sector & blocked[rows])))


def visible_detector_input(visible_ego_xyzi, ego_from_lidar):
    """Encode the real damaged scan, including when historical recovery must abstain."""
    visible = np.asarray(visible_ego_xyzi)
    if (visible.ndim != 2 or visible.shape[1] != 4 or not np.isfinite(visible).all()
            or sector_rows(visible[:,:3]).any()):
        raise ValueError("Detector export requires damaged current LiDAR observations")
    return _detector_coordinates(visible,ego_from_lidar)


def _detector_coordinates(merged, ego_from_lidar):
    tf = np.asarray(ego_from_lidar)
    if (tf.shape != (4,4) or not np.isfinite(tf).all() or not np.array_equal(tf[3],[0,0,0,1])
            or not np.allclose(tf[:3,:3].T@tf[:3,:3],np.eye(3),atol=1e-6,rtol=0)
            or not np.isclose(np.linalg.det(tf[:3,:3]),1.,atol=1e-6,rtol=0)):
        raise ValueError("Detector export requires a rigid extrinsic")
    points = np.zeros((len(merged),5),dtype=np.float32)
    points[:,:3] = (merged[:,:3]-tf[:3,3]) @ tf[:3,:3]
    points[:,3] = merged[:,3]
    return points


def centerpoint_input(visible_ego_xyzi, pool, selection, ego_from_lidar):
    """Return current observed + selected history in reference-LiDAR XYZ/intensity/dt=0."""
    if selection.status != "ok":
        raise ValueError("Cannot export donor points from an abstention")
    visible = visible_detector_input(visible_ego_xyzi,ego_from_lidar)
    donors = _detector_coordinates(np.column_stack((selection.xyz,pool.xyzi[selection.rows,3])),ego_from_lidar)
    return np.concatenate((visible,donors))
