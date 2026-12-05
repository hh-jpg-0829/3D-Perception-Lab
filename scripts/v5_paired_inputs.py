"""Sensor-only V5 paired ten-sweep inputs for the frozen OpenPCDet reader.

Supply actual scans in newest-first order and the nine historical slot tokens
in the reader's observed (possibly padded and randomly permuted) order.
All matrices use column-vector conventions. Output point arrays are float32
[x, y, z, original LiDAR intensity, seconds before reference] in reference LiDAR.
"""
from collections import Counter
from dataclasses import dataclass
import hashlib
import json

import numpy as np


@dataclass(frozen=True)
class LidarScan:
    token: str
    scene_token: str
    timestamp_us: int
    points: np.ndarray  # original on-disk XYZ, intensity, ring
    global_from_ego: np.ndarray
    ego_from_lidar: np.ndarray
    ref_from_lidar: np.ndarray | None = None  # pass official sweep transform when available


@dataclass(frozen=True)
class RadarScan:
    token: str
    scene_token: str
    timestamp_us: int
    available_at_us: int
    points: np.ndarray  # N×18 devkit field order, including unfiltered state flags
    global_from_ego: np.ndarray
    ego_from_radar: np.ndarray
    row_ids: np.ndarray | None = None  # original PCD row numbers if a subset was loaded


@dataclass
class PairedInputs:
    inputs: dict
    lineage: dict  # all arrays in the same appended-source order; -1 = no radar match
    audit: dict


STATIC, GATED, SHUFFLE, NN = "Static-Comp", "Gated-Radar-Vel-Comp", "Radar-Shuffle-Ctrl", "NN-1.5m"


def rigid(matrix):
    m = np.asarray(matrix, dtype=np.float64)
    if (m.shape != (4, 4) or not np.isfinite(m).all() or not np.array_equal(m[3], [0, 0, 0, 1])
            or not np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-6, rtol=0)
            or not np.isclose(np.linalg.det(m[:3, :3]), 1, atol=1e-6, rtol=0)):
        raise ValueError("Expected finite proper rigid transform")
    return m


def transform(xyz, matrix):
    return xyz @ matrix[:3, :3].T + matrix[:3, 3]


def front_sector(xyz):
    """Closed ±15 degrees, strictly in front of the reference ego origin."""
    x, y = xyz[:, 0], xyz[:, 1]
    return (x > 0) & (np.abs(np.arctan2(y, x)) <= np.deg2rad(15.))


def radar_at(radars, scene, stamp):
    usable = [r for r in radars if r.scene_token == scene and r.timestamp_us <= stamp
              and r.available_at_us <= stamp]
    if not usable:
        return None
    r = max(usable, key=lambda item: item.timestamp_us)
    if sum(x.timestamp_us == r.timestamp_us for x in usable) != 1 or r.available_at_us < r.timestamp_us:
        raise ValueError("Ambiguous or invalid RADAR_FRONT acquisition times")
    return r


def nearest(xy, radar_xy, valid, row_ids):
    """Closed 1.5 m radius. Equal-distance ties choose the smaller original radar row."""
    rows = np.flatnonzero(valid)
    result = np.full(len(xy), -1, dtype=np.int64)
    if not len(rows):
        return result
    rows = rows[np.argsort(row_ids[rows], kind="stable")]
    for start in range(0, len(xy), 2048):
        query = xy[start:start + 2048]
        dist2 = ((query[:, None, :] - radar_xy[rows][None, :, :]) ** 2).sum(axis=2)
        j = dist2.argmin(axis=1)
        keep = dist2[np.arange(len(j)), j] <= 1.5 ** 2
        result[start + np.flatnonzero(keep)] = rows[j[keep]]
    return result


def associations(xyz_ego, scan, radar, ref):
    """Use past radar in the historical LiDAR ego frame; vectors are returned in anchor ego."""
    raw = np.asarray(radar.points, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != 18:
        raise ValueError("Expected N×18 native RADAR_FRONT columns")
    ids = np.arange(len(raw), dtype=np.int64) if radar.row_ids is None else np.asarray(radar.row_ids)
    if (ids.shape != (len(raw),) or ids.dtype.kind not in "iu" or np.any(ids < 0)
            or len(np.unique(ids)) != len(ids)):
        raise ValueError("Invalid original radar row IDs")
    world_from_radar = rigid(radar.global_from_ego) @ rigid(radar.ego_from_radar)
    hist_from_radar = np.linalg.solve(scan.global_from_ego, world_from_radar)
    anchor_from_radar = np.linalg.solve(ref.global_from_ego, world_from_radar)
    valid = (np.isfinite(raw[:, [0, 1, 2, 8, 9]]).all(axis=1)
             & (raw[:, 14] == 0) & (raw[:, 11] == 3))
    xy = np.zeros((len(raw), 2))
    vel_anchor = np.zeros_like(xy)
    xy[valid] = transform(raw[valid, :3], hist_from_radar)[:, :2]
    vel_anchor[valid] = raw[valid, 8:10] @ anchor_from_radar[:2, :2].T
    speed = np.zeros(len(raw))
    speed[valid] = np.linalg.norm(raw[valid, 8:10], axis=1)
    dynamic = valid & np.isin(raw[:, 3], [0, 2, 6]) & (speed >= .5) & (speed <= 40.)
    gated = nearest(xyz_ego[:, :2], xy, dynamic, ids)
    gated[xyz_ego[:, 2] < .25] = -1
    # The ungated control uses quality-valid returns, without a height or motion gate.
    nn = nearest(xyz_ego[:, :2], xy, valid, ids)
    return ids, vel_anchor, gated, nn


def build_paired_inputs(lidars, radars, *, reader_tokens, seed):
    """Build six arrays before dataset.prepare_data (which applies the model's own ROI/shuffle).

    A radar sample is rigidly aligned to the historical LiDAR ego frame at matching time;
    no extra extrapolation is applied before association. Donor IDs are frozen in the
    reference-ego sector before warping. All four compensation arms append those same
    rows at dt=0, retaining unchanged old observations at their original time offsets.
    """
    scans = list(lidars)
    radars = list(radars)
    slots = list(reader_tokens)
    if not 1 <= len(scans) <= 10:
        raise ValueError("Expected 1–10 distinct contiguous physical LiDAR scans")
    ref = scans[0]
    keys = [s.token for s in scans]
    if any(not isinstance(s.timestamp_us, (int, np.integer)) or s.timestamp_us < 0 for s in scans):
        raise ValueError("Expected nonnegative integer LiDAR timestamp in microseconds")
    if (len(set(keys)) != len(keys) or any(s.scene_token != ref.scene_token for s in scans)
            or any(a.timestamp_us <= b.timestamp_us for a,b in zip(scans, scans[1:]))):
        raise ValueError("LiDAR scans must be unique, same-scene, strictly newest first")
    expected = keys[1:] + [keys[-1]] * (10-len(scans))
    if Counter(expected) != Counter(slots):
        raise ValueError("Reader history multiset does not match real scans and scene-start padding")
    if len({r.token for r in radars}) != len(radars):
        raise ValueError("Duplicate radar measurement token")
    for r in radars:
        if r.scene_token == ref.scene_token and (
                any(not isinstance(t, (int, np.integer)) or t < 0 for t in (r.timestamp_us, r.available_at_us))
                or r.available_at_us < r.timestamp_us):
            raise ValueError("Invalid radar measurement/availability timestamps")
    ref_world = rigid(ref.global_from_ego) @ rigid(ref.ego_from_lidar)
    key_index = {key:i for i, key in enumerate(keys)}
    # Build distinct scans once; repeated reader slots are emitted later with their
    # real physical rank, not promoted to older 'donor scans' by artificial padding.
    buffers = {}
    donors = []
    source_scan, source_row, gated_ids, nn_ids, donor_dt = [], [], [], [], []
    radar_names = []
    vectors = {}  # (measurement token index, raw radar row) -> compensated XY in reference ego
    radar_use = []
    donor_counts = {}
    delays = []
    for rank, scan in enumerate(scans):
        world = rigid(scan.global_from_ego) @ rigid(scan.ego_from_lidar)
        sensor_to_ref = np.linalg.solve(ref_world, world)
        if scan.ref_from_lidar is not None:
            official = rigid(scan.ref_from_lidar)
            if not np.allclose(official, sensor_to_ref, atol=1e-6, rtol=0):
                raise ValueError(f"Inconsistent official sweep transform for {scan.token}")
            sensor_to_ref = official
        raw = np.asarray(scan.points)
        if (raw.ndim != 2 or raw.shape[1] != 5 or raw.dtype.kind != "f" or raw.dtype.itemsize != 4
                or not len(raw) or not np.isfinite(raw).all()):
            raise ValueError("Expected nonempty finite float32 LiDAR XYZIR array")
        raw = raw.astype(np.float32, copy=False)
        rows = np.arange(len(raw))
        # Official reader removes the sensor-centric open 1m square only in get_sweep().
        keep = ~((np.abs(raw[:, 0]) < 1.) & (np.abs(raw[:, 1]) < 1.))
        if rank:
            rows = rows[keep]
        data = np.empty((len(rows), 5), dtype=np.float32)
        data[:, :4] = raw[rows, :4]
        if rank:
            # Mirror the reference loader's float64 homogeneous dot with float32 writeback.
            xyzh = np.vstack((data[:, :3].T, np.ones(len(data))))
            data[:, :3] = (sensor_to_ref @ xyzh)[:3].T
        data[:, 4] = ref.timestamp_us * 1e-6 - scan.timestamp_us * 1e-6
        actual_dt = (ref.timestamp_us - scan.timestamp_us) / 1e6
        delays.append(actual_dt)
        in_sector = front_sector(transform(data[:, :3], ref.ego_from_lidar))
        buffers[scan.token] = (data, in_sector, keep)
        if rank < 5:
            continue
        candidates = data[in_sector].copy()
        candidates[:, 4] = 0.
        ids = rows[in_sector]
        donors.append(candidates)
        source_scan.append(np.full(len(ids), rank, dtype=np.int64))
        source_row.append(ids)
        donor_dt.append(np.full(len(ids), actual_dt))
        gated = np.full((len(ids), 2), -1, dtype=np.int64)
        legacy = gated.copy()
        radar = radar_at(radars, scan.scene_token, scan.timestamp_us)
        radar_use.append((scan.token, radar.token if radar else None, radar.timestamp_us if radar else None,
                          radar.available_at_us if radar else None))
        if radar is not None:
            if radar.token not in radar_names:
                radar_names.append(radar.token)
            rid = radar_names.index(radar.token)
            historic_xyz = transform(raw[ids, :3], scan.ego_from_lidar)
            raw_ids, vel, g, n = associations(historic_xyz, scan, radar, ref)
            for indices, array in ((g, gated), (n, legacy)):
                matched = indices >= 0
                array[matched, 0] = rid
                array[matched, 1] = raw_ids[indices[matched]]
                for row in np.unique(indices[matched]):
                    vectors[(rid, int(raw_ids[row]))] = vel[row]
        gated_ids.append(gated)
        nn_ids.append(legacy)
        donor_counts[scan.token] = dict(sector=len(ids), gated=int((gated[:,0]>=0).sum()),
                                       nearest_only=int((legacy[:,0]>=0).sum()))

    full, damaged = [], []
    removed_by_slot = []
    for i, token in enumerate([ref.token] + slots):
        data, mask, keep = buffers[token]
        if i and token == ref.token:  # reference duplicated as a get_sweep() history slot
            data, mask = data[keep], mask[keep]
        full.append(data)
        remove = mask if key_index[token] < 5 else np.zeros(len(data), dtype=bool)
        damaged.append(data[~remove])
        removed_by_slot.append(int(remove.sum()))
    clean, dropout = np.concatenate(full), np.concatenate(damaged)
    def combine(parts, shape, dtype):
        return np.concatenate(parts) if parts else np.empty(shape, dtype=dtype)
    donated = combine(donors, (0, 5), np.float32)
    source = np.column_stack((combine(source_scan,(0,),np.int64), combine(source_row,(0,),np.int64)))
    gated = combine(gated_ids,(0,2),np.int64)
    legacy = combine(nn_ids,(0,2),np.int64)
    dt = combine(donor_dt,(0,),float)
    unique, inverse = np.unique(gated[gated[:, 0] >= 0], axis=0, return_inverse=True)
    permutation = np.random.default_rng(seed).permutation(len(unique))
    shuffled = gated.copy()
    shuffled[gated[:, 0] >= 0] = unique[permutation][inverse.reshape(-1)]
    def warped(matches):
        points = donated.copy()
        matched = matches[:, 0] >= 0
        unique_ids, reverse = np.unique(matches[matched], axis=0, return_inverse=True)
        if len(unique_ids):
            v = np.asarray([vectors[tuple(k)] for k in unique_ids])[reverse.reshape(-1)]
            delta = np.column_stack((v * dt[matched, None], np.zeros(len(v))))
            points[matched, :3] += delta @ ref.ego_from_lidar[:3, :3]
        return np.concatenate([dropout, points])
    inputs = {"Clean":clean, "Dropout":dropout, STATIC:np.concatenate([dropout, donated]),
              GATED:warped(gated), SHUFFLE:warped(shuffled), NN:warped(legacy)}
    digest = hashlib.sha256(json.dumps(keys, separators=(",", ":")).encode())
    digest.update(source.astype("<i8", copy=False).tobytes())
    audit = dict(physical_scan_tokens=keys, reader_history=slots, radar_tokens=radar_names,
                 radar_reads=radar_use, donor_counts_by_scan=donor_counts,
                 real_scan_dt_seconds=delays, total_reader_slots=len(full),
                 padded_slots=10-len(scans), removed_by_reader_slot=removed_by_slot,
                 donor_source_sha256=digest.hexdigest(), appended_per_compensation_arm=len(source),
                 appended_dt_seconds=0., gated_points=int((gated[:, 0] >= 0).sum()),
                 nn_points=int((legacy[:, 0] >= 0).sum()), matched_distinct_radar=len(unique),
                 shuffled_distinct_moved=int(np.sum(permutation != np.arange(len(unique)))),
                 counts={k:len(p) for k,p in inputs.items()}, shuffle_seed=int(seed),
                 input_sha256={k:hashlib.sha256(p.astype("<f4", copy=False).ravel().view(np.uint8)).hexdigest()
                               for k,p in inputs.items()},
                 dt_definition="five most recent distinct scans; real timestamps for propagation")
    lineage = dict(source=source, history_dt_seconds=dt, gated_radar=gated, nn_radar=legacy,
                   shuffled_velocity_radar=shuffled, matched_radar_ids=unique,
                   shuffled_radar_ids=unique[permutation])
    return PairedInputs(inputs=inputs, lineage=lineage, audit=audit)
