"""Sensor and BEV primitives for the nuScenes-mini experiment (metres, ego x forward)."""
from pathlib import Path

import numpy as np

from .data import BEVGrid
from .wm21_observation import _geometry, _reference_rays


OBS_Z_MIN, OBS_Z_MAX = .30, 3.50
RECOVERY_Z = (-.50, 3.50)
SELF_RANGE_M = 1.50
Z_EDGES = (OBS_Z_MIN, 1., 1.80, OBS_Z_MAX)
FREE_RULE = "any_lower_two"
RAY_STRIDE = 8
GRID = BEVGrid((0., 40.), (-20., 20.), (OBS_Z_MIN, OBS_Z_MAX), .25)
IMAGE_HW = (224, 400)


def rigid(record):
    """nuScenes stores unit quaternions in scalar-first (w, x, y, z) order."""
    q = np.asarray(record["rotation"], dtype=np.float64)
    p = np.asarray(record["translation"], dtype=np.float64)
    if (q.shape != (4,) or p.shape != (3,) or not np.isfinite(p).all()
            or not np.isclose(np.linalg.norm(q), 1., atol=1e-4, rtol=0)):
        raise ValueError("Invalid nuScenes pose or calibration")
    w, x, y, z = q / np.linalg.norm(q)
    out = np.eye(4)
    out[:3, 3] = p
    out[:3, :3] = [
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    return out


def local_points(xyz, transform):
    return xyz @ transform[:3, :3].T + transform[:3, 3]


def resized_intrinsics(intrinsic, height, width):
    if height <= 0 or width <= 0:
        raise ValueError("Invalid source image shape")
    k = np.asarray(intrinsic, dtype=np.float64).copy()
    if k.shape != (3, 3) or not np.isfinite(k).all():
        raise ValueError("Invalid camera intrinsics")
    k[0] *= IMAGE_HW[1] / width
    k[1] *= IMAGE_HW[0] / height
    return k.astype(np.float32)


def sector_rows(xyz, center_deg=0.):
    """Mask in the anchor ego frame. 30 degrees total, lower edge included."""
    if not np.isfinite(center_deg):
        raise ValueError("Nonfinite sector centre")
    angle = (np.rad2deg(np.arctan2(xyz[:, 1], xyz[:, 0])) - center_deg + 180) % 360 - 180
    return (angle >= -15.) & (angle < 15.)


def cells(xyz, *, z_bounds=RECOVERY_Z):
    """Return original row indices and XY bins for the specified half-open height band."""
    low = np.array([GRID.x[0], GRID.y[0], z_bounds[0]])
    high = np.array([GRID.x[1], GRID.y[1], z_bounds[1]])
    rows = np.nonzero(((xyz >= low) & (xyz < high)).all(axis=1))[0]
    ij = np.minimum(((xyz[rows, :2] - low[:2]) / GRID.resolution).astype(np.intp), np.array(GRID.shape)-1)
    return rows, ij


def clearance_free(occupied, traversed, rule=FREE_RULE):
    """Horizontal driving-clearance evidence. Unsampled heights stay unobserved."""
    if rule == "any_lower_two":
        clear = traversed[:, :, :2].any(axis=-1)
    elif rule == "both_lower_two":
        clear = traversed[:, :, :2].all(axis=-1)
    else:
        raise ValueError(f"Unknown clearance rule: {rule}")
    return clear & ~occupied


def lidar_features(points, transform, ray_stride, kernel, *, sector_center=None):
    """Measure above-ground obstacle evidence in anchor ego coordinates.

    Radius is measured in the emitting sensor frame, including for past sweeps.
    Ground returns can supply traversed ray segments without marking an obstacle.
    """
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 4 or not np.isfinite(points).all():
        raise ValueError("Expected finite (N, 4) LiDAR returns")
    points = points[np.linalg.norm(points[:, :3], axis=1) >= SELF_RANGE_M]
    if sector_center is not None:
        keep = ~sector_rows(local_points(points[:, :3], transform), sector_center)
        points = points[keep]
    xyz, origin, edges, hits = _geometry(points, transform, GRID, Z_EDGES)
    rays = np.ascontiguousarray(xyz[::ray_stride])
    if kernel is None:
        seen = _reference_rays(rays, origin, edges, hits, GRID)
    else:
        seen = np.zeros_like(hits)
        kernel(rays, len(rays), origin, GRID.x[0], GRID.y[0], GRID.resolution,
               *GRID.shape, np.ascontiguousarray(edges), len(edges)-1, hits, seen)
    occupied = hits.any(axis=-1)
    free = clearance_free(occupied, seen)
    features = np.zeros((5, *GRID.shape), dtype=np.float32)
    features[:3] = np.stack([occupied, free, ~(occupied | free)])
    rows, ij = cells(xyz, z_bounds=GRID.z)
    if len(rows):
        linear = ij[:, 0] * GRID.shape[1] + ij[:, 1]
        count = np.bincount(linear, minlength=np.prod(GRID.shape))
        features[3] = np.log1p(count.reshape(GRID.shape)) / 4.
        # Nearest-rank 90th percentile per occupied cell. Keep physical height / 3 m.
        order = np.lexsort((xyz[rows, 2], linear))
        bins = np.flatnonzero(count)
        lengths = count[bins]
        starts = np.cumsum(lengths) - lengths
        ranks = starts + (9*lengths+9)//10 - 1
        features[4].ravel()[bins] = xyz[rows[order[ranks]], 2] / 3.
    return features, seen.astype(bool) & ~hits.astype(bool)


def radar_features(radar):
    rows, ij = cells(radar[:, :3])
    result = np.zeros((5, *GRID.shape), dtype=np.float32)
    if not len(rows):
        return result
    flat = ij[:, 0] * GRID.shape[1] + ij[:, 1]
    count = np.bincount(flat, minlength=np.prod(GRID.shape))
    result[0] = (count > 0).reshape(GRID.shape)
    values = radar[rows, 3:6]
    for channel, array in enumerate((*values.T, np.linalg.norm(values[:, 1:], axis=1)), start=1):
        total = np.bincount(flat, weights=array, minlength=len(count))
        result[channel] = (total / np.maximum(count, 1) / 20.).reshape(GRID.shape)
    return result


def read_radar(path):
    """Read official binary PCD fields, applying devkit default filters.

    Uses the labelled binary layout rather than packed C struct alignment.
    Keeps xyz, RCS and compensated sensor-frame vx/vy in their original units.
    """
    with Path(path).open("rb") as handle:
        header = {}
        for _ in range(40):
            line = handle.readline(2048)
            if not line:
                raise ValueError(f"Truncated PCD header: {path}")
            key, *vals = line.decode("ascii").strip().split() or [""]
            if key and not key.startswith("#"):
                header[key] = vals
            if key == "DATA":
                break
        if header.get("DATA") != ["binary"]:
            raise ValueError(f"Expected binary PCD: {path}")
        fields = header["FIELDS"]
        sizes = list(map(int, header["SIZE"]))
        types = [{"F": "f", "I": "i", "U": "u"}[name] for name in header["TYPE"]]
        if header["COUNT"] != ["1"] * len(fields):
            raise ValueError("Expected scalar nuScenes radar fields")
        dtype = np.dtype([(name, f"<{kind}{size}") for name, kind, size in zip(fields, types, sizes, strict=True)])
        points = int(header["POINTS"][0])
        if points < 0:
            raise ValueError(f"Invalid radar point count: {path}")
        header_bytes = handle.tell()
        payload = handle.read()
    size = points * dtype.itemsize
    trailer = payload[size:]
    # Official mini PCDs store records immediately after the header and leave
    # a zero-filled trailer so the total file size equals 4096 + record bytes.
    padded = len(trailer) == 4096 - header_bytes and not any(trailer)
    if len(payload) < size or (trailer not in (b"", b"\n", b"\r\n") and not padded):
        raise ValueError(f"Radar payload length does not match header: {path}")
    values = np.frombuffer(payload, dtype=dtype, count=points)
    names = ("x", "y", "z", "rcs", "vx_comp", "vy_comp")
    if len(values) == 1 and np.isnan(values["x"][0]):
        return np.empty((0, 6), dtype=np.float32)
    keep = ((values["invalid_state"] == 0) & np.isin(values["dyn_prop"], np.arange(7))
            & (values["ambig_state"] == 3))
    radar = np.column_stack([values[k][keep] for k in names]).astype(np.float32)
    if not np.isfinite(radar).all():
        raise ValueError(f"Nonfinite accepted radar point: {path}")
    return radar


def box_footprints(boxes):
    """Cell-centre box footprints in the anchor XY plane; unknown-speed boxes ignored."""
    dynamic, static, invalid = np.zeros((3, *GRID.shape), dtype=bool)
    for box in boxes:
        center = box["center"]
        width, length, height = box["size"]
        if center[2]+height/2 < GRID.z[0] or center[2]-height/2 >= GRID.z[1]:
            continue
        rotation = box["rotation"]
        heading = np.arctan2(rotation[1, 0], rotation[0, 0])
        cos, sin = np.cos(heading), np.sin(heading)
        radius = np.hypot(length, width) / 2.
        start = np.maximum(0, np.floor((center[:2]-radius-[GRID.x[0], GRID.y[0]])/GRID.resolution).astype(int))
        stop = np.minimum(GRID.shape, np.ceil((center[:2]+radius-[GRID.x[0], GRID.y[0]])/GRID.resolution).astype(int))
        if np.any(stop <= start):
            continue
        rx = (np.arange(start[0], stop[0])+.5)*GRID.resolution + GRID.x[0] - center[0]
        ry = (np.arange(start[1], stop[1])+.5)*GRID.resolution + GRID.y[0] - center[1]
        a = cos*rx[:, None] + sin*ry
        b = -sin*rx[:, None] + cos*ry
        target = invalid if not np.isfinite(box["speed"]) else dynamic if box["speed"] > .5 else static
        target[start[0]:stop[0], start[1]:stop[1]] |= (np.abs(a)<=length/2) & (np.abs(b)<=width/2)
    return dynamic, static & ~dynamic, ~invalid | dynamic
