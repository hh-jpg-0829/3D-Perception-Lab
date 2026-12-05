"""Causal history and future occupancy in the anchor LiDAR coordinate frame."""

from dataclasses import dataclass

import numpy as np

from perception_lab.geometry import invert_homogeneous_transform


@dataclass(frozen=True)
class BEVGrid:
    """Half-open XYZ bounds. x increases by row and y by column."""

    x: tuple[float, float]
    y: tuple[float, float]
    z: tuple[float, float]
    resolution: float

    def __post_init__(self):
        values = np.asarray((self.x, self.y, self.z), dtype=np.float64)
        if (values.shape != (3, 2) or not np.isfinite(values).all()
                or not np.isfinite(self.resolution) or self.resolution <= 0
                or np.any(values[:, 1] <= values[:, 0])):
            raise ValueError("BEV bounds must be finite, increasing pairs with positive resolution.")
        planar = np.diff(values[:2], axis=1)[:, 0] / self.resolution
        if not np.allclose(planar, np.rint(planar), atol=1e-9, rtol=0) or np.any(planar < 1):
            raise ValueError("Planar bounds must contain whole BEV cells.")

    @property
    def shape(self):
        return tuple(round((high - low) / self.resolution) for low, high in (self.x, self.y))


def validate_time_offsets(history_offsets, horizons):
    """Return chronological integer offsets. The anchor separates inputs from all targets."""
    try:
        history, future = tuple(history_offsets), tuple(horizons)
    except TypeError as exc:
        raise ValueError("History offsets and future horizons must be sequences of integers.") from exc
    if (not history or not future
            or any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer))
                   for x in (*history, *future))):
        raise ValueError("History offsets and future horizons must be nonempty integer sequences.")
    # Convert NumPy integers before arithmetic, including unsigned input from data files.
    history, future = tuple(map(int, history)), tuple(map(int, future))
    if (history[-1] != 0 or future[0] <= 0
            or any(a >= b for a, b in zip(history, history[1:]))
            or any(a >= b for a, b in zip(future, future[1:]))):
        raise ValueError("Expected increasing history ending at zero and increasing positive horizons.")
    return history, future


def anchor_frames(frame_ids, history_offsets, horizons):
    """Return anchors whose full time window is present, without crossing missing raw frames."""
    history_offsets, horizons = validate_time_offsets(history_offsets, horizons)
    ids = sorted(frame_ids)
    if len(ids) != len(set(ids)) or any(isinstance(frame, (bool, np.bool_))
                                      or not isinstance(frame, (int, np.integer)) or frame < 0 for frame in ids):
        raise ValueError("Raw frame IDs must be distinct nonnegative integers.")
    width = horizons[-1] - history_offsets[0]
    return [ids[i] - history_offsets[0] for i in range(len(ids) - width)
            if ids[i + width] - ids[i] == width]


def relative_from_anchor(anchor_pose, sensor_pose):
    """Given world-from-sensor SE(3) poses, compute anchor-from-sensor."""
    return invert_homogeneous_transform(anchor_pose) @ sensor_pose


def rasterize(points, anchor_from_sensor, grid, moving_mask=None):
    """Rasterize XYZI scans and optional moving annotations with the same row mapping.

    Output consists of two bool (H, W) arrays. Empty cells indicate no observed
    hit in the z band. Moving annotations affect only the optional diagnostic
    mask and never the occupancy input. The caller validates raw finite points
    and the calibration/poses before invoking this routine.
    """
    if points.ndim != 2 or points.shape[1] != 4 or anchor_from_sensor.shape != (4, 4):
        raise ValueError("Expected an (N,4) XYZI array and (4,4) transform.")
    if moving_mask is not None and (moving_mask.dtype != np.bool_ or moving_mask.shape != (len(points),)):
        raise ValueError("Moving mask must be bool and aligned with all input rows.")

    xyz = points[:, :3].astype(np.float64, copy=False)
    xyz = xyz @ anchor_from_sensor[:3, :3].T + anchor_from_sensor[:3, 3]
    inside = ((xyz[:, 0] >= grid.x[0]) & (xyz[:, 0] < grid.x[1])
              & (xyz[:, 1] >= grid.y[0]) & (xyz[:, 1] < grid.y[1])
              & (xyz[:, 2] >= grid.z[0]) & (xyz[:, 2] < grid.z[1]))
    shape = grid.shape
    indices = np.floor((xyz[inside, :2] - (grid.x[0], grid.y[0])) / grid.resolution).astype(np.intp)
    # Subtraction can round a point infinitesimally below the upper edge to the
    # final cell boundary. All selected source points passed the half-open test.
    np.minimum(indices, np.asarray(shape) - 1, out=indices)
    cells = indices[:, 0] * shape[1] + indices[:, 1]
    hits = np.zeros(shape, dtype=bool)
    moving = np.zeros(shape, dtype=bool)
    hits.ravel()[cells] = True
    if moving_mask is not None:
        moving.ravel()[cells[moving_mask[inside]]] = True
    return hits, moving


def build_sample(anchor, scans, poses, moving_masks, grid, history_offsets, horizons):
    """Generate causal history and future observation labels for one anchor.

    Mappings are keyed by absolute raw frame IDs. Reference future poses enter
    target rasterization only. Dynamic labels enter diagnostics only.
    """
    history_offsets, horizons = validate_time_offsets(history_offsets, horizons)
    if isinstance(anchor, (bool, np.bool_)) or not isinstance(anchor, (int, np.integer)):
        raise ValueError("Anchor frame must be an integer.")
    anchor = int(anchor)
    if anchor + history_offsets[0] < 0:
        raise ValueError("History crosses the start of the sequence.")

    def stack(offsets):
        grids = []
        for offset in offsets:
            index = anchor + offset
            transform = relative_from_anchor(poses[anchor], poses[index]) if offset else np.eye(4)
            grids.append(rasterize(scans[index], transform, grid, moving_masks.get(index)))
        return tuple(np.stack(items) for items in zip(*grids, strict=True))

    history, history_dynamic = stack(history_offsets)
    future, dynamic = stack(horizons)
    return dict(history=history, history_dynamic=history_dynamic, future=future, dynamic=dynamic)
