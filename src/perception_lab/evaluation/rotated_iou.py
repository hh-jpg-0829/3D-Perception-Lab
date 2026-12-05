"""Float64 overlaps for upright KITTI boxes in rectified camera coordinates.

Points below the box bottom point toward positive camera y. Positive rotation_y
rotates local +x toward -z. Public matrices index the first input by row.
"""

import math

import numpy as np


def _boxes(values, columns, sizes):
    boxes = np.asarray(values, dtype=np.float64)
    if boxes.ndim != 2 or boxes.shape[1] != columns:
        raise ValueError(f"boxes must have shape (N, {columns})")
    if not np.isfinite(boxes).all() or np.any(boxes[:, sizes] <= 0):
        raise ValueError("KITTI boxes need finite values and strictly positive dimensions")
    return boxes


def _cut(vertices, axis, bound, side):
    """Clip a cyclic convex polygon to side * (coordinate - bound) >= 0."""
    if not vertices:
        return []
    out = []
    start = vertices[-1]
    ds = side * (start[axis] - bound)
    for end in vertices:
        de = side * (end[axis] - bound)
        if (ds < 0) != (de < 0):
            # Opposite signed distances guarantee a nonzero denominator, even
            # for a shallow crossing. Set the clipped coordinate exactly.
            u = ds / (ds - de)
            other = 1 - axis
            cross = start[other] + u * (end[other] - start[other])
            out.append((bound, cross) if axis == 0 else (cross, bound))
        if de >= 0:
            out.append(end)
        start, ds = end, de
    return out


def _intersection(a, b):
    # Move into a's own BEV frame BEFORE forming any corners. Axis-aligned
    # clipping avoids unstable world-coordinate line determinants.
    dx, dz = b[0] - a[0], b[1] - a[1]
    c, s = math.cos(a[4]), math.sin(a[4])
    x, z = c * dx - s * dz, s * dx + c * dz
    hx, hz = a[2] * 0.5, a[3] * 0.5
    phase = b[4] - a[4]
    cb, sb = math.cos(phase), math.sin(phase)
    ux, uz = cb * b[2] * 0.5, -sb * b[2] * 0.5
    vx, vz = sb * b[3] * 0.5, cb * b[3] * 0.5
    polygon = [(x-ux-vx, z-uz-vz), (x+ux-vx, z+uz-vz),
               (x+ux+vx, z+uz+vz), (x-ux+vx, z-uz+vz)]
    if all(abs(px) <= hx and abs(pz) <= hz for px, pz in polygon):
        return b[2] * b[3]
    for axis, bound, side in ((0, -hx, 1), (0, hx, -1), (1, -hz, 1), (1, hz, -1)):
        polygon = _cut(polygon, axis, bound, side)
        if len(polygon) < 3:
            return 0.0
    # Translated shoelace fan; the resulting vertices are counterclockwise.
    x0, z0 = polygon[0]
    area = 0.5 * math.fsum(
        (px-x0) * (qz-z0) - (pz-z0) * (qx-x0)
        for (px, pz), (qx, qz) in zip(polygon[1:-1], polygon[2:])
    )
    limit = min(a[2] * a[3], b[2] * b[3])
    # Permit only roundoff in an area, never conceal a bad IoU with clipping.
    if area < -32 * math.ulp(limit) or area > limit + 32 * math.ulp(limit):
        raise ArithmeticError(f"invalid intersection area {area} for bound {limit}")
    if area > limit:
        return limit
    return max(0.0, area)


def _areas(a, b):
    result = np.zeros((len(a), len(b)), dtype=np.float64)
    # Exact separating AABBs provide a conservative broad phase. Touching
    # AABBs have zero area and are safe to discard.
    def extents(rectangles):
        c, s = np.abs(np.cos(rectangles[:, 4])), np.abs(np.sin(rectangles[:, 4]))
        length, width = rectangles[:, 2], rectangles[:, 3]
        return 0.5 * np.column_stack((c * length + s * width, s * length + c * width))

    ea, eb = extents(a), extents(b)
    delta = np.abs(a[:, None, :2] - b[None, :, :2])
    pairs = np.nonzero(np.all(delta < ea[:, None, :] + eb[None, :, :], axis=2))
    for i, j in zip(*pairs):
        result[i, j] = _intersection(a[i], b[j])
    return result


def rotate_iou_gpu_eval(boxes, query_boxes, criterion=-1, device_id=0):
    """CPU replacement for the OpenPCDet five-column CUDA entry point.

    Columns: (x, z, length, width, rotation_y). The historical CUDA kernel
    passes the query box first internally, so 0 divides by the query area
    and 1 by the row area. Other criteria return raw intersection area.
    device_id is accepted to keep the upstream call signature.
    """
    a = _boxes(boxes, 5, slice(2, 4))
    b = _boxes(query_boxes, 5, slice(2, 4))
    area = _areas(a, b)
    aa = (a[:, 2] * a[:, 3])[:, None]
    ab = (b[:, 2] * b[:, 3])[None, :]
    if criterion == -1:
        return area / (aa + ab - area)
    if criterion == 0:
        return area / ab
    if criterion == 1:
        return area / aa
    return area


def kitti_box_overlaps(boxes, query_boxes):
    """Return (BEV IoU, 3D IoU) together, sharing one polygon pass.

    Inputs are (N,7)/(M,7) in (x,y_bottom,z,length,height,width,rotation_y);
    both output arrays have shape (N,M) and dtype float64.
    """
    a = _boxes(boxes, 7, slice(3, 6))
    b = _boxes(query_boxes, 7, slice(3, 6))
    area = _areas(a[:, [0, 2, 3, 5, 6]], b[:, [0, 2, 3, 5, 6]])
    aa = (a[:, 3] * a[:, 5])[:, None]
    ab = (b[:, 3] * b[:, 5])[None, :]
    ha, hb = a[:, None, 4], b[None, :, 4]
    # Relative camera y avoids subtracting two large absolute top heights.
    dy = b[None, :, 1] - a[:, None, 1]
    height = np.maximum(0.0, np.minimum(0.0, dy) - np.maximum(-ha, dy - hb))
    intersection = area * height
    return area / (aa + ab - area), intersection / (aa * ha + ab * hb - intersection)


def kitti_box_overlap(boxes, query_boxes, metric="3d"):
    """Pairwise overlaps for seven-column KITTI boxes, returning float64."""
    if metric == "area":
        a = _boxes(boxes, 7, slice(3, 6))
        b = _boxes(query_boxes, 7, slice(3, 6))
        return _areas(a[:, [0, 2, 3, 5, 6]], b[:, [0, 2, 3, 5, 6]])
    if metric not in ("3d", "bev"):
        raise ValueError("metric must be 'bev', '3d', or 'area'")
    bev, iou_3d = kitti_box_overlaps(boxes, query_boxes)
    return bev if metric == "bev" else iou_3d
