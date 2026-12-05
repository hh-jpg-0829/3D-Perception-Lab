"""Seeded property checks with an independent float64 vertical-slice integral."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from perception_lab.evaluation.rotated_iou import kitti_box_overlaps


def slice_reference(a, b):
    """Exact piecewise-linear integration by vertical slices, independent of clipping."""
    origin_x, origin_z = a[0], a[2]
    def edges(box):
        x, _, z, length, _, width, yaw = box
        x, z = x - origin_x, z - origin_z
        c, s = math.cos(yaw), math.sin(yaw)
        vertices = [(x + c*u + s*v, z - s*u + c*v)
                    for u, v in ((-length/2, -width/2), (length/2, -width/2),
                                 (length/2, width/2), (-length/2, width/2))]
        return list(zip(vertices, vertices[1:] + vertices[:1]))

    left, right = edges(a), edges(b)
    knots = {p[0] for p, _ in left + right}
    # The upper/lower piecewise-affine envelopes can only switch at a
    # vertex or a crossing. Subdivide at all pairwise boundary crossings.
    for (ax, az), (bx, bz) in left:
        for (cx, cz), (dx, dz) in right:
            ux, uz, vx, vz = bx-ax, bz-az, dx-cx, dz-cz
            det = ux*vz - uz*vx
            if det:
                t = ((cx-ax)*vz - (cz-az)*vx) / det
                u = ((cx-ax)*uz - (cz-az)*ux) / det
                if 0.0 < t < 1.0 and 0.0 < u < 1.0:
                    knots.add(ax + t*ux)

    def span(lines, x):
        heights = [z + (zz-z)*((x-xx)/(xxx-xx))
                   for (xx,z),(xxx,zz) in lines if min(xx,xxx) < x < max(xx,xxx)]
        return (min(heights), max(heights)) if heights else (0., 0.)

    knots = sorted(knots)
    slabs = []
    for x1, x2 in zip(knots, knots[1:]):
        mid = x1 + (x2-x1)*0.5
        lo1, hi1 = span(left, mid)
        lo2, hi2 = span(right, mid)
        slabs.append((x2-x1)*max(0., min(hi1,hi2)-max(lo1,lo2)))
    area = math.fsum(slabs)
    aa, ab = a[3]*a[5], b[3]*b[5]
    height = max(0., min(a[1], b[1]) - max(a[1]-a[4], b[1]-b[4]))
    volume = area * height
    return np.array([area/(aa+ab-area), volume/(aa*a[4]+ab*b[4]-volume)])


def rigid(box, angle, shift):
    x, _, z = box[:3]
    c, s = math.cos(angle), math.sin(angle)
    out = box.copy()
    out[0], out[2], out[6] = c*x+s*z, -s*x+c*z, box[6]+angle
    out[:3] += shift
    return out


def measure(a, b):
    return np.array([v.item() for v in kitti_box_overlaps(a[None], b[None])])


def property_rows(count=1024, seed=20261201):
    rng = np.random.default_rng(seed)
    for i in range(count):
        scale = 10 ** rng.uniform(-2, 2)
        a = np.r_[rng.normal(size=3)*scale, rng.uniform(0.5, 5, 3)*scale, rng.uniform(-9,9)]
        b = a.copy()
        b[:3] += rng.normal(size=3)*scale*(4 if i % 5 == 0 else .65)
        b[3:6] *= rng.uniform(.4, 2.4, 3)
        b[6] += rng.uniform(-1,1)*(1e-9 if i % 7 == 0 else 3.14)
        shift = rng.uniform(-1e4, 1e4, 3)*scale
        angle = rng.uniform(-math.pi, math.pi)
        k = measure(a, b)
        sym = measure(b, a)
        trans = measure(rigid(a, 0, shift), rigid(b, 0, shift))
        rot = measure(rigid(a, angle, 0.), rigid(b, angle, 0.))
        ref = slice_reference(a, b)
        row = dict(case=i, seed=seed, a=json.dumps(a.tolist()), b=json.dumps(b.tolist()),
                   translation=json.dumps(shift.tolist()), rotation_rad=angle,
                   bev=k[0], iou_3d=k[1], reference_bev=ref[0], reference_3d=ref[1],
                   symmetry_error=max(abs(k - sym)), translation_error=max(abs(k - trans)),
                   rotation_error=max(abs(k - rot)), reference_error=max(abs(k - ref)))
        if not (np.all((k >= 0) & (k <= 1)) and max(row[n] for n in
                ("symmetry_error","translation_error","rotation_error","reference_error")) <= 1e-10):
            raise AssertionError(row)
        yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--count", type=int, default=1024)
    args = p.parse_args()
    if args.count < 1000:
        p.error("the property experiment requires at least 1000 box pairs")
    rows = list(property_rows(args.count, args.seed))
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out/"property_pairs.csv").open("x", newline="", encoding="utf8") as f:
        table = csv.DictWriter(f, fieldnames=rows[0])
        table.writeheader()
        table.writerows(rows)
    stats = dict(pairs=len(rows), seed=args.seed, nonzero_3d=sum(row["iou_3d"]>0 for row in rows),
                 zero_3d=sum(row["iou_3d"]==0 for row in rows), tolerance=1e-10)
    stats.update({k:float(max(r[k] for r in rows)) for k in rows[0] if k.endswith("_error")})
    stats["nonzero_3d"], stats["zero_3d"] = int(stats["nonzero_3d"]), int(stats["zero_3d"])
    with (args.out/"summary.json").open("x", encoding="utf8") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
