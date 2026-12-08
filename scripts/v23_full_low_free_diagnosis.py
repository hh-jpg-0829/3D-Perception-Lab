"""Dissect low Free coverage on the fixed current scans without updating model inputs."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from perception_lab.world_model.mini_geometry import GRID, RAY_STRIDE, SELF_RANGE_M, Z_EDGES, clearance_free, rigid
from perception_lab.world_model.wm21_observation import _geometry, _reference_rays, load_traversal


def segment_intersections(endpoints, origin, low, high):
    """Identify segments with positive length inside a half-open axis-aligned box."""
    directions = endpoints - origin
    entry = np.zeros(len(endpoints))
    exit_ = np.ones(len(endpoints))
    valid = np.any(directions != 0, axis=1)
    for i in range(3):
        moving = directions[:, i] != 0
        valid &= moving | ((origin[i] >= low[i]) & (origin[i] < high[i]))
        a = (low[i] - origin[i]) / directions[moving,i]
        b = (high[i] - origin[i]) / directions[moving,i]
        entry[moving] = np.maximum(entry[moving], np.minimum(a, b))
        exit_[moving] = np.minimum(exit_[moving], np.maximum(a, b))
    return valid & (exit_ > entry)


def trace_native(kernel, rays, origin, edges, hit):
    seen = np.zeros_like(hit)
    kernel(rays, len(rays), origin, GRID.x[0], GRID.y[0], GRID.resolution, *GRID.shape,
           np.ascontiguousarray(edges), len(edges)-1, hit, seen)
    return seen


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root","manifest","kernel","provisional","output"):
        cli.add_argument("--"+key, type=Path, required=True)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    snapshot = json.loads(args.provisional.read_bytes())
    wanted = set(snapshot["current_observations"])
    if len(wanted) != 40:
        raise ValueError("Need all forty preliminary measurements")
    sensors = {}
    with (args.manifest/"sensors.jsonl").open() as stream:
        for line in stream:
            r = json.loads(line)
            if r["token"] in wanted:
                sensors[r["token"]] = r
    meta = args.root/"v1.0-trainval"
    extrinsics = {r["token"]:rigid(r) for r in json.loads((meta/"calibrated_sensor.json").read_bytes())}
    used_poses = {r["ego_pose_token"] for r in sensors.values()}
    poses = {r["token"]:rigid(r) for r in json.loads((meta/"ego_pose.json").read_bytes()) if r["token"] in used_poses}
    kernel = load_traversal(args.kernel)
    ix, iy = np.indices(GRID.shape)
    radius = np.hypot(GRID.x[0]+(ix+.5)*GRID.resolution, GRID.y[0]+(iy+.5)*GRID.resolution)
    bands = {"0_10":(radius<10), "10_20":(radius>=10)&(radius<20), "20_40":(radius>=20)&(radius<40)}
    rows, comparisons = [], []
    for split, seq in snapshot["frozen_order"].items():
        compared = False
        for i, token in enumerate(seq):
            r = sensors[token]
            points = np.fromfile(args.root/r["filename"], dtype="<f4").reshape(-1,5)[:,:4]
            filtered = points[np.linalg.norm(points[:,:3], axis=1) >= SELF_RANGE_M]
            pose = poses[r["ego_pose_token"]]
            sensor_tf = extrinsics[r["calibrated_sensor_token"]]
            tf = np.linalg.solve(pose, pose @ sensor_tf)
            xyz, origin, edges, hit = _geometry(filtered, tf, GRID, Z_EDGES)
            rays = np.ascontiguousarray(xyz[::RAY_STRIDE])
            seen = trace_native(kernel,rays,origin,edges,hit)
            clear_cast = trace_native(kernel,rays,origin,edges,np.zeros_like(hit))
            occupied = hit.any(axis=-1)
            a = clearance_free(occupied, seen.astype(bool), "any_lower_two")
            b = clearance_free(occupied, seen.astype(bool), "both_lower_two")
            no_stop = clearance_free(occupied, clear_cast.astype(bool), "any_lower_two")
            free = a.mean()
            if abs(free - snapshot["current_observations"][token]["free"]) > 1e-7:
                raise RuntimeError("Coverage failed to reproduce")
            if np.any(a & ~no_stop):
                raise RuntimeError("First-hit ray termination unexpectedly created visible cells")
            intersect = segment_intersections(rays,origin,[GRID.x[0],GRID.y[0],edges[0]],
                                                [GRID.x[1],GRID.y[1],edges[2]])
            row = dict(split=split, index=i, scene=r["scene"], token=token, timestamp_us=r["timestamp"],
                       raw_returns=len(points), after_self_filter=len(filtered), stride=RAY_STRIDE,
                       rays=len(rays), rays_cross_clearance_box=int(intersect.sum()),
                       occupied_fraction=float(occupied.mean()), free_A=float(free), free_B=float(b.mean()),
                       unknown_fraction=float((~(occupied|a)).mean()),
                       low_free=bool(free<=.15), no_hit_stop_A=float(no_stop.mean()),
                       ray_occlusion_delta=float((no_stop & ~a).mean()),
                       seen_voxels=int(seen.sum()), nonempty_columns=int(occupied.sum()),
                       sensor_z_m=float(origin[2]), sensor_horizontal_offset_m=float(np.linalg.norm(origin[:2])),
                       max_self_transform_error=float(np.max(np.abs(tf-sensor_tf))))
            for band, domain in bands.items():
                row["cells_"+band] = int(domain.sum())
                for k, arr in (("free",a),("occ",occupied),("unknown",~(occupied|a))):
                    row[k+"_"+band] = float(arr[domain].mean())
            h = snapshot["current_observations"]
            row["previous_free_A"] = h[seq[i-1]]["free"] if i and h[seq[i-1]]["scene"]==r["scene"] else None
            row["next_free_A"] = h[seq[i+1]]["free"] if i+1<len(seq) and h[seq[i+1]]["scene"]==r["scene"] else None
            rows.append(row)
            if not compared and row["low_free"]:
                reference = _reference_rays(rays,origin,edges,hit,GRID)
                ref_a = clearance_free(occupied,reference.astype(bool),"any_lower_two")
                ref_b = clearance_free(occupied,reference.astype(bool),"both_lower_two")
                comparisons.append(dict(split=split, scene=r["scene"], index=i, token=token, rays=len(rays),
                    different_3d_voxels=int((reference!=seen).sum()),
                    different_free_A_cells=int((ref_a!=a).sum()), different_free_B_cells=int((ref_b!=b).sum())))
                compared=True
    with (args.output/"per_anchor.csv").open("x", newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (args.output/"native_reference.json").write_text(json.dumps(comparisons,indent=2)+"\n")
    print(json.dumps(dict(rows=len(rows),low=sum(r["low_free"] for r in rows),comparisons=comparisons)))


if __name__=="__main__":
    main()
