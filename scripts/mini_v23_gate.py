"""Check V2.3 obstacle supervision on real development scans before GPU training."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from perception_lab.world_model.mini_data import FUTURE, MiniData
from perception_lab.world_model.mini_geometry import (
    FREE_RULE, GRID, RAY_STRIDE, RECOVERY_Z, SELF_RANGE_M, Z_EDGES, clearance_free, lidar_features,
)
from perception_lab.world_model.wm21_observation import load_traversal

RULES = ("any_lower_two", "both_lower_two")
OFFSETS = (0, *FUTURE)


def synthetic_shadow(kernel):
    """A low road return behind a car must not carve a hole through the car."""
    pose = np.eye(4)
    pose[:3, 3] = [.94, .125, 1.84]
    # Sensor-frame coordinates. The self echo and road endpoint bracket the car.
    base = np.array([[.02, 0., 0., 1.], [12., 0., -1.84, 1.]])
    car = np.array([[5.1, 0., z - 1.84, 1.] for z in (.65, 1.4, 2.1)])
    clear, _ = lidar_features(base, pose, 1, kernel)
    blocked, free_voxels = lidar_features(np.concatenate([base, car]), pose, 1, kernel)
    y = int((pose[1, 3] - GRID.y[0]) / GRID.resolution)
    x = int((5.1 + pose[0, 3]) / GRID.resolution)
    shadow = slice(x + 1, x + 16)
    checks = dict(self_and_road_not_obstacles=not bool(clear[0].any()),
                  road_ray_provides_clearance=bool(clear[1, shadow, y].any()),
                  car_hit=bool(blocked[0, x, y]),
                  car_front_visible=bool(blocked[1, :x, y].any()),
                  behind_car_unknown=bool(blocked[2, shadow, y].all()),
                  no_3d_traversal_behind_car=not bool(free_voxels[shadow, y].any()))
    return checks


def counts(occ, free, domain=None):
    if domain is not None:
        occ, free = occ[..., domain], free[..., domain]
    o, f, n = int(occ.sum()), int(free.sum()), occ.size
    return dict(total=n, occupied=o, free=f, unknown=n-o-f,
                occupied_fraction=o/n, free_fraction=f/n, unknown_fraction=(n-o-f)/n,
                all_occupied_known_iou=o/(o+f) if o+f else None)


def audit_twenty(data, scene, cache_dir, split):
    anchors = data.windows(scene)[:20]
    if len(anchors) != 20:
        raise ValueError("Twenty complete windows per development partition required")
    occ, seen = [], []
    for i in anchors:
        hits, voxels = [], []
        for d in OFFSETS:
            feature = data.lidar_frame(scene, i+d, i)
            voxel = data.free_voxels(scene, i+d, i)
            hit = feature[0].astype(bool)
            free = clearance_free(hit, voxel)
            np.testing.assert_array_equal(feature[1], free)
            np.testing.assert_array_equal(feature[2], ~(hit | free))
            hits.append(hit)
            voxels.append(voxel)
        occ.append(hits)
        seen.append(voxels)
    cache = cache_dir / f"{split}_{scene}.npz"
    with cache.open("xb") as f:
        np.savez_compressed(f, anchors=anchors, offsets=OFFSETS, occupied=occ, traversed=seen)
    # Compute incidence counts from the persisted supervision, not displayed example images.
    with np.load(cache, allow_pickle=False) as f:
        occ, seen = f["occupied"], f["traversed"]
    xx = GRID.x[0] + (np.arange(GRID.shape[0])+.5)*GRID.resolution
    yy = GRID.y[0] + (np.arange(GRID.shape[1])+.5)*GRID.resolution
    radius = np.hypot(xx[:, None], yy[None, :])
    rules = {}
    for rule in RULES:
        free = np.stack([[clearance_free(h, v, rule) for h, v in zip(hits, layers, strict=True)]
                         for hits, layers in zip(occ, seen, strict=True)])
        current = free[:, 0]
        per_anchor = current.mean(axis=(1, 2))
        bands = {f"{lo}-{hi}m": counts(occ[:, 0], current, (radius>=lo) & (radius<hi))
                 for lo, hi in ((0, 10), (10, 20), (20, 40))}
        rules[rule] = dict(anchor=counts(occ[:, 0], current),
                           anchor_free_by_distance=bands,
                           anchor_free_fraction_per_frame=per_anchor.tolist(),
                           offsets={str(d): counts(occ[:, j], free[:, j]) for j, d in enumerate(OFFSETS)})
    return dict(scene=scene, anchors=anchors, rules=rules, cache=str(cache), sha256=sha256(cache.read_bytes()).hexdigest())


def full_validation(data, names):
    """Constant-control overlap pooled over the exact validation selection supports."""
    angle_x = GRID.x[0] + (np.arange(GRID.shape[0])+.5)*GRID.resolution
    angle_y = GRID.y[0] + (np.arange(GRID.shape[1])+.5)*GRID.resolution
    angle = np.degrees(np.arctan2(angle_y[None, :], angle_x[:, None]))
    sector = (angle >= -15.) & (angle < 15.)
    sums = np.zeros((len(OFFSETS), 2), np.int64)
    windows = 0
    for scene in names:
        for i in data.windows(scene):
            windows += 1
            for j, d in enumerate(OFFSETS):
                features = data.lidar_frame(scene, i+d, i)[:2]
                support = features[:, sector] if d == 0 else features.reshape(2, -1)
                sums[j] += support.sum(axis=1, dtype=np.int64)
    values = {}
    for d, (o, f) in zip(OFFSETS, sums.tolist(), strict=True):
        if o+f == 0:
            raise ValueError(f"Empty known validation support at offset {d}")
        values[str(d)] = dict(occupied=o, free=f, iou=o/(o+f))
    return dict(windows=windows, by_offset=values, mean=float(np.mean([v["iou"] for v in values.values()])))


def run(args):
    cfg = json.loads(args.config.read_bytes())
    obs = cfg["observation"]
    if (tuple(obs["z_edges"]) != Z_EDGES or obs["ray_stride"] != RAY_STRIDE
            or obs["minimum_sensor_range_m"] != SELF_RANGE_M or obs["free_rule"] != FREE_RULE
            or tuple(cfg["grid"]["z"]) != GRID.z or tuple(cfg["recovery"]["z"]) != RECOVERY_Z):
        raise ValueError("Observation/recovery configuration differs from the production geometry")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    cache_dir = args.output.parent / "observation_gate_cache"
    cache_dir.mkdir()
    kernel = load_traversal(args.kernel)
    shadow = synthetic_shadow(kernel)
    data = MiniData(args.data_root, kernel=kernel)
    partitions = {fold: audit_twenty(data, cfg["split"][fold][0], cache_dir, fold)
                  for fold in ("train", "val")}
    full = full_validation(data, cfg["split"]["val"])
    per_frame = [p for part in partitions.values()
                 for p in part["rules"][FREE_RULE]["anchor_free_fraction_per_frame"]]
    passed = all(shadow.values()) and min(per_frame) > .15 and max(per_frame) < .75 and all(
        record["iou"] < .90 for record in full["by_offset"].values())
    sources = [Path(__file__), *(REPO/"src/perception_lab/world_model"/name for name in
                                  ("mini_geometry.py", "mini_data.py", "wm21_observation.py", "wm21_observation.cpp"))]
    report = dict(gate_passed=bool(passed), free_rule=FREE_RULE, ray_stride=data.ray_stride,
                  definitions="Full grid is 160x160. Radial XY bins measured from anchor ego, cell centres, half-open. "
                              "Free means sampled clearance evidence in at least one lower slab and no obstacle hit. "
                              "Self range is raw 3-D range from each emitting sensor. No sky/no-return rays fabricated.",
                  gates="Every clean current development frame strictly between 15% and 75% free; "
                        "synthetic first-surface shadow stays unknown; full validation constant-occupied IoU <0.90 "
                        "in each of current +/-15 degree sector and three whole-grid future offsets.",
                  partitions=partitions, shadow_checks=shadow, full_validation=full,
                  constant_occupied_validation_known_iou=full["mean"],
                  config_sha256=sha256(args.config.read_bytes()).hexdigest(),
                  sources_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in sources},
                  kernel_sha256=sha256(args.kernel.read_bytes()).hexdigest())
    with args.output.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    for fold, part in partitions.items():
        for rule, values in part["rules"].items():
            anchor = values["anchor"]
            print(f"{fold} {rule}: occ {anchor['occupied_fraction']:.4%}, free {anchor['free_fraction']:.4%}, "
                  f"unknown {anchor['unknown_fraction']:.4%}; radial free",
                  {k: round(100*v["free_fraction"], 3) for k,v in values["anchor_free_by_distance"].items()})
    print("Full validation all-occupied known IoU:", full)
    print("Gate:", passed, args.output)
    return bool(passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--kernel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    sys.exit(0 if run(parser.parse_args()) else 2)
