"""Profile the frozen T3 radar path and test a gated-only CPU association candidate."""

import argparse
from collections import defaultdict
import csv
from dataclasses import fields, is_dataclass
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "src")]

from scripts import v5_paired_inputs as v5
from scripts.v23_full_motion_prior import build_motion_prior
from scripts.v23_full_recovery_eval import candidate_observations, read_radar
from perception_lab.world_model.full_motion_prior import MotionPriorInterface
from perception_lab.world_model.full_recovery import HistoricalSweep
from perception_lab.world_model.full_training_data import FullDataset
from perception_lab.world_model.mini_geometry import cells, local_points, rigid


def gated_associations(xyz_ego, scan, radar, ref):
    """Retain the frozen V5 gated arm and omit its unused ungated control."""
    raw = np.asarray(radar.points, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != 18:
        raise ValueError("Expected N×18 native RADAR_FRONT columns")
    ids = np.arange(len(raw), dtype=np.int64) if radar.row_ids is None else np.asarray(radar.row_ids)
    if (ids.shape != (len(raw),) or ids.dtype.kind not in "iu" or np.any(ids < 0)
            or len(np.unique(ids)) != len(ids)):
        raise ValueError("Invalid original radar row IDs")

    world_from_radar = v5.rigid(radar.global_from_ego) @ v5.rigid(radar.ego_from_radar)
    hist_from_radar = np.linalg.solve(scan.global_from_ego, world_from_radar)
    anchor_from_radar = np.linalg.solve(ref.global_from_ego, world_from_radar)
    valid = (np.isfinite(raw[:, [0, 1, 2, 8, 9]]).all(axis=1)
             & (raw[:, 14] == 0) & (raw[:, 11] == 3))
    xy = np.zeros((len(raw), 2))
    velocity = np.zeros_like(xy)
    xy[valid] = v5.transform(raw[valid, :3], hist_from_radar)[:, :2]
    velocity[valid] = raw[valid, 8:10] @ anchor_from_radar[:2, :2].T
    speed = np.zeros(len(raw))
    speed[valid] = np.linalg.norm(raw[valid, 8:10], axis=1)
    dynamic = valid & np.isin(raw[:, 3], [0, 2, 6]) & (speed >= .5) & (speed <= 40.)
    matched = v5.nearest(xyz_ego[:, :2], xy, dynamic, ids)
    matched[xyz_ego[:, 2] < .25] = -1
    return ids, velocity, matched, None


def measure(stats, name, function, *args, **kwargs):
    if stats is None:
        return function(*args, **kwargs)
    started = perf_counter()
    value = function(*args, **kwargs)
    stats[name] += perf_counter() - started
    return value


def historical_geometry(data, token, scene):
    row = data.sensors[token]
    return v5.LidarScan(token, scene, row["timestamp"], None,
                        rigid(data.poses[row["ego_pose_token"]]),
                        data.extrinsics[row["calibrated_sensor_token"]])


def build_probe_history(data, window, associate, *, stages=None):
    """Keep the same T3 full-BEV rows and transforms, with independent profiling hooks."""
    anchor = window["anchor"]
    reference = v5.LidarScan(anchor, window["scene"], window["anchor_us"], None,
                            rigid(data.poses[data.sensors[anchor]["ego_pose_token"]]), None)
    history = []
    for h in reversed(window["history"][:-1]):
        token, radar_token = h["lidar"], h["radar"]
        hist = measure(stages, "ego_pose_and_extrinsics", historical_geometry, data, token, window["scene"])
        if hist.timestamp_us >= window["anchor_us"]:
            raise ValueError("Noncausal input")
        meta = data.sensors[radar_token]
        if meta["timestamp"] > hist.timestamp_us:
            raise ValueError("Noncausal radar")
        raw, points = measure(stages, "lidar_read", data.raw_points, token), measure(
            stages, "radar_pcd_read_and_parse", read_radar, data.root / meta["filename"]
        )
        radar_pose = measure(stages, "ego_pose_and_extrinsics", rigid, data.poses[meta["ego_pose_token"]])
        radar = v5.RadarScan(radar_token, window["scene"], meta["timestamp"], meta["timestamp"],
                             points, radar_pose, data.extrinsics[meta["calibrated_sensor_token"]])
        xyzi = raw.copy()
        transform = measure(stages, "ego_pose_and_extrinsics", data.transform, token, anchor)
        xyzi[:, :3] = measure(stages, "xyz_transform", local_points, raw[:, :3], transform)
        rows, _ = measure(stages, "bev_index", cells, xyzi[:, :3])
        historical_xyz = measure(stages, "xyz_transform", local_points, raw[rows, :3], hist.ego_from_lidar)
        ids, velocity, match, _ = measure(stages, "all_association", associate, historical_xyz, hist, radar, reference)
        matched = np.full(len(raw), -1, dtype=np.int64)
        moved = np.zeros((len(raw), 2), dtype=np.float64)
        distances = np.full(len(raw), np.nan, dtype=np.float64)
        valid = match >= 0
        matched[rows[valid]] = ids[match[valid]]
        moved[rows[valid]] = velocity[match[valid]]
        if valid.any():
            started = perf_counter()
            historical_from_radar = np.linalg.solve(hist.global_from_ego,
                                                     radar.global_from_ego @ radar.ego_from_radar)
            radar_xyz = local_points(radar.points[match[valid], :3], historical_from_radar)
            distances[rows[valid]] = np.linalg.norm(historical_xyz[valid, :2] - radar_xyz[:, :2], axis=1)
            if stages is not None:
                stages["distance_recompute"] += perf_counter() - started
        history.append(HistoricalSweep(token, hist.timestamp_us, xyzi, radar_token, matched, moved,
                                       radar.timestamp_us, distances))
    return history


def reference(data, row):
    return candidate_observations(data, row, full_bev=True)


def gated_candidate(data, row):
    return build_probe_history(data, row, gated_associations)


def assert_exact(left, right):
    """Compare arrays including yaw/pose results, thresholds, dtypes and NaN bit patterns."""
    if isinstance(left, np.ndarray):
        if left.dtype != right.dtype or left.shape != right.shape or left.tobytes() != right.tobytes():
            raise ValueError("Radar optimization changed an output array")
    elif is_dataclass(left):
        for field in fields(left):
            assert_exact(getattr(left, field.name), getattr(right, field.name))
    elif isinstance(left, dict):
        if left.keys() != right.keys():
            raise ValueError("Radar optimization changed output fields")
        for key in left:
            assert_exact(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        for a, b in zip(left, right, strict=True):
            assert_exact(a, b)
    elif left != right:
        raise ValueError(f"Radar optimization changed lineage or time: {left!r}, {right!r}")


def stage_profile(data, row, associate):
    measurements = defaultdict(float)
    calls = []
    nearest = v5.nearest

    def label_nearest(*args):
        index = len(calls)
        key = "nearest_gated" if associate is gated_associations or index % 2 == 0 else "nearest_ungated"
        calls.append(key)
        return measure(measurements, key, nearest, *args)

    # Module interception is confined to this isolated benchmark call.
    with patch.object(v5, "nearest", label_nearest):
        sweeps = build_probe_history(data, row, associate, stages=measurements)
        prior = measure(measurements, "motion_prior_masks_doppler_and_bev",
                        MotionPriorInterface(), sweeps, row["anchor_us"])
    return sweeps, prior, measurements


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def choose_windows(data, limit):
    train_scenes = set(json.loads((REPO / "configs/v23_full_scene_split.json").read_bytes())["train"])
    selected = defaultdict(list)
    for row in data.rows:
        if row["scene"] in train_scenes:
            selected[row["scene"]].append(row)
    if not selected:
        raise ValueError("No permitted training windows")
    ordered = [sorted(rows, key=lambda row: sha256(row["anchor"].encode()).digest())
               for _, rows in sorted(selected.items())]
    result = [rows[i] for i in range(max(map(len, ordered))) for rows in ordered if i < len(rows)]
    return result[:limit]


def run(args):
    if args.limit < 1 or args.repeats < 1:
        raise ValueError("Positive experiment limits are required")
    manifest = json.loads((args.manifest / "audit.json").read_bytes())
    split = {"v1.0-mini": "mini_smoke", "v1.0-trainval": "train"}[manifest["dataset"]]
    data = FullDataset(args.root, args.manifest, split, None, "M7", 0)
    selected = choose_windows(data, args.limit)
    args.output.mkdir(parents=True, exist_ok=False)
    roster = [dict(scene=row["scene"], anchor=row["anchor"]) for row in selected]
    identity = dict(
        dataset=manifest["dataset"], split=split, roster=roster, repeats=args.repeats,
        manifest={name: sha(args.manifest / name) for name in
                  ("inputs.jsonl", "targets.jsonl", "sensors.jsonl", "audit.json", "split.json")},
        sources={p.name: sha(p) for p in [Path(__file__), Path(v5.__file__),
                                         Path(sys.modules[candidate_observations.__module__].__file__),
                                         Path(sys.modules[MotionPriorInterface.__module__].__file__)]},
        numpy=np.__version__, python=platform.python_version(), machine=platform.platform(),
        thread_env={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        population="CPU engineering benchmark on official train scene membership only",
    )
    (args.output / "protocol.json").write_text(json.dumps(identity, indent=2), encoding="utf8")
    results, breakdown = [], []
    paths = dict(baseline=reference, gated_only=gated_candidate)
    prior = MotionPriorInterface()
    for row_number, row in enumerate(selected):
        a = reference(data, row)
        b = gated_candidate(data, row)
        assert_exact(a, b)
        for mode in ("gated", "zero", "shuffle"):
            frozen = build_motion_prior(data, row, mode=mode, seed=args.seed)
            candidate = prior(b, row["anchor_us"], mode=mode, seed=args.seed)
            assert_exact(frozen, candidate)
            assert_exact(frozen.for_transformer(), candidate.for_transformer())
        for method, assoc in (("baseline", v5.associations), ("gated_only", gated_associations)):
            sweeps, _, profile = stage_profile(data, row, assoc)
            assert_exact(a, sweeps)
            breakdown.extend(dict(**roster[row_number], method=method, stage=key, duration_ms=value * 1000)
                             for key, value in profile.items())

        selected_rows = sum(len(cells(s.xyzi[:, :3])[0]) for s in a)
        accepted = sum(int((s.radar_row >= 0).sum()) for s in a)
        for repeat in range(args.repeats):
            names = tuple(paths)
            if (repeat + row_number) % 2:
                names = names[::-1]
            for method in names:
                start = perf_counter()
                sweeps = paths[method](data, row)
                geometry_end = perf_counter()
                actual = prior(sweeps, row["anchor_us"], mode="gated", seed=args.seed)
                features = actual.for_transformer()
                finished = perf_counter()
                if not features["motion_prior"].size:
                    raise RuntimeError("Invalid empty T3 motion feature")
                results.append(dict(
                    **roster[row_number], repeat=repeat, method=method, selected_lidar_rows=selected_rows,
                    accepted_rows=accepted, candidates_ms=(geometry_end - start) * 1000,
                    motion_prior_ms=(finished - geometry_end) * 1000, end_to_end_ms=(finished - start) * 1000,
                ))
        print(f"{row_number + 1}/{len(selected)} {row['scene']}: {accepted} matched rows, exact arrays", flush=True)
    write_csv(args.output / "radar_kernel_benchmark.csv", results)
    write_csv(args.output / "radar_stage_profile.csv", breakdown)
    table = defaultdict(dict)
    for method in paths:
        for field in ("candidates_ms", "motion_prior_ms", "end_to_end_ms"):
            values = [r[field] for r in results if r["method"] == method]
            table[method][field] = dict(p50=float(np.median(values)), p95=float(np.percentile(values, 95)))
    for field in table["baseline"]:
        table["speedup_p50"][field] = table["baseline"][field]["p50"] / table["gated_only"][field]["p50"]
    table["exact_windows"] = len(selected)
    table["rows"] = len(results)
    table["stages_profile_ms"] = {
        method: {stage: float(np.median([r["duration_ms"] for r in breakdown
                                        if r["method"] == method and r["stage"] == stage]))
                 for stage in sorted({r["stage"] for r in breakdown if r["method"] == method})}
        for method in paths
    }
    (args.output / "summary.json").write_text(json.dumps(table, indent=2), encoding="utf8")
    print(json.dumps(table, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "manifest", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261207)
    run(parser.parse_args())
