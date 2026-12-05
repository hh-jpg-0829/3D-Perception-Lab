"""Replay the pinned IP-Basic implementation in an existing OpenCV environment."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import cv2
import numpy as np
import scipy

from perception_lab.pointcloud.kitti import load_kitti_bin
from perception_lab.robustness.v4_pairs import corrupt_scan
from perception_lab.robustness.v4_recovery import (
    DEFAULT_CONFIG, UPSTREAM_METHOD, _ipbasic_scipy, geometry_metrics, lineage_metrics, recover_scan,
)
from perception_lab.robustness._vendor.ip_basic import depth_map_utils


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def core_agreement():
    rng = np.random.default_rng(419)
    y, x = np.indices((64, 192))
    smooth = (12 + 0.013 * x + 0.018 * y).astype(np.float32)
    sharp = np.where(x > 120, 31.7, smooth).astype(np.float32)
    results = []
    for label, image in [("smooth_sparse", smooth), ("step_edge_sparse", sharp)]:
        image[rng.random(image.shape) < 0.75] = 0
        image[12:34, 54:87] = 0
        reference = depth_map_utils.fill_in_fast(image.copy(), max_depth=100.0,
                                                 extrapolate=False, blur_type="gaussian")
        project = _ipbasic_scipy(image, 100.0)
        error = np.abs(reference - project)
        record = dict(case=label, pixels=image.size, positive_input=int(np.count_nonzero(image)),
                      max_abs_m=float(error.max()), mean_abs_m=float(error.mean()),
                      disagreement_over_0_1mm=int(np.count_nonzero(error > 0.0001)))
        results.append(record)
        if record["disagreement_over_0_1mm"]:
            raise RuntimeError(f"IP-Basic core differs by > 0.1 mm: {record}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "generated").mkdir()
    comparison = core_agreement()
    params = json.loads(args.protocol.read_text(encoding="utf8"))
    freeze = dict(pinned_commit="b6e6ce9c64e1fee63c2535f9999503cfe7e68066", protocol=params,
                  core_sha256=digest(depth_map_utils.__file__), config=asdict(DEFAULT_CONFIG),
                  python=sys.version, executable=sys.executable, platform=platform.platform(),
                  cv2=cv2.__version__, scipy=scipy.__version__, numpy=np.__version__,
                  core_comparison=comparison, method=UPSTREAM_METHOD,
                  command=sys.argv, reference="paired pre-corruption KITTI observation")
    if freeze["core_sha256"] != "3d3c1f17e0bb6f9ecb82ec8591867029b6daf7208c0c70d279e1706ae2c39430":
        raise RuntimeError("vendored source hash mismatch")
    (args.out / "freeze.json").write_text(json.dumps(freeze, ensure_ascii=False, indent=2), encoding="utf8")
    results = []
    with (args.out / "per_frame.csv").open("x", newline="", encoding="utf8") as stream:
        for seq, frames in params["frames"].items():
            for frame in frames:
                path = args.data / "sequences" / seq / "velodyne" / f"{frame:06d}.bin"
                measured = load_kitti_bin(path)
                scan_hash = digest(path)
                for condition in params["conditions"]:
                    seed = params["seed_base"] + int(seq) * 100_000 + frame
                    pair = corrupt_scan(measured, condition, seed=seed)
                    start = perf_counter()
                    estimate = recover_scan(pair.points, UPSTREAM_METHOD)
                    elapsed_ms = (perf_counter() - start) * 1e3
                    key = f"{seq}_{frame:06d}_{condition}.npz"
                    audit = lineage_metrics(pair.source_index, estimate)
                    scores = geometry_metrics(measured, estimate.points, tolerance=params["metric_tolerance_m"],
                                              bev_cell=params["bev_cell_m"])
                    generated = estimate.input_index < 0
                    np.savez_compressed(args.out / "generated" / key, xyzi=estimate.points[generated],
                                        added_indices=np.flatnonzero(generated), observed_source=pair.source_index,
                                        deleted_indices=pair.deleted_indices, injected_indices=pair.added_indices,
                                        changed_indices=pair.changed_indices)
                    record = dict(sequence=seq, frame=f"{frame:06d}", condition=condition, method=UPSTREAM_METHOD,
                                  seed=seed, scan_sha256=scan_hash, status="ok", elapsed_ms=elapsed_ms,
                                  points_archive=f"generated/{key}", **scores, **audit)
                    if not results:
                        writer = csv.DictWriter(stream, fieldnames=list(record))
                        writer.writeheader()
                    writer.writerow(record)
                    stream.flush()
                    results.append(record)
                print(f"{seq}/{frame:06d}: {len(results)} observations", flush=True)
    summary = []
    keys = ("chamfer_m", "precision", "recall", "f_score", "bev_iou", "recovered_added", "elapsed_ms")
    for condition in params["conditions"]:
        subset = [v for v in results if v["condition"] == condition]
        row = dict(condition=condition, frames=len(subset))
        for key in keys:
            values = np.array([v[key] for v in subset])
            for name, value in (("mean", np.mean(values)), ("median", np.median(values)), ("p95", np.quantile(values, 0.95))):
                row[f"{key}_{name}"] = float(value)
        summary.append(row)
    with (args.out / "by_condition.csv").open("x", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f"Completed {len(results)} upstream-core observations")


if __name__ == "__main__":
    main()
