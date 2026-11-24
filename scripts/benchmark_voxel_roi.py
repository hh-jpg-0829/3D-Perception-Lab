"""Compare centroid-only voxel implementations on complete KITTI ROIs, before ground removal."""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns

import numpy as np
import yaml

from perception_lab.evaluation.ground_metrics import distribution
from perception_lab.pointcloud import crop_roi, load_kitti_bin
from perception_lab.pointcloud.processing import voxel_downsample, voxel_downsample_reference


PROJECT = Path(__file__).resolve().parents[1]
METHODS = {"reference": voxel_downsample_reference, "accelerated": voxel_downsample}


def compare_frame(roi, size, order):
    outputs, result = {}, {}
    for name in order:
        start = perf_counter_ns()
        arr = METHODS[name](roi, size)
        result[f"{name}_ms"] = (perf_counter_ns() - start) / 1e6
        outputs[name] = arr
    old, new = outputs["reference"], outputs["accelerated"]
    result.update(reference_voxels=len(old), accelerated_voxels=len(new),
                  shape_equal=old.shape == new.shape, dtype_equal=old.dtype == new.dtype)
    if old.shape == new.shape:
        delta = np.abs(old.astype(np.float64) - new.astype(np.float64))
        for i, name in enumerate(("x_m", "y_m", "z_m", "intensity")):
            result[f"max_error_{name}"] = float(delta[:, i].max(initial=0))
        result["different_elements"] = int(np.count_nonzero(old != new))
    result["exactly_equal"] = bool(result["dtype_equal"] and np.array_equal(old, new))
    result["speedup"] = result["reference_ms"] / result["accelerated_ms"] if result["accelerated_ms"] else None
    return result


def run(data_root, scope_file, config_file, output):
    scope = json.loads(scope_file.read_bytes())
    with config_file.open(encoding="utf-8") as stream:
        settings = yaml.safe_load(stream)
    size = settings["voxel"]["voxel_size"]
    if size != .20:
        raise ValueError("This paired comparison uses the frozen 0.20 m voxel size.")
    if not data_root.is_dir():
        raise ValueError("Data root unavailable")
    output.mkdir(parents=True, exist_ok=False)
    hashes = {str(p.resolve()):sha256(p.read_bytes()).hexdigest() for p in
              (config_file, scope_file, Path(__file__), PROJECT/"src/perception_lab/pointcloud/processing.py",
               PROJECT/"src/perception_lab/pointcloud/kitti.py")}
    rows, warmed = [], False
    fields = ["sequence", "frame", "status", "error", "first_method", "raw_points", "roi_points",
              "reference_ms", "accelerated_ms", "speedup", "reference_voxels", "accelerated_voxels",
              "shape_equal", "dtype_equal", "different_elements", "max_error_x_m", "max_error_y_m",
              "max_error_z_m", "max_error_intensity", "exactly_equal"]
    for seq, setting in scope["sequences"].items():
        for frame in range(setting["scans"][0], setting["scans"][1] + 1):
            row = dict(sequence=seq, frame=f"{frame:06d}", status="ok", error="")
            path = data_root / scope["dataset_layout"]["scan"].format(sequence=seq, frame=frame)
            try:
                raw = load_kitti_bin(path)
                roi = crop_roi(raw, **settings["roi"])
            except (OSError, ValueError) as error:
                rows.append(row | dict(status="input_issue", error=str(error)))
                continue
            roi.setflags(write=False)
            row.update(raw_points=len(raw), roi_points=len(roi))
            # Alternate A/B vs B/A across both drives. The same array feeds both functions.
            order = tuple(METHODS) if len(rows) % 2 == 0 else tuple(reversed(METHODS))
            row["first_method"] = order[0]
            try:
                if not warmed:
                    for function in METHODS.values():
                        function(roi, size)
                    warmed = True
                row.update(compare_frame(roi, size, order))
            except (ValueError, ArithmeticError, RuntimeError) as error:
                row.update(status="voxel_failed", error=str(error))
            rows.append(row)
            if len(rows) % 50 == 0:
                print(f"{len(rows)} frames processed", flush=True)
    with (output/"per_frame.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    stats = []
    for seq in [*scope["sequences"], "all"]:
        local = [r for r in rows if seq == "all" or r["sequence"] == seq]
        ok = [r for r in local if r["status"] == "ok"]
        failed = sum(r["status"] == "voxel_failed" for r in local)
        head = dict(sequence=seq, requested=len(local), attempted=len(ok)+failed, succeeded=len(ok),
                    input_issues=len(local)-len(ok)-failed, failed=failed if ok or failed else None,
                    unequal_frames=sum(not r["exactly_equal"] for r in ok) if ok else None)
        metrics = ("reference_ms", "accelerated_ms", "speedup", "roi_points", "reference_voxels",
                   "accelerated_voxels", "different_elements", "max_error_x_m", "max_error_y_m",
                   "max_error_z_m", "max_error_intensity")
        for metric in metrics:
            values = [r[metric] for r in ok if r.get(metric) is not None]
            stats.append(head | dict(metric=metric, **distribution(values), maximum=max(values,default=None)))
    with (output/"summary.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=stats[0])
        writer.writeheader()
        writer.writerows(stats)
    complete = bool(rows) and all(r["status"]=="ok" and r["exactly_equal"] for r in rows)
    meta = dict(finished_utc=datetime.now(timezone.utc).isoformat(), dataset=str(data_root.resolve()),
                scope=scope["sequences"], roi=settings["roi"], voxel_size_m=size,
                warmup="Each method once on first readable ROI, excluded; same frame also measured in main series.",
                timing="Only the public centroid-only function call. No I/O, cropping, inverse labels or validation comparisons.",
                order="Alternating first method by frame position in manifest.", complete=complete,
                tested_source_sha256=hashes, git_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=PROJECT,text=True).strip(),
                numpy=np.__version__, cpu=platform.processor(), python=sys.version, command=[sys.executable,*sys.argv])
    with (output/"run_meta.json").open("x", encoding="utf-8") as stream:
        json.dump(meta,stream,ensure_ascii=False,indent=2,allow_nan=False)
    print(f"Checked {len(rows)} frame records; all complete and exact: {complete}",flush=True)
    return complete


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--scope", type=Path, default=PROJECT/"configs/v2_dataset_scope.json")
    parser.add_argument("--config", type=Path, default=PROJECT/"configs/perception_kitti.yaml")
    args = parser.parse_args()
    sys.exit(0 if run(args.data_root,args.scope,args.config,args.output_dir) else 2)
