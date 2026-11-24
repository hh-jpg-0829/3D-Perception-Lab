"""Benchmark the per-frame KITTI CPU pipeline and check voxel equivalence on identical points."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from perception_lab.evaluation.ground_metrics import distribution
from perception_lab.pointcloud import load_kitti_bin
from perception_lab.pointcloud.processing import voxel_downsample_reference
from perception_lab.pointcloud.pipeline import load_pipeline_config, run_pipeline


PROJECT = Path(__file__).resolve().parents[1]
MODULES = ("load", "roi", "ground", "voxel", "dbscan", "aabb")
METRICS = [
    "raw_points", "roi_points", "ground_points", "nonground_points", "voxel_points",
    "voxel_retained_fraction", "clusters", "noise_voxels", "noise_fraction", "aabb_count",
    *(name + "_ms" for name in MODULES), "end_to_end_ms", "reference_voxel_ms",
    "max_centroid_error_m", "max_intensity_error", "reference_to_pipeline_voxel_time_ratio",
]


def write_csv(path, rows, fields):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def geometry_figure(path, seq, frame, result):
    fig = Figure(figsize=(10.5, 5.3), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    points = result.roi
    labels = result.point_labels
    for code, color, label in ((-2, "#c7c9c5", "Ground"), (-1, "#53585d", "DBSCAN noise")):
        xyz = points[labels == code]
        ax.scatter(xyz[:, 0], xyz[:, 1], color=color, s=.45, linewidths=0, label=label)
    clustered = labels >= 0
    if np.any(clustered):
        ax.scatter(points[clustered, 0], points[clustered, 1], c=labels[clustered] % 20,
                   vmin=0, vmax=19, cmap="tab20", s=1.4, linewidths=0, label="Clustered points")
    for box in result.boxes:
        ax.add_patch(Rectangle((box.minimum[0], box.minimum[1]), box.size[0], box.size[1],
                               edgecolor="#34265a", facecolor="none", lw=.9))
    ax.set(title=f"KITTI Odometry {seq}/{frame:06d} | geometric AABB footprints: {len(result.boxes)}",
           xlabel="Velodyne X (m)", ylabel="Velodyne Y (m)", aspect="equal")
    ax.legend(markerscale=5)
    fig.savefig(path, dpi=145)


def compare_voxel(original, actual, size):
    """The speed reference uses the same original non-ground XYZI rows, in the same order."""
    start = perf_counter()
    reference = voxel_downsample_reference(original, size)
    elapsed = (perf_counter() - start) * 1000
    shape_match = reference.shape == actual.shape
    if shape_match:
        # The reference and accelerated methods both sort their voxel keys lexicographically.
        absolute = np.abs(actual.astype(np.float64) - reference.astype(np.float64))
        xyz_error = float(absolute[:, :3].max(initial=0))
        intensity_error = float(absolute[:, 3].max(initial=0))
    else:
        xyz_error = intensity_error = None
    equivalent = shape_match and reference.dtype == actual.dtype and xyz_error == 0 and intensity_error == 0
    return dict(reference_voxel_ms=elapsed, reference_voxels=len(reference), voxel_shape_match=shape_match,
                voxel_dtype_match=reference.dtype == actual.dtype, voxel_equivalent=equivalent,
                max_centroid_error_m=xyz_error, max_intensity_error=intensity_error)


def process_frame(path, config, header):
    start = perf_counter()
    try:
        raw = load_kitti_bin(path)
    except (ValueError, OSError) as error:
        return header | dict(status="input_issue", detail=str(error),
                             elapsed_until_failure_ms=(perf_counter()-start)*1000), None
    loaded = perf_counter()
    try:
        result = run_pipeline(raw, config)
    except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as error:
        return header | dict(status="pipeline_failed", detail=str(error), raw_points=len(raw),
                             load_ms=(loaded-start)*1000, elapsed_until_failure_ms=(perf_counter()-start)*1000), None
    finished = perf_counter()
    non_ground = result.roi[~result.ground_mask]
    labels = result.voxel_labels
    clustered = labels >= 0
    noise = int(np.count_nonzero(labels == -1))
    row = header | dict(status="ok", detail="", raw_points=len(raw), roi_points=len(result.roi),
                        ground_points=int(np.count_nonzero(result.ground_mask)), nonground_points=len(non_ground),
                        voxel_points=len(labels), voxel_retained_fraction=len(labels)/len(non_ground) if len(non_ground) else None,
                        clusters=len(np.unique(labels[clustered])), noise_voxels=noise,
                        noise_fraction=noise/len(labels) if len(labels) else None, aabb_count=len(result.boxes),
                        load_ms=(loaded-start)*1000, end_to_end_ms=(finished-start)*1000)
    row.update({name + "_ms": result.timings_ms[name] for name in MODULES[1:]})
    check = compare_voxel(non_ground, result.voxel_points, config["voxel"]["voxel_size"])
    row.update(check)
    row["reference_to_pipeline_voxel_time_ratio"] = check["reference_voxel_ms"]/row["voxel_ms"] if row["voxel_ms"] else None
    return row, result


def aggregates(records):
    coverage, metrics = [], []
    for sequence in [*sorted({r["sequence"] for r in records}), "all"]:
        local = [r for r in records if sequence == "all" or r["sequence"] == sequence]
        status = Counter(r["status"] for r in local)
        ok = [r for r in local if r["status"] == "ok"]
        attempted = len(ok) + status["pipeline_failed"]
        cover = dict(sequence=sequence, requested=len(local), input_issues=status["input_issue"],
                     attempted=attempted, succeeded=len(ok), failed=status["pipeline_failed"] if attempted else None,
                     voxel_equivalence_failures=sum(not r["voxel_equivalent"] for r in ok) if ok else None)
        for budget in (60, 80, 100):
            cover[f"fraction_within_{budget}ms"] = (
                sum(r["end_to_end_ms"] <= budget for r in ok) / len(ok) if ok else None
            )
        coverage.append(cover)
        for metric in METRICS:
            summary = distribution(r[metric] for r in ok)
            metrics.append(dict(sequence=sequence, metric=metric, **summary,
                                maximum=max((r[metric] for r in ok if r[metric] is not None), default=None)))
    return coverage, metrics


def timing_figure(path, records):
    valid = [r for r in records if r["status"] == "ok"]
    if not valid:
        return
    fig = Figure(figsize=(9, 5.8), layout="constrained")
    FigureCanvasAgg(fig)
    compare, pipeline = fig.subplots(2, 1, sharex=True)
    for axes, keys in ((compare, (("reference_voxel_ms", "Reference voxel", "#385a79", "o"),
                                  ("voxel_ms", "Pipeline voxel", "#bf5d28", "x"))),
                       (pipeline, (("end_to_end_ms", "Read to AABBs", "#514473", "."),))):
        for key, label, color, marker in keys:
            axes.scatter(range(len(valid)), [r[key] for r in valid], s=12, marker=marker, color=color, label=label)
        axes.set_ylabel("Wall time (ms)")
        axes.grid(alpha=.2)
        axes.legend()
    for i in range(1,len(valid)):
        if valid[i-1]["sequence"] != valid[i]["sequence"]:
            for ax in (compare,pipeline):
                ax.axvline(i-.5, color="#777777", linestyle="--", linewidth=1)
    pipeline.set_xlabel("Successful frame index in sequence/frame order")
    fig.suptitle("KITTI Odometry | independent CPU processing")
    fig.savefig(path,dpi=145)


def benchmark(root, scope_path, config_path, output):
    start_time = datetime.now(timezone.utc).isoformat()
    config = load_pipeline_config(config_path)
    scope = json.loads(scope_path.read_bytes())
    hashes = {str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in
              (*sorted((PROJECT/"src/perception_lab").rglob("*.py")), Path(__file__),scope_path,config_path)}
    if not root.is_dir():
        raise ValueError(f"Unavailable data root {root}")
    output.mkdir(parents=True, exist_ok=False)
    records, clusters = [], []
    shown = {}
    layout = scope["dataset_layout"]["scan"]
    for seq, requested in scope["sequences"].items():
        lo, hi = requested["scans"]
        if not (isinstance(lo,int) and isinstance(hi,int) and 0 <= lo <= hi):
            raise ValueError(f"Invalid scan interval for {seq}")
        for frame in range(lo,hi+1):
            path = root / layout.format(sequence=seq,frame=frame)
            key = dict(sequence=seq,frame=f"{frame:06d}")
            row, result = process_frame(path,config,key)
            records.append(row)
            if result is not None:
                for box in result.boxes:
                    entry = key | dict(cluster_id=int(box.cluster_id),voxel_count=int(box.count))
                    for field in ("centroid","minimum","maximum","size"):
                        entry.update({f"{field}_{axis}": float(value)
                                      for axis,value in zip("xyz",getattr(box,field),strict=True)})
                    clusters.append(entry)
                if seq not in shown:
                    shown[seq] = frame
                    geometry_figure(output/f"aabb_{seq}_{frame:06d}.png",seq,frame,result)
            if len(records)%25 == 0:
                print(f"{len(records)} frames checked",flush=True)
    run_fields = ["sequence","frame","status","detail","elapsed_until_failure_ms",*METRICS,
                  "reference_voxels","voxel_shape_match","voxel_dtype_match","voxel_equivalent"]
    write_csv(output/"per_frame.csv",records,run_fields)
    box_fields = ["sequence","frame","cluster_id","voxel_count",
                  *(f"{field}_{axis}" for field in ("centroid","minimum","maximum","size") for axis in "xyz")]
    write_csv(output/"aabb.csv",clusters,box_fields)
    coverage, metrics = aggregates(records)
    write_csv(output/"coverage.csv",coverage,list(coverage[0]))
    write_csv(output/"summary.csv",metrics,list(metrics[0]))
    timing_figure(output/"timing.png",records)
    complete = all(r["status"]=="ok" and r["voxel_equivalent"] for r in records)
    meta = dict(scope=scope, parameters=config, data_root=str(root.resolve()), requested_frames=len(records),
                all_verified=complete, plotted_frames=shown, started_utc=start_time,
                finished_utc=datetime.now(timezone.utc).isoformat(),
                timing="perf_counter from loading raw scan through returned pipeline result, excluding reference, plots, CSV and summary",
                order="sequential; each scan processed independently; no excluded warm-up frames",
                numpy=np.__version__, scipy=version("scipy"), pyyaml=version("PyYAML"),
                python=sys.version, cpu=platform.processor(), command=[sys.executable,*sys.argv],
                git_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=PROJECT,text=True).strip(),
                source_sha256=hashes)
    with (output/"run_meta.json").open("x",encoding="utf-8") as stream:
        json.dump(meta,stream,indent=2,ensure_ascii=False,allow_nan=False)
    print(f"{len(records)} frames requested, all verified={complete}",flush=True)
    return complete


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--scope",type=Path,default=PROJECT/"configs/v2_dataset_scope.json")
    parser.add_argument("--config",type=Path,default=PROJECT/"configs/perception_kitti.yaml")
    args = parser.parse_args()
    sys.exit(0 if benchmark(args.data_root,args.scope,args.config,args.output_dir) else 2)
