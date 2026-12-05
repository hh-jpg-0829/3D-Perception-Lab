"""Compare point-to-plane CV odometry with archived point-to-point CV on the same inputs."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
import scipy
import yaml
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from perception_lab.evaluation.odometry import error_stats, lidar_reference
from perception_lab.fusion.projection import read_odometry_calibration
from perception_lab.pointcloud.icp import estimate_normals, icp_point_to_plane
from perception_lab.pointcloud.pipeline import load_pipeline_config

if __package__:
    from .run_icp_odometry import estimate_links, evaluate_run, prepare_frames, write_table
else:
    from run_icp_odometry import estimate_links, evaluate_run, prepare_frames, write_table

PROJECT = Path(__file__).resolve().parents[1]
CV = "constant_velocity"
PLANE = "point_to_plane"
POINT = "point_to_point"
COUNT_FIELDS = ("raw_points", "roi_points", "ground_points", "nonground_points",
                "points_A", "points_B", "points_C")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_sampling(frames, archived):
    """Reject per-frame count differences before treating the experiment as paired."""
    if len(frames) != len(archived):
        raise ValueError("Stage 4 and current scan counts differ")
    for row, old in zip(frames, archived, strict=True):
        if (int(old["frame"]) != row["frame"] or old["sequence"] != row["sequence"]
                or row["status"] != "ok" or old["status"] != "ok"):
            raise ValueError(f"Unpaired input: {row['sequence']}/{row['frame']}")
        for field in COUNT_FIELDS:
            if row[field] != int(old[field]):
                raise ValueError(f"Stage 4 sampling mismatch: {row['sequence']}/{row['frame']} {field}")


def timed_solver(normal_config, damping):
    def register(source, target, *, init_transform, **registration):
        started = perf_counter()
        normals, valid = estimate_normals(target, **normal_config)
        after_normals = perf_counter()
        transform, info = icp_point_to_plane(
            source, target, init_transform, target_normals=(normals, valid), damping=damping, **registration)
        after_icp = perf_counter()
        info.update(normals_ms=(after_normals-started)*1000, icp_ms=(after_icp-after_normals)*1000,
                    target_valid_normals=int(valid.sum()))
        return transform, info
    return register


def comparison_row(method, key, summary, gap_stats, *, workers, pairs=None):
    """Publish full-window ATE only when a single valid segment spans the whole window."""
    num_frames = int(summary["requested_frames"])
    whole = int(summary["longest_segment_frames"]) == num_frames
    row = dict(**key, method=method, initializer=CV, condition_workers=workers,
               complete_window=whole)
    for field in ("requested_frames","available_frames","expected_links","attempted","input_gaps","usable",
                  "converged","capped","hard_failures","segment_count","longest_segment_frames",
                  "evaluated_ref_path_m","evaluated_est_path_m","forward_bias_m_mean", "z_error_m_rmse"):
        row[field] = summary[field]
    for mode in ("first", "se3"):
        field = f"ate_{mode}_m_rmse"
        row[field] = summary[field] if whole else None
        row["segments_"+field] = summary[field]
    for aggregate in ("mean", "median", "p95"):
        row["total_ms_"+aggregate] = summary["registration_ms_"+aggregate]
    for field in ("normals_ms", "icp_ms"):
        if pairs is None:
            latency = {stat: summary["registration_ms_"+stat] if field=="icp_ms" else None
                       for stat in ("mean","median","p95")}
        else:
            latency = error_stats([r[field] for r in pairs if r["attempted"]])
        for stat in ("mean","median","p95"):
            row[field+"_"+stat] = latency[stat]
    for item in gap_stats:
        gap = int(item["gap"])
        row[f"rpe_{gap}_pairs"] = item["translation_m_count"]
        for metric in ("translation_m","rotation_deg"):
            for stat in ("mean","median","p95","rmse"):
                row[f"rpe_{gap}_{metric}_{stat}"] = item[metric+"_"+stat]
    return row


def plot_tracks(output, sequences, tracks):
    methods = ((POINT,"A"),(POINT,"B"),(POINT,"C"),(PLANE,"A"),(PLANE,"C"))
    palette = {"A":"#126892","B":"#7160a3","C":"#b34914"}
    for view in ("xy", "z"):
        fig = Figure(figsize=(14, 6), layout="constrained")
        FigureCanvasAgg(fig)
        axes = fig.subplots(1, len(sequences), squeeze=False)[0]
        for axis, sequence in zip(axes, sequences, strict=True):
            ref, ids = tracks[sequence+"_reference"], tracks[sequence+"_ids"]
            if view == "xy":
                axis.plot(ref[:,0,3],ref[:,1,3],color="#23272a",lw=3,label="Reference")
                axis.set(xlabel="Initial LiDAR X (m)", ylabel="Initial LiDAR Y (m)", aspect="equal")
            else:
                axis.axhline(0, color="#23272a", lw=1)
                axis.set(xlabel="Original frame ID", ylabel="Estimated minus reference Z (m)")
            for method, group in methods:
                prefix = f"{sequence}_{method}_{group}"
                poses, segments = tracks[prefix+"_poses"], tracks[prefix+"_segments"]
                for j, segment in enumerate(np.unique(segments[segments >= 0])):
                    rows = np.flatnonzero(segments == segment)
                    global_poses = ref[rows[0]] @ poses[rows]
                    xx = global_poses[:,0,3] if view=="xy" else ids[rows]
                    yy = global_poses[:,1,3] if view=="xy" else global_poses[:,2,3]-ref[rows,2,3]
                    label = f"{'Pt–plane' if method==PLANE else 'Pt–pt'} {group}" if j==0 else None
                    axis.plot(xx, yy, color=palette[group], lw=1.9 if method==PLANE else 1.25,
                              ls="-" if method==PLANE else "--", label=label)
            axis.set_title(f"KITTI {sequence}  |  {ids[0]:06d}–{ids[-1]:06d}")
            axis.grid(alpha=.22)
            axis.legend(fontsize=8)
        fig.savefig(output/("trajectory_xy.png" if view=="xy" else "z_drift.png"), dpi=155)


def benchmark(root, history, output, scope_path, pipeline_path, icp_path, plane_path):
    scope = json.loads(scope_path.read_bytes())
    pipeline = load_pipeline_config(pipeline_path)
    config = yaml.safe_load(icp_path.read_bytes())
    plane = yaml.safe_load(plane_path.read_bytes())
    meta = json.loads((history/"run_meta.json").read_bytes())
    if meta["config"] != config or meta["perception_config"] != pipeline or meta["scope"] != scope:
        raise ValueError("Frozen Stage 4 scope, sampling, evaluation or perception config differs")
    if pipeline["ground"]["parameters"].get("fit_voxel_size") is not None:
        raise ValueError("ICP ablation requires Stage 4 raw-ROI ground fitting")
    old_frames = read_csv(history/"frames.csv")
    old_summary = read_csv(history/"trajectory_summary.csv")
    old_rpe = read_csv(history/"rpe_summary.csv")
    old_pairs = {(r["sequence"],r["group"],int(r["previous"]),int(r["current"])):r
                 for r in read_csv(history/"pairs.csv") if r["initialization"]==CV}
    register = timed_solver(plane["normal_estimation"], plane["damping"])
    layout = scope["dataset_layout"]
    gaps = config["evaluation"]["gaps"]
    tables = {n: [] for n in ("comparison","pairs","frames","ate","rpe","segments","worst_steps","failures")}
    output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    tracks = {}
    with np.load(history/"trajectories.npz",allow_pickle=False) as old_tracks:
        for sequence, (start, end) in scope["stage_4_trajectories"].items():
            ids = list(range(start, end+1))
            reference = lidar_reference(np.loadtxt(root/layout["poses"].format(sequence=sequence),ndmin=2)[ids],
                                        read_odometry_calibration(root/layout["calib"].format(sequence=sequence)).tr)
            np.testing.assert_array_equal(ids,old_tracks[f"{sequence}_ids"])
            np.testing.assert_allclose(reference,old_tracks[f"{sequence}_reference"],rtol=0,atol=1e-12)
            tracks[sequence+"_reference"], tracks[sequence+"_ids"] = reference, np.asarray(ids)
            print(f"{sequence}: preparing {len(ids)} scans with Stage 4 ground parameters",flush=True)
            clouds, frames = prepare_frames(root,layout,sequence,ids,pipeline,config["sampling"])
            check_sampling(frames,[r for r in old_frames if r["sequence"]==sequence])
            tables["frames"].extend(frames)
            for group in ("A","B","C"):
                key = dict(sequence=sequence,group=group)
                def same_condition(r):
                    return r["sequence"]==sequence and r["group"]==group and r["initialization"]==CV
                old, = [r for r in old_summary if same_condition(r)]
                old_errors = [r for r in old_rpe if same_condition(r)]
                if sorted(int(r["gap"]) for r in old_errors) != sorted(gaps):
                    raise ValueError("Missing or duplicate archived RPE")
                tables["comparison"].append(comparison_row(
                    POINT,key,old,old_errors,workers=meta["condition_workers"]))
                for field in ("poses","segments","links"):
                    tracks[f"{sequence}_{POINT}_{group}_{field}"] = old_tracks[f"{sequence}_{group}_{CV}_{field}"]
                if group=="B":
                    continue
                poses, links, segments, pairs = estimate_links(clouds,frames,group,CV,config["registration"],register)
                for field, value in (("poses",poses),("segments",segments),("links",links)):
                    tracks[f"{sequence}_{PLANE}_{group}_{field}"] = value
                summary, errors, ate, rpe, seg_rows = evaluate_run(ids,reference,poses,links,segments,pairs,gaps)
                for row in pairs:
                    before = old_pairs[(sequence,group,row["previous"],row["current"])]
                    if row["usable"] and before["usable"]=="True":
                        for col in ("translation_error_m","rotation_error_deg","forward_bias_m"):
                            row["point_to_point_"+col] = float(before[col])
                            row["plane_minus_point_"+col] = row[col]-float(before[col])
                tables["comparison"].append(comparison_row(PLANE,key,summary,errors,workers=1,pairs=pairs))
                worst = sorted((r for r in pairs if r["usable"]),key=lambda r:-r["translation_error_m"])[:3]
                for name, values in (("pairs",pairs),("ate",ate),("rpe",rpe),("segments",seg_rows),
                                     ("failures",[r for r in pairs if not r["usable"]]),("worst_steps",worst)):
                    tables[name].extend(key | r for r in values)
                print(f"{sequence}/{group}: {summary['converged']} converged, {summary['capped']} capped, "
                      f"{summary['hard_failures']} hard failures",flush=True)
    for name, rows in tables.items():
        write_table(output/(name+".csv"), rows, ("sequence","group","previous","current","status")
                    if name=="failures" else ())
    np.savez_compressed(output/"trajectories.npz",**tracks)
    plot_tracks(output, scope["stage_4_trajectories"], tracks)
    sources = (scope_path, pipeline_path, icp_path, plane_path, Path(__file__),
               PROJECT/"scripts/run_icp_odometry.py", PROJECT/"src/perception_lab/pointcloud/icp.py",
               PROJECT/"src/perception_lab/pointcloud/ground.py", PROJECT/"src/perception_lab/evaluation/odometry.py",
               *(history/name for name in ("run_meta.json","trajectory_summary.csv","rpe_summary.csv","frames.csv","pairs.csv","trajectories.npz")))
    metadata = dict(started_utc=started, finished_utc=datetime.now(timezone.utc).isoformat(),
                    command=[sys.executable,*sys.argv], stage4_archive=str(history.resolve()),
                    stage4_point_to_point_workers=meta["condition_workers"], plane_workers=1,
                    blas_env={k:os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")},
                    python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                    plane=plane, registration=config["registration"], sampling=config["sampling"],
                    window=scope["stage_4_trajectories"], initializer=CV, diagnostic_labels="post-hoc only",
                    normals_ms="Target PCA including kNN; recomputed once per attempted link.",
                    icp_ms="Target valid-point tree, all ICP iterations and diagnostics. Stage 4 historical points include the full point-to-point call.",
                    total_ms="Complete registration wrapper including normals; excludes common scan preprocessing, plots and scoring.",
                    split="Hard failures restart at the current valid scan; segment aggregates are reported separately from full-window ATE. Plots align each segment at its own reference start.",
                    sampling_checked=COUNT_FIELDS, source_sha256={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    (output/"run_meta.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--stage4",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--scope",type=Path,default=PROJECT/"configs/v2_dataset_scope.json")
    parser.add_argument("--pipeline",type=Path,default=PROJECT/"configs/perception_kitti.yaml")
    parser.add_argument("--icp",type=Path,default=PROJECT/"configs/icp_kitti.yaml")
    parser.add_argument("--plane",type=Path,default=PROJECT/"configs/v21_icp_plane.yaml")
    args = parser.parse_args()
    benchmark(args.data_root,args.stage4,args.output_dir,args.scope,args.pipeline,args.icp,args.plane)
