"""Run point-to-point odometry on contiguous KITTI windows. Relative transforms map current to previous."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import yaml
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from perception_lab.evaluation.odometry import error_stats, evaluate_segment, lidar_reference
from perception_lab.fusion.projection import read_odometry_calibration
from perception_lab.geometry import invert_homogeneous_transform
from perception_lab.pointcloud import crop_roi_mask, load_kitti_bin, load_semantickitti_label, voxel_downsample
from perception_lab.pointcloud.ground import GroundConfig, segment_ground_piecewise
from perception_lab.pointcloud.icp import icp_point_to_point
from perception_lab.pointcloud.pipeline import load_pipeline_config

PROJECT = Path(__file__).resolve().parents[1]
GROUPS = ("A", "B", "C")
INITIALIZERS = ("identity", "constant_velocity")


def sample_clouds(roi, ground_mask, sampling, *, groups=GROUPS):
    """Produce independent XYZ centroid sets for A/all, B/non-ground, C/coarse ground + fine non-ground."""
    if not set(groups) <= set(GROUPS):
        raise ValueError("Unknown sampling group.")
    if ground_mask.shape != (len(roi),) or ground_mask.dtype != np.bool_:
        raise ValueError("Expected a boolean ground mask in ROI row order.")

    def centers(points, key):
        return np.ascontiguousarray(voxel_downsample(points, sampling[key])[:, :3], dtype=np.float64)

    result = {}
    if "A" in groups:
        result["A"] = centers(roi, "all_voxel")
    if "B" in groups or "C" in groups:
        fine = centers(roi[~ground_mask], "nonground_voxel")
        if "B" in groups:
            result["B"] = fine
        if "C" in groups:
            result["C"] = np.concatenate((centers(roi[ground_mask], "ground_voxel"), fine))
    return result


def prepare_frames(root, layout, sequence, ids, config, sampling):
    """Compute each scan's ROI, fitted ground and three sampled clouds once; labels are diagnostic only."""
    clouds, frames = [], []
    parameters = GroundConfig(**config["ground"]["parameters"])
    for frame in ids:
        row = dict(sequence=sequence, frame=frame)
        keys = dict(sequence=sequence, frame=frame)
        started = perf_counter()
        try:
            raw = load_kitti_bin(root / layout["scan"].format(**keys))
            keep = crop_roi_mask(raw, **config["roi"])
            roi = raw[keep]
            _, ground = segment_ground_piecewise(roi[:, :3], config=parameters, seed=config["ground"]["seed"])
            samples = sample_clouds(roi, ground, sampling)
        except (OSError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            clouds.append(None)
            frames.append(row | dict(status="input_or_sampling_error", detail=str(exc),
                                     prepare_ms=1000*(perf_counter()-started)))
            continue
        elapsed = 1000*(perf_counter()-started)
        row.update(status="ok", detail="", raw_points=len(raw), roi_points=len(roi),
                   ground_points=int(ground.sum()), nonground_points=int((~ground).sum()),
                   prepare_ms=elapsed, **{f"points_{g}":len(v) for g,v in samples.items()})
        # No ground-truth class/pose enters sampling or fitting. Moving classes are used for failure analysis.
        try:
            labels = load_semantickitti_label(root / layout["labels"].format(**keys), expected_points=len(raw))
            roi_labels = labels[keep]
            row["moving_labeled_roi_points"] = int(np.count_nonzero((roi_labels >= 252) & (roi_labels <= 259)))
        except (OSError, ValueError) as exc:
            row["label_diagnostic_issue"] = str(exc)
        clouds.append(samples)
        frames.append(row)
    return clouds, frames


def estimate_links(clouds, frames, group, initializer, registration, register=icp_point_to_point):
    """Fit adjacent links only. Restart at the current valid scan after an unusable motion estimate."""
    if initializer not in INITIALIZERS:
        raise ValueError("Unknown initializer")
    n = len(frames)
    poses = np.full((n, 4, 4), np.nan)
    links = np.full_like(poses, np.nan)
    segments = np.full(n, -1, dtype=int)
    latest = -1
    previous_step = None
    rows = []
    for i, cloud in enumerate(clouds):
        if i and frames[i]["frame"] != frames[i-1]["frame"] + 1:
            raise ValueError("Odometry requires consecutive frame IDs")
        usable = False
        if i:
            row = dict(previous=frames[i-1]["frame"], current=frames[i]["frame"],
                       source_points=0 if cloud is None else len(cloud[group]),
                       target_points=0 if clouds[i-1] is None else len(clouds[i-1][group]))
            if cloud is None or clouds[i-1] is None:
                row.update(status="input_gap", attempted=False, usable=False, converged=False)
            else:
                init = previous_step if initializer == "constant_velocity" else None
                start = perf_counter()
                transform, info = register(cloud[group], clouds[i-1][group], init_transform=init, **registration)
                elapsed = 1000*(perf_counter()-start)
                row.update(info, attempted=True, registration_ms=elapsed, used_velocity=init is not None)
                usable = info["usable"]
                if usable:
                    links[i] = transform
                    poses[i] = poses[i-1] @ transform
                    segments[i] = segments[i-1]
                    previous_step = transform
            rows.append(row)
        if not usable:
            previous_step = None
            if cloud is not None:
                latest += 1
                poses[i] = np.eye(4)
                segments[i] = latest
    return poses, links, segments, rows


def _prefixed(stats, prefix):
    return {prefix+"_"+name:value for name,value in stats.items()}


def _values(rows, field):
    return [r[field] for r in rows if r.get(field) is not None]


def evaluate_run(ids, reference, poses, links, segments, pairs, gaps):
    """Evaluate continuous segments separately and retain the segment number on all per-pose observations."""
    ate_rows, rpe_rows, segment_rows = [], [], []
    for seg in np.unique(segments[segments >= 0]):
        positions = np.flatnonzero(segments == seg)
        start = positions[0]
        measured = evaluate_segment(poses[positions], reference[positions], gaps=gaps)
        local_ref = invert_homogeneous_transform(reference[start]) @ reference[positions]
        for j, i in enumerate(positions):
            aligned = measured["ate_se3"]
            ate_rows.append(dict(segment=int(seg), frame=ids[i], ate_first_m=measured["ate_first"][j],
                                 ate_se3_m=None if aligned is None else aligned[j],
                                 est_z_m=poses[i,2,3], ref_z_m=local_ref[j,2,3],
                                 z_error_m=poses[i,2,3]-local_ref[j,2,3]))
        for gap in gaps:
            error = measured["rpe"][gap]
            for j, (trans, rot) in enumerate(zip(error["translation"],error["rotation"],strict=True)):
                rpe_rows.append(dict(segment=int(seg), gap=gap, previous=ids[positions[j]], current=ids[positions[j+gap]],
                                     translation_m=trans, rotation_deg=rot))
        distance = np.linalg.norm(np.diff(poses[positions,:3,3],axis=0),axis=1).sum()
        segment_rows.append(dict(segment=int(seg), first=ids[start], last=ids[positions[-1]], poses=len(positions),
                                 ref_length_m=measured["reference_length_m"], est_length_m=distance,
                                 se3_aligned=measured["se3_alignment"] is not None))
    differences = {(r["previous"],r["current"]):r for r in rpe_rows if r["gap"] == 1}
    for i, row in enumerate(pairs, 1):
        ref_step = invert_homogeneous_transform(reference[i-1]) @ reference[i]
        row["ref_forward_m"] = ref_step[0,3]
        row["ref_yaw_deg"] = np.rad2deg(np.arctan2(ref_step[1,0], ref_step[0,0]))
        if row["usable"]:
            r = differences[(row["previous"],row["current"])]
            row.update(translation_error_m=r["translation_m"], rotation_error_deg=r["rotation_deg"],
                       est_forward_m=links[i,0,3], forward_bias_m=links[i,0,3]-ref_step[0,3],
                       est_vertical_step_m=links[i,2,3], ref_vertical_step_m=ref_step[2,3])
    summary = dict(requested_frames=len(ids), available_frames=int((segments >= 0).sum()),
                   expected_links=max(0,len(ids)-1), attempted=sum(p["attempted"] for p in pairs),
                   input_gaps=sum(p["status"]=="input_gap" for p in pairs),
                   usable=sum(p["usable"] for p in pairs),
                   hard_failures=sum(p["attempted"] and not p["usable"] for p in pairs),
                   converged=sum(p["converged"] for p in pairs),
                   capped=sum(p["status"]=="max_iterations" for p in pairs),
                   segment_count=len(segment_rows), longest_segment_frames=max((r["poses"] for r in segment_rows), default=0),
                   evaluated_ref_path_m=sum(r["ref_length_m"] for r in segment_rows),
                   evaluated_est_path_m=sum(r["est_length_m"] for r in segment_rows))
    for rows, field in ((ate_rows,"ate_first_m"),(ate_rows,"ate_se3_m"),(ate_rows,"z_error_m"),
                        (pairs,"forward_bias_m"),(pairs,"registration_ms"),(pairs,"iterations"),
                        (pairs,"fitness"),(pairs,"rmse")):
        summary.update(_prefixed(error_stats(_values(rows,field)),field))
    rpe_summary = []
    for gap in gaps:
        subset = [r for r in rpe_rows if r["gap"] == gap]
        rpe_summary.append(dict(gap=gap, **_prefixed(error_stats(_values(subset,"translation_m")),"translation_m"),
                                **_prefixed(error_stats(_values(subset,"rotation_deg")),"rotation_deg")))
    return summary, rpe_summary, ate_rows, rpe_rows, segment_rows


def plot_trajectories(output, refs, ids_by_sequence, stored):
    """Show all estimates in the first LiDAR frame; draw segments separately across broken links."""
    colors = {"A":"#2677a3","B":"#c6681c","C":"#218052"}
    figure_xy = Figure(figsize=(12,5.5),layout="constrained")
    figure_z = Figure(figsize=(12,5.5),layout="constrained")
    FigureCanvasAgg(figure_xy)
    FigureCanvasAgg(figure_z)
    xy_axes = figure_xy.subplots(1,len(refs),squeeze=False)[0]
    z_axes = figure_z.subplots(1,len(refs),squeeze=False)[0]
    for seq, xy, z in zip(refs,xy_axes,z_axes,strict=True):
        reference = refs[seq]
        xy.plot(reference[:,0,3],reference[:,1,3],color="#242424",lw=2.8,label="Reference")
        z.axhline(0,color="#242424",lw=1)
        for group in GROUPS:
            for init in INITIALIZERS:
                prefix = f"{seq}_{group}_{init}"
                poses = stored[prefix+"_poses"]
                segments = stored[prefix+"_segments"]
                seen = False
                for seg in np.unique(segments[segments >= 0]):
                    ix = np.flatnonzero(segments == seg)
                    anchored = reference[ix[0]] @ poses[ix]
                    label = f"{group} | {'CV' if init=='constant_velocity' else 'I'}" if not seen else None
                    style = dict(color=colors[group],ls="-" if init=="constant_velocity" else "--",lw=1.65,label=label)
                    xy.plot(anchored[:,0,3],anchored[:,1,3],**style)
                    z.plot(np.asarray(ids_by_sequence[seq])[ix],anchored[:,2,3]-reference[ix,2,3],**style)
                    seen = True
        xy.set(title=f"KITTI {seq} | trajectory",xlabel="Initial LiDAR X (m)",ylabel="Initial LiDAR Y (m)",aspect="equal")
        z.set(title=f"KITTI {seq} | vertical drift",xlabel="Original frame ID",ylabel="Estimated minus reference Z (m)")
        for ax in (xy,z):
            ax.grid(alpha=.22)
            ax.legend(fontsize=8)
    figure_xy.savefig(output/"trajectory_xy.png",dpi=150)
    figure_z.savefig(output/"z_drift.png",dpi=150)


def write_table(path, rows, required=()):
    fields = list(dict.fromkeys((*required,*(key for row in rows for key in row))))
    with path.open("x",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fields)
        writer.writeheader()
        writer.writerows(rows)


def _utc():
    return datetime.now(timezone.utc).isoformat()


def benchmark(root, scope_path, pipeline_path, config_path, output, *, workers=1):
    """Execute a frozen factorial on both drives. Worker timings are wall times under the specified concurrency."""
    if not 1 <= workers <= len(GROUPS)*len(INITIALIZERS):
        raise ValueError("workers must be between 1 and 6")
    scope = json.loads(scope_path.read_bytes())
    config = yaml.safe_load(config_path.read_bytes())
    pipeline = load_pipeline_config(pipeline_path)
    if pipeline["ground"]["method"] != "piecewise":
        raise ValueError("Odometry sampling requires the frozen three-range ground configuration")
    if not root.is_dir():
        raise FileNotFoundError(root)
    layout = scope["dataset_layout"]
    output.mkdir(parents=True,exist_ok=False)
    started = _utc()
    archive = {}
    references, ids_by_sequence = {}, {}
    tables = {name:[] for name in ("frames","pairs","trajectory_summary","rpe_summary","ate","rpe","segments","top_errors")}
    prefix_fields = ("sequence","group","initialization")
    all_ok = True
    for seq,(first,last) in scope["stage_4_trajectories"].items():
        low,high = scope["sequences"][seq]["scans"]
        if not (0 <= low <= first < last <= high):
            raise ValueError(f"Invalid trajectory window {seq}/{first}-{last}")
        ids = list(range(first,last+1))
        camera = np.loadtxt(root/layout["poses"].format(sequence=seq),ndmin=2)
        if last >= len(camera):
            raise ValueError(f"Missing reference pose for original frame {seq}/{last}")
        calib = read_odometry_calibration(root/layout["calib"].format(sequence=seq))
        ref = lidar_reference(camera[ids],calib.tr)
        references[seq] = ref
        ids_by_sequence[seq] = ids
        archive[f"{seq}_ids"] = np.asarray(ids)
        archive[f"{seq}_reference"] = ref
        print(f"{_utc()} {seq}: preparing {len(ids)} scans",flush=True)
        clouds, frames = prepare_frames(root,layout,seq,ids,pipeline,config["sampling"])
        tables["frames"].extend(frames)
        print(f"{_utc()} {seq}: registration, {workers} parallel condition(s)",flush=True)

        def run_condition(condition):
            group,init = condition
            p,l,s,pairs = estimate_links(clouds,frames,group,init,config["registration"])
            result = evaluate_run(ids,ref,p,l,s,pairs,config["evaluation"]["gaps"])
            print(f"{_utc()} {seq}/{group}/{init}: {result[0]['usable']}/{len(pairs)} usable",flush=True)
            return group,init,p,l,s,pairs,result

        with ThreadPoolExecutor(max_workers=workers) as pool:
            conditions = [(group,init) for group in GROUPS for init in INITIALIZERS]
            for group,init,poses,links,segments,pairs,result in pool.map(run_condition,conditions):
                key = dict(sequence=seq,group=group,initialization=init)
                prefix = f"{seq}_{group}_{init}"
                for name,data in (("poses",poses),("links",links),("segments",segments)):
                    archive[prefix+"_"+name] = data
                summary,rpe_summary,ate,rpe,seg_rows = result
                all_ok &= summary["usable"] == len(ids)-1
                per_frame = {r["frame"]:r for r in frames}
                good_pairs = sorted((p for p in pairs if p["usable"]),key=lambda r:-r["translation_error_m"])
                top = []
                for rank,row in enumerate(good_pairs[:3],1):
                    diagnostic = per_frame[row["current"]]
                    top.append(dict(rank=rank,**row,**{k:diagnostic.get(k) for k in
                               ("roi_points","ground_points","nonground_points","moving_labeled_roi_points")}))
                for table,rows in (("pairs",pairs),("trajectory_summary",[summary]),("rpe_summary",rpe_summary),
                                   ("ate",ate),("rpe",rpe),("segments",seg_rows),("top_errors",top)):
                    tables[table].extend(key | row for row in rows)
    for name,rows in tables.items():
        write_table(output/(name+".csv"),rows,("sequence","frame") if name=="frames" else prefix_fields)
    np.savez_compressed(output/"trajectories.npz",**archive)
    plot_trajectories(output,references,ids_by_sequence,archive)
    source_files = [Path(__file__),scope_path,pipeline_path,config_path,*sorted((PROJECT/"src/perception_lab").rglob("*.py"))]
    metadata = dict(started_utc=started,finished_utc=_utc(),data_root=str(root.resolve()),
                    stage4_complete=bool(all_ok),config=config,perception_config=pipeline,scope=scope,
                    condition_workers=workers, nearest_neighbor_workers_per_call=1,
                    latency_definition="Elapsed wall time of each ICP call (tree, matching and SVD). Separate frame preprocessing; excludes reference evaluation, plots and file output.",
                    sampling="A all cropped points 0.30 m; B predicted non-ground only 0.25 m; C predicted ground 1.0 m and non-ground 0.25 m for the frozen production config.",
                    segments="An unusable link breaks the trajectory. Each restarted segment begins at identity; metrics never cross this boundary. XY/Z plots anchor each segment at its reference start.",
                    max_iterations_policy="A usable capped fit carries the motion estimate forward. It is counted separately from tolerance convergence.",
                    diagnostic_labels="SemanticKITTI 252..259 counted only for interpretation after sampling.",
                    python=sys.version, numpy=np.__version__, scipy=version("scipy"),cpu=platform.processor(),
                    argv=[sys.executable,*sys.argv],source_sha256={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files})
    with (output/"run_meta.json").open("x",encoding="utf-8") as stream:
        json.dump(metadata,stream,indent=2)
    return all_ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",required=True,type=Path)
    parser.add_argument("--output-dir",required=True,type=Path)
    parser.add_argument("--scope",type=Path,default=PROJECT/"configs/v2_dataset_scope.json")
    parser.add_argument("--pipeline",type=Path,default=PROJECT/"configs/perception_kitti.yaml")
    parser.add_argument("--config",type=Path,default=PROJECT/"configs/icp_kitti.yaml")
    parser.add_argument("--workers",type=int,default=1)
    args = parser.parse_args()
    ok = benchmark(args.data_root,args.scope,args.pipeline,args.config,args.output_dir,workers=args.workers)
    sys.exit(0 if ok else 1)
