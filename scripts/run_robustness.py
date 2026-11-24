"""Evaluate fixed LiDAR corruptions on the same ground frames and continuous ICP windows."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import scipy
import yaml
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from perception_lab.evaluation.ground_metrics import GROUND_IDS, distribution, ground_counts, ground_scores
from perception_lab.evaluation.odometry import lidar_reference
from perception_lab.fusion.projection import read_odometry_calibration
from perception_lab.pointcloud import crop_roi_mask, load_kitti_bin, load_semantickitti_label
from perception_lab.pointcloud.ground import GroundConfig, segment_ground_piecewise
from perception_lab.pointcloud.pipeline import load_pipeline_config
from perception_lab.robustness import CONDITIONS, perturb_scan

if __package__:
    from .run_icp_odometry import estimate_links, evaluate_run, sample_clouds, write_table
else:
    from run_icp_odometry import estimate_links, evaluate_run, sample_clouds, write_table


PROJECT = Path(__file__).resolve().parents[1]
COUNT_FIELDS = ("tp", "fp", "fn", "tn", "ignored")


def common_predictions(clean, corrupt):
    """Index two ROI predictions by original scan row, including noise-driven ROI crossings."""
    clean_rows, clean_mask = clean
    corrupt_rows, corrupt_mask = corrupt
    shared, i, j = np.intersect1d(clean_rows, corrupt_rows, assume_unique=True, return_indices=True)
    return shared, clean_mask[i], corrupt_mask[j]


def score_rows(rows, mask, semantic, population):
    result = []
    ids = semantic[rows]
    for definition in GROUND_IDS:
        counts = ground_counts(mask, ids, definition)
        scores = ground_scores(counts["tp"], counts["fp"], counts["fn"])
        result.append(dict(population=population, definition=definition, rows=len(rows), **counts, **scores))
    return result


def prepare_conditions(raw, semantic, *, sequence, frame, pipeline, icp, ground_config, seed):
    """Evaluate five separately fitted ground models; return frame stats and sampled ICP scans."""
    clean = None
    observations = {}
    for condition in CONDITIONS:
        started = perf_counter()
        record = dict(frame=frame, condition=condition, raw_points=len(raw))
        try:
            observed, original = perturb_scan(raw, condition, sequence=int(sequence), frame=frame, seed=seed)
            roi_keep = crop_roi_mask(observed, **pipeline["roi"])
            roi, roi_rows = observed[roi_keep], original[roi_keep]
            t_fit = perf_counter()
            planes, mask = segment_ground_piecewise(roi[:, :3], config=ground_config, seed=pipeline["ground"]["seed"])
            fit_ms = (perf_counter()-t_fit)*1000
            cloud = sample_clouds(roi, mask, icp["sampling"], groups=("C",))
            prepare_ms = (perf_counter()-started)*1000
            score = score_rows(roi_rows, mask, semantic, "observed")
            if condition == "clean":
                clean = roi_rows, mask
            common_size = None
            if clean is not None:
                shared, base_mask, new_mask = common_predictions(clean, (roi_rows, mask))
                common_size = len(shared)
                score += score_rows(shared, base_mask, semantic, "common_clean")
                score += score_rows(shared, new_mask, semantic, "common_perturbed")
            record.update(status="ok", detail="", retained_points=len(original), roi_points=len(roi),
                          ground_points=int(mask.sum()), sampled_points=len(cloud["C"]), shared_roi=common_size,
                          no_plane_segments=sum(s.plane is None for s in planes), fit_ms=fit_ms, prepare_ms=prepare_ms)
            observations[condition] = record, score, cloud
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
            record.update(status="processing_failure", detail=str(exc), prepare_ms=(perf_counter()-started)*1000)
            observations[condition] = record, [], None
    return observations


def run_sequence(task):
    root, scope, pipeline, icp, split_config, sequence, seed = task
    first, last = scope["stage_4_trajectories"][sequence]
    low, high = scope["sequences"][sequence]["scans"]
    if not low <= first < last <= high:
        raise ValueError(f"Non-contiguous or out-of-scope window in {sequence}")
    ids = list(range(first, last+1))
    layout = scope["dataset_layout"]
    calib = read_odometry_calibration(root/layout["calib"].format(sequence=sequence))
    camera = np.loadtxt(root/layout["poses"].format(sequence=sequence), ndmin=2)
    reference = lidar_reference(camera[ids], calib.tr)
    phases = split_config["sequences"][sequence]
    parameters = GroundConfig(**pipeline["ground"]["parameters"])
    tables = {name: [] for name in ("frames","ground_per_frame","pairs","rpe","trajectory_summary","segments")}
    samples = {condition: [] for condition in CONDITIONS}
    frame_rows = {condition: [] for condition in CONDITIONS}
    print(f"{sequence}: preparing {len(ids)} original frames x {len(CONDITIONS)} conditions", flush=True)
    for frame in ids:
        split, = [k for k,(a,b) in phases.items() if a <= frame <= b]
        names = dict(sequence=sequence, frame=frame)
        try:
            raw = load_kitti_bin(root/layout["scan"].format(**names))
            labels = load_semantickitti_label(root/layout["labels"].format(**names), expected_points=len(raw))
        except (OSError, ValueError) as exc:
            observations = {c:(dict(frame=frame, condition=c, status="input_issue", detail=str(exc)),[],None)
                            for c in CONDITIONS}
        else:
            observations = prepare_conditions(raw, labels, sequence=sequence, frame=frame, pipeline=pipeline,
                                               icp=icp, ground_config=parameters, seed=seed)
        for condition, (row, scores, cloud) in observations.items():
            key = dict(sequence=sequence, frame=frame, split=split, condition=condition)
            tables["frames"].append(key | row)
            frame_rows[condition].append(row)
            tables["ground_per_frame"].extend(key | score for score in scores)
            samples[condition].append(cloud)
    archive = {f"{sequence}_ids": np.asarray(ids), f"{sequence}_reference": reference}
    for condition in CONDITIONS:
        key = dict(sequence=sequence, condition=condition)
        poses, links, segments, pairs = estimate_links(samples.pop(condition), frame_rows[condition],
                                                      "C", "constant_velocity", icp["registration"])
        summary, _, _, rpes, segment_rows = evaluate_run(ids,reference,poses,links,segments,pairs,icp["evaluation"]["gaps"])
        for name,data in (("poses",poses),("links",links),("segments",segments)):
            archive[f"{sequence}_{condition}_{name}"] = data
        for name,records in (("pairs",pairs),("rpe",rpes),("trajectory_summary",[summary]),("segments",segment_rows)):
            tables[name].extend(key | row for row in records)
        print(f"{sequence}/{condition}: {summary['usable']}/{len(pairs)} usable, {summary['capped']} capped", flush=True)
    return tables, archive


def iou_from_rows(rows):
    totals = {k: sum(r[k] for r in rows) for k in COUNT_FIELDS}
    return totals, ground_scores(totals["tp"], totals["fp"], totals["fn"])["iou"]


def prefix_stats(name, values):
    return {f"{name}_{k}": v for k,v in distribution(values).items()}


def pair_ground(rows):
    clean = {(r["sequence"],r["frame"],r["condition"],r["definition"]):r["iou"]
             for r in rows if r["population"]=="common_clean"}
    for r in rows:
        if r["population"] == "common_perturbed":
            base = clean[(r["sequence"],r["frame"],r["condition"],r["definition"])]
            r["paired_iou_delta"] = r["iou"]-base if r["iou"] is not None and base is not None else None


def pair_odometry(rows):
    fields = ("translation_m","rotation_deg")
    keys = ("sequence","previous","current","gap")
    clean = {tuple(r[k] for k in keys): r for r in rows if r["condition"]=="clean"}
    for row in rows:
        match = clean.get(tuple(row[k] for k in keys))
        for field in fields:
            row["clean_"+field] = match[field] if match is not None else None
            row["delta_"+field] = row[field]-match[field] if match is not None else None


def summarize(tables, gaps):
    ground, rpe = tables["ground_per_frame"], tables["rpe"]
    pair_ground(ground)
    pair_odometry(rpe)
    ground_summary, rpe_summary, comparison = [],[],[]
    sequences = sorted({r["sequence"] for r in tables["frames"]})
    for seq in [*sequences,"all"]:
        for cond in CONDITIONS:
            key = dict(sequence=seq, condition=cond)
            def select(table):
                return [r for r in tables[table] if (seq=="all" or r["sequence"]==seq) and r["condition"]==cond]
            frames = select("frames")
            pairs = select("pairs")
            eligible = sum(r["status"]=="ok" for r in frames)
            record = dict(**key, requested_frames=len(frames), evaluated_frames=eligible,
                          input_issues=sum(r["status"]=="input_issue" for r in frames),
                          processing_failures=sum(r["status"]=="processing_failure" for r in frames),
                          expected_links=len(pairs), input_gaps=sum(r["status"]=="input_gap" for r in pairs),
                          hard_failures=sum(r["attempted"] and not r["usable"] for r in pairs),
                          usable_links=sum(r["usable"] for r in pairs), converged=sum(r["converged"] for r in pairs),
                          capped=sum(r["status"]=="max_iterations" for r in pairs))
            for field in ("prepare_ms","fit_ms","retained_points","roi_points","shared_roi"):
                record.update(prefix_stats(field, (r.get(field) for r in frames)))
            record.update(prefix_stats("registration_ms", (r.get("registration_ms") for r in pairs)))
            scores = select("ground_per_frame")
            for definition in GROUND_IDS:
                by_scope = {}
                for pop in ("observed","common_clean","common_perturbed"):
                    part = [r for r in scores if r["definition"]==definition and r["population"]==pop]
                    totals, pooled = iou_from_rows(part)
                    by_scope[pop] = pooled
                    summary = dict(**key, definition=definition, population=pop, evaluated_frames=len(part),
                                   **totals, micro_iou=pooled, **prefix_stats("frame_iou", (r["iou"] for r in part)))
                    if pop=="common_perturbed":
                        base = by_scope["common_clean"]
                        delta = pooled-base if pooled is not None and base is not None else None
                        summary.update(micro_iou_delta=delta,
                                       **prefix_stats("frame_iou_delta",(r.get("paired_iou_delta") for r in part)))
                        record[f"{definition}_paired_micro_iou_delta"] = delta
                    record[f"{definition}_{pop}_micro_iou"] = pooled
                    ground_summary.append(summary)
            errors = select("rpe")
            for gap in gaps:
                part = [r for r in errors if r["gap"]==gap]
                stats = dict(**key, gap=gap, valid_intervals=len(part))
                for field in ("translation_m","rotation_deg"):
                    for prefix in ("","clean_","delta_"):
                        name = prefix+field
                        stats.update(prefix_stats(name,(r[name] for r in part)))
                    if gap==1:
                        record[f"gap1_{field}_mean"] = stats[field+"_mean"]
                        record[f"gap1_delta_{field}_mean"] = stats["delta_"+field+"_mean"]
                rpe_summary.append(stats)
            comparison.append(record)
    tables.update(ground_summary=ground_summary, rpe_summary=rpe_summary, comparison=comparison)


def plot_result(comparison, destination):
    selected = [r for r in comparison if r["sequence"]=="all"]
    figure = Figure(figsize=(11,4.1),layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1,3)
    labels = [r["condition"] for r in selected]
    panels = (("strict_paired_micro_iou_delta","Strict ground IoU change","IoU difference"),
              ("expanded_paired_micro_iou_delta","Expanded ground IoU change","IoU difference"),
              ("gap1_delta_translation_m_mean","One-step RPE change","Mean difference (m)"))
    for axis,(field,title,units) in zip(axes,panels,strict=True):
        values = [np.nan if r[field] is None else r[field] for r in selected]
        axis.axhline(0,color="#555555",lw=1)
        axis.plot(labels,values,ls="none",marker="o",color="#245d87")
        axis.set(title=title,ylabel=units)
        axis.tick_params(axis="x",labelrotation=30)
        axis.grid(axis="y",alpha=.2)
    figure.suptitle("KITTI 04 + 07 | condition minus clean on matched points or frame pairs")
    figure.savefig(destination,dpi=145)


def benchmark(root, output, *, scope_path, pipeline_path, icp_path, split_path, seed=20261124, workers=1):
    scope = json.loads(scope_path.read_bytes())
    pipeline = load_pipeline_config(pipeline_path)
    if pipeline["ground"]["method"] != "piecewise":
        raise ValueError("Stage 5 requires the Stage 1 piecewise estimator")
    icp = yaml.safe_load(icp_path.read_bytes())
    split = json.loads(split_path.read_bytes())
    tasks = [(root,scope,pipeline,icp,split,seq,seed) for seq in scope["stage_4_trajectories"]]
    if not tasks or not 1 <= workers <= len(tasks):
        raise ValueError("Choose between one worker and one per sequence")
    if not root.is_dir():
        raise FileNotFoundError(root)
    output.mkdir(parents=True,exist_ok=False)
    started = datetime.now(timezone.utc)
    if workers == 1:
        outputs = list(map(run_sequence,tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            outputs = list(pool.map(run_sequence,tasks))
    tables, archive = {}, {}
    for sequence_tables, arrays in outputs:
        archive.update(arrays)
        for name,rows in sequence_tables.items():
            tables.setdefault(name,[]).extend(rows)
    summarize(tables,icp["evaluation"]["gaps"])
    for name,rows in tables.items():
        write_table(output/(name+".csv"),rows,("sequence","condition"))
    np.savez_compressed(output/"trajectories.npz",**archive)
    plot_result(tables["comparison"],output/"comparison.png")
    complete = all(r["evaluated_frames"] == r["requested_frames"] and r["usable_links"] == r["expected_links"]
                   for r in tables["comparison"])
    sources = [Path(__file__),PROJECT/"scripts/run_icp_odometry.py",scope_path,pipeline_path,icp_path,split_path,
               *sorted((PROJECT/"src/perception_lab").rglob("*.py"))]
    metadata = dict(started_utc=started.isoformat(),finished_utc=datetime.now(timezone.utc).isoformat(),
                    complete=complete, root=str(root.resolve()), scope=scope["stage_4_trajectories"],conditions=CONDITIONS,
                    seed=seed,random_stream="NumPy default_rng SeedSequence([seed, int(sequence), frame, family]); drop=0 noise=1",
                    pipeline=pipeline,icp=icp,group="C",initializer="constant_velocity",workers=workers,
                    timing="fit_ms: segmentation; prepare_ms: corruption through XYZ centroid sampling, excluding file IO and scoring; registration_ms: individual ICP calls. Concurrent sequence workers.",
                    command=[sys.executable,*sys.argv],python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
                    cpu=platform.processor(),source_sha256={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    (output/"run_meta.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    return complete


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root",required=True,type=Path)
    p.add_argument("--output-dir",required=True,type=Path)
    p.add_argument("--scope",type=Path,default=PROJECT/"configs/v2_dataset_scope.json")
    p.add_argument("--pipeline",type=Path,default=PROJECT/"configs/perception_kitti.yaml")
    p.add_argument("--icp",type=Path,default=PROJECT/"configs/icp_kitti.yaml")
    p.add_argument("--split",type=Path,default=PROJECT/"configs/v2_ground_split.json")
    p.add_argument("--workers",type=int,default=1)
    args = p.parse_args()
    sys.exit(0 if benchmark(args.data_root,args.output_dir,scope_path=args.scope,pipeline_path=args.pipeline,
                            icp_path=args.icp,split_path=args.split,workers=args.workers) else 1)
