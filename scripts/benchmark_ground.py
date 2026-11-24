"""Evaluate both v2 ground models on aligned raw KITTI ROI rows using the frozen split."""

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from perception_lab.evaluation.ground_metrics import GROUND_IDS, IGNORE_IDS, distribution, ground_counts, ground_scores
from perception_lab.pointcloud import crop_roi_mask, load_kitti_bin, load_semantickitti_label
from perception_lab.pointcloud.ground import GroundConfig, segment_ground_piecewise, segment_ground_single


PROJECT = Path(__file__).resolve().parents[1]
METHODS = {"single": segment_ground_single, "piecewise": segment_ground_piecewise}


def frame_plan(scope, protocol, selected):
    """Validate a disjoint partition against every frame in the dataset scope before filtering."""
    if protocol["sequences"].keys() != scope["sequences"].keys():
        raise ValueError("Split sequences do not match the dataset scope.")
    plan = []
    for seq, partitions in protocol["sequences"].items():
        if set(partitions) != {"dev", "validation"}:
            raise ValueError("Expected both dev and validation partitions.")
        low, high = scope["sequences"][seq]["scans"]
        complete = []
        for split, (start, end) in partitions.items():
            if end < start:
                raise ValueError(f"Empty split {seq}/{split}")
            ids = range(start, end + 1)
            complete.extend(ids)
            if selected in ("all", split):
                plan.extend((seq, frame, split) for frame in ids)
        if sorted(complete) != list(range(low, high + 1)):
            raise ValueError(f"Overlap, gap or out-of-scope frame in sequence {seq}.")
    return plan


def aligned_input(root, layout, sequence, frame, protocol):
    names = dict(sequence=sequence, frame=frame)
    scan = load_kitti_bin(root / layout["scan"].format(**names))
    labels = load_semantickitti_label(root / layout["labels"].format(**names), expected_points=len(scan))
    roi = crop_roi_mask(scan, protocol["roi_min"], protocol["roi_max"])
    return len(scan), np.ascontiguousarray(scan[roi, :3]), labels[roi]


def plane_values(plane):
    return None if plane is None else np.asarray(plane).tolist()


def evaluate_frame(method, xyz, ids, config, seed):
    started = perf_counter()
    try:
        fit, mask = METHODS[method](xyz, config=config, seed=seed)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError, RuntimeError) as error:
        return dict(status="fit_failed", detail=str(error),
                    fit_ms=(perf_counter() - started) * 1000), []
    elapsed = (perf_counter() - started) * 1000
    if np.asarray(mask).shape != (len(xyz),) or np.asarray(mask).dtype != np.bool_:
        raise AssertionError("Ground model broke the aligned boolean mask contract.")
    if method == "single":
        fits = [dict(source="none" if fit is None else "local", plane=plane_values(fit))]
    else:
        fits = [dict(source=segment.source, plane=plane_values(segment.plane)) for segment in fit]
    record = dict(status="ok", detail="", fit_ms=elapsed, predicted_ground=int(mask.sum()),
                  models=json.dumps(fits, separators=(",", ":"), allow_nan=False))
    scores = []
    for definition in GROUND_IDS:
        counts = ground_counts(mask, ids, definition)
        scores.append(dict(definition=definition, **counts,
                           **ground_scores(counts["tp"], counts["fp"], counts["fn"])))
    return record, scores


def write_csv(path, rows, fields=None):
    with path.open("x", newline="", encoding="utf-8") as stream:
        if fields is None:
            fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summaries(runs, scores):
    coverage, quality = [], []
    sequences = sorted({r["sequence"] for r in runs})
    splits = sorted({r["split"] for r in runs})
    for sequence in [*sequences, "all"]:
        for split in [*splits, "all_selected"]:
            def in_group(row):
                return sequence in ("all", row["sequence"]) and split in ("all_selected", row["split"])
            selected = [r for r in runs if in_group(r)]
            if not selected:
                continue
            ok_keys = {m: {(r["sequence"], r["frame"]) for r in selected
                           if r["method"] == m and r["status"] == "ok"} for m in METHODS}
            paired = set.intersection(*ok_keys.values())
            for method in METHODS:
                rows = [r for r in selected if r["method"] == method]
                ok = sum(r["status"] == "ok" for r in rows)
                failures = sum(r["status"] == "fit_failed" for r in rows)
                head = dict(sequence=sequence, split=split, method=method)
                latency = distribution(r.get("fit_ms") for r in rows)
                coverage.append(dict(**head, requested=len(rows), attempted=ok+failures,
                                     succeeded=ok, fit_failed=failures if ok+failures else None,
                                     input_issues=len(rows)-ok-failures, paired_success=len(paired),
                                     **{f"fit_ms_{k}": v for k, v in latency.items()}))
                for definition in GROUND_IDS:
                    subset = [r for r in scores if in_group(r) and r["method"] == method
                              and r["definition"] == definition]
                    for population, usable in (
                        ("all_successful", subset),
                        ("paired_successful", [r for r in subset if (r["sequence"], r["frame"]) in paired]),
                    ):
                        totals = {k: sum(r[k] for r in usable) for k in ("tp","fp","fn","tn","ignored")}
                        pooled = ground_scores(totals["tp"], totals["fp"], totals["fn"])
                        agg = dict(**head, definition=definition, population=population,
                                   frames=len(usable), **totals)
                        for metric in pooled:
                            agg[f"micro_{metric}"] = pooled[metric]
                            for k,v in distribution(r[metric] for r in usable).items():
                                agg[f"frame_{metric}_{k}"] = v
                        quality.append(agg)
    return coverage, quality


def plot_low_iou(rows, root, layout, protocol, config, output):
    """Show the five lowest finite IoU values per method/definition, including FP and FN."""
    plots, error_groups = [], []
    colors = ("#aaaaaa", "#187b70", "#d55e00", "#4152b5", "#eee7d5")
    for method in METHODS:
        for definition in GROUND_IDS:
            ranked = sorted((r for r in rows if r["method"] == method and r["definition"] == definition
                             and r["iou"] is not None), key=lambda r: (r["iou"], r["sequence"], r["frame"]))[:5]
            if not ranked:
                continue
            fig = Figure(figsize=(12, 2.8 * len(ranked)), layout="constrained")
            FigureCanvasAgg(fig)
            axes = fig.subplots(len(ranked), 2, squeeze=False)
            for rank,(row, (bev, profile)) in enumerate(zip(ranked, axes, strict=True), start=1):
                seq, frame = row["sequence"], int(row["frame"])
                _, xyz, ids = aligned_input(root, layout, seq, frame, protocol)
                _, mask = METHODS[method](xyz, config=config, seed=protocol["seed"])
                counts = ground_counts(mask, ids, definition)
                if any(counts[k] != row[k] for k in counts):
                    raise AssertionError("Worst-frame replay changed its counts")
                truth = np.isin(ids, GROUND_IDS[definition])
                category = np.select([np.isin(ids, IGNORE_IDS), mask & truth, mask, truth], [4, 1, 2, 3], 0)
                # Count actual error points by original semantic ID and longitudinal section.
                # These strata help distinguish road misses from e.g. sidewalk/vehicle false positives.
                band = np.searchsorted([5., 20.], xyz[:, 0], side="right")
                for code, error_name in ((2, "FP"), (3, "FN")):
                    wrong = category == code
                    groups, amounts = np.unique(ids[wrong].astype(np.int64)*3 + band[wrong], return_counts=True)
                    for group, amount in zip(groups, amounts, strict=True):
                        sem, section = divmod(int(group), 3)
                        error_groups.append(dict(sequence=seq, frame=row["frame"], split=row["split"],
                            method=method, definition=definition, rank=rank, error=error_name,
                            semantic_id=sem, section=("near","middle","far")[section], points=int(amount)))
                for axis, dim, label in ((bev, 1, "Y (m)"), (profile, 2, "Z (m)")):
                    for i in (4, 0, 1, 3, 2):
                        points = xyz[category == i]
                        axis.scatter(points[:,0], points[:,dim], s=0.22, color=colors[i],
                                     label=("TN","TP","FP","FN","ignored")[i], linewidths=0)
                    axis.set(xlabel="X (m)", ylabel=label,
                             xlim=(protocol["roi_min"][0], protocol["roi_max"][0]),
                             ylim=(protocol["roi_min"][dim], protocol["roi_max"][dim]))
                bev.set_title(f"{seq}/{frame:06d} ({row['split']})   IoU {row['iou']:.3f}")
                profile.set_title(f"FP {row['fp']:,}   FN {row['fn']:,}")
                plots.append({k:row[k] for k in ("sequence","frame","split","method","definition","iou","fp","fn")}
                             | {"rank": rank})
            handles, labels = axes[0,0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="outside lower center", ncols=5, markerscale=6)
            fig.suptitle(f"KITTI Odometry / SemanticKITTI | {method} | {definition} | lowest frame IoU")
            fig.savefig(output/f"lowest_iou_{method}_{definition}.png", dpi=115)
    write_csv(output/"lowest_iou.csv", plots,
              ("sequence","frame","split","method","definition","iou","fp","fn","rank"))
    write_csv(output/"lowest_iou_errors.csv", error_groups,
              ("sequence","frame","split","method","definition","rank","error","semantic_id","section","points"))


def seed_sweep(xyz, config, output):
    results, pairs, archive = [], [], {}
    for method, fit in METHODS.items():
        masks = []
        for seed in range(20):
            start = perf_counter()
            _, mask = fit(xyz, config=config, seed=seed)
            results.append(dict(method=method, seed=seed, ground_points=int(mask.sum()),
                                fit_ms=(perf_counter()-start)*1000))
            masks.append(mask)
        archive[method] = np.stack(masks)
        for i,j in combinations(range(20),2):
            union = int(np.count_nonzero(masks[i] | masks[j]))
            both = int(np.count_nonzero(masks[i] & masks[j]))
            pairs.append(dict(method=method, seed_i=i, seed_j=j, intersection=both, union=union,
                              iou=both/union if union else None))
    write_csv(output/"first_frame_seeds.csv", results)
    write_csv(output/"first_frame_pairs.csv", pairs)
    np.savez_compressed(output/"first_frame_masks.npz", **archive)
    return {m: distribution(r["iou"] for r in pairs if r["method"] == m)
            | {"min": min((r["iou"] for r in pairs if r["method"] == m and r["iou"] is not None),
                          default=None)} for m in METHODS}


def benchmark(root, scope_path, config_path, output, selected):
    start_time = datetime.now(timezone.utc).isoformat()
    hashes = {}
    for file in (scope_path, config_path, Path(__file__), PROJECT/"src/perception_lab/pointcloud/ground.py",
                 PROJECT/"src/perception_lab/pointcloud/plane.py", PROJECT/"src/perception_lab/pointcloud/processing.py",
                 PROJECT/"src/perception_lab/pointcloud/kitti.py", PROJECT/"src/perception_lab/evaluation/ground_metrics.py"):
        hashes[str(file.resolve())] = hashlib.sha256(file.read_bytes()).hexdigest()
    scope = json.loads(scope_path.read_bytes())
    protocol = json.loads(config_path.read_bytes())
    plan = frame_plan(scope, protocol, selected)
    config = GroundConfig(**protocol["ground"])
    layout = scope["dataset_layout"]
    if not root.is_dir():
        raise ValueError(f"Unavailable data root {root}")
    output.mkdir(parents=True, exist_ok=False)
    methods, scores = [], []
    seed_summary = None
    for i,(sequence, frame, split) in enumerate(plan, start=1):
        key = dict(sequence=sequence, frame=f"{frame:06d}", split=split)
        try:
            count, xyz, ids = aligned_input(root, layout, sequence, frame, protocol)
        except (ValueError, OSError) as error:
            for name in METHODS:
                methods.append(dict(**key, method=name, status="input_issue", detail=str(error)))
            continue
        for name in METHODS:
            outcome, point_scores = evaluate_frame(name, xyz, ids, config, protocol["seed"])
            methods.append(dict(**key, method=name, raw_points=count, roi_points=len(ids), **outcome))
            scores.extend(dict(**key, method=name, **r) for r in point_scores)
        if sequence == "04" and frame == 0 and all(r["status"] == "ok" for r in methods[-2:]):
            seed_summary = seed_sweep(xyz, config, output)
        if i % 20 == 0:
            print(f"{i}/{len(plan)} frames processed", flush=True)
    write_csv(output/"runs.csv", methods)
    write_csv(output/"per_frame.csv", scores, ("sequence","frame","split","method","definition",
              "tp","fp","fn","tn","ignored","precision","recall","iou"))
    coverage, quality = summaries(methods, scores)
    write_csv(output/"coverage.csv", coverage)
    write_csv(output/"summary.csv", quality)
    plot_low_iou(scores, root, layout, protocol, config, output)
    meta = dict(data_root=str(root.resolve()), selected=selected, requested_unique_frames=len(plan),
                completed_both=sum(r["succeeded"] == len(plan) for r in coverage
                                   if r["sequence"] == "all" and r["split"] == "all_selected")==len(METHODS),
                split_and_params=protocol, resolved_ground=asdict(config), first_frame_mask_iou=seed_summary,
                processing="independent frames", fit_timing="model call only, wall-clock per frame",
                git_head=subprocess.check_output(["git","rev-parse","HEAD"], cwd=PROJECT,text=True).strip(),
                command=[sys.executable, *sys.argv], numpy=np.__version__, python=sys.version,
                cpu=platform.processor(), source_sha256=hashes, started_utc=start_time,
                finished_utc=datetime.now(timezone.utc).isoformat())
    with (output/"run_meta.json").open("x", encoding="utf-8") as stream:
        json.dump(meta,stream,ensure_ascii=False,indent=2,allow_nan=False)
    print(f"{len(plan)} requested frames; complete={meta['completed_both']}; {output}",flush=True)
    return meta["completed_both"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--scope", type=Path, default=PROJECT/"configs/v2_dataset_scope.json")
    parser.add_argument("--config", type=Path, default=PROJECT/"configs/v2_ground_split.json")
    parser.add_argument("--split", choices=("dev","validation","all"), default="all")
    args = parser.parse_args()
    sys.exit(0 if benchmark(args.data_root,args.scope,args.config,args.output_dir,args.split) else 2)
