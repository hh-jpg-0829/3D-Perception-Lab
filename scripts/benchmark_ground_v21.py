"""Freeze a dev-only voxel choice, then measure its held-out accuracy, seed stability and pipeline time."""

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np

from perception_lab.run_artifacts import git_head
from perception_lab.evaluation.ground_metrics import GROUND_IDS, distribution, ground_scores
from perception_lab.pointcloud import load_kitti_bin
from perception_lab.pointcloud.ground import GroundConfig, segment_ground_piecewise
from perception_lab.pointcloud.pipeline import load_pipeline_config, run_pipeline

if __package__:
    from .benchmark_ground import aligned_input, evaluate_frame, frame_plan, write_csv
else:
    from benchmark_ground import aligned_input, evaluate_frame, frame_plan, write_csv


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs"


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def label(size):
    return "raw" if size is None else f"voxel_{size:.2f}"


def quality(root, layout, protocol, plan, candidates, config, output, split):
    """Fit on the given split only. Count all original ROI rows and pool counts by definition."""
    timings, scores = [], []
    for i, (seq, frame, _) in enumerate(plan):
        total, xyz, ids = aligned_input(root, layout, seq, frame, protocol)
        j = i % len(candidates)
        for size in candidates[j:]+candidates[:j]:
            key = dict(sequence=seq, frame=frame, condition=label(size), split=split)
            result, rows = evaluate_frame("piecewise", xyz, ids, replace(config, fit_voxel_size=size), protocol["seed"])
            timings.append(key | dict(raw_points=total, roi_points=len(xyz)) | result)
            scores.extend(key | r for r in rows)
    write_csv(output / f"{split}_fit.csv", timings)
    write_csv(output / f"{split}_counts.csv", scores)
    summary = []
    for size in candidates:
        name = label(size)
        runs = [r for r in timings if r["condition"]==name]
        ok = [r for r in runs if r["status"]=="ok"]
        timing = distribution(r["fit_ms"] for r in ok)
        for definition in GROUND_IDS:
            part = [r for r in scores if r["definition"]==definition and r["condition"]==name]
            totals = {field:sum(r[field] for r in part) for field in ("tp","fp","fn","tn","ignored")}
            pooled = ground_scores(totals["tp"],totals["fp"],totals["fn"])
            macro = distribution(r["iou"] for r in part)
            summary.append(dict(split=split, condition=name, definition=definition, requested=len(runs),
                                succeeded=len(ok), failed=len(runs)-len(ok), **totals, micro_iou=pooled["iou"],
                                macro_iou=macro["mean"], frame_iou_median=macro["median"], frame_iou_p95=macro["p95"],
                                macro_iou_samples=macro["n"], fit_ms_mean=timing["mean"],
                                fit_ms_median=timing["median"], fit_ms_p95=timing["p95"]))
    write_csv(output / f"{split}_summary.csv", summary)
    if any(r["failed"] or r["macro_iou_samples"]!=len(plan) for r in summary):
        raise RuntimeError(f"Incomplete {split} experiment; inspect per-frame table before selecting.")
    return summary


def select(summary, settings):
    lookup = {(r["condition"], r["definition"]): r for r in summary}
    choices = []
    for size in settings["candidates_m"]:
        if size is None:
            continue
        losses = [lookup["raw", d]["micro_iou"]-lookup[label(size),d]["micro_iou"] for d in GROUND_IDS]
        latency = lookup[label(size),"expanded"]["fit_ms_median"]
        choices.append(dict(size_m=size, worst_loss=max(losses), median_ms=latency,
                            qualifies=max(losses)<=settings["max_development_micro_iou_loss"]))
    qualified = [c for c in choices if c["qualifies"]]
    winner = (min(qualified, key=lambda c:(c["median_ms"],c["size_m"])) if qualified else
              min(choices, key=lambda c:(c["worst_loss"],c["median_ms"],c["size_m"])))
    return dict(selected=winner, candidates=choices, rule=settings["selection"], frozen_utc=now())


def seed_stability(root, layout, protocol, config, sizes, seed_range, output):
    _, xyz, _ = aligned_input(root, layout, "04", 0, protocol)
    model_rows, pairs, summary, packed = [], [], [], {}
    seeds = list(range(seed_range[0], seed_range[1]+1))
    for size in sizes:
        cfg = replace(config, fit_voxel_size=size)
        masks = []
        for seed in seeds:
            models, mask = segment_ground_piecewise(xyz, config=cfg, seed=seed)
            masks.append(mask)
            for region, seg in zip(("near","middle","far"),models,strict=True):
                model_rows.append(dict(condition=label(size), seed=seed, region=region, source=seg.source,
                                       coefficients=json.dumps(None if seg.plane is None else seg.plane.tolist())))
        packed[label(size)] = np.packbits(masks, axis=1)
        for k, region in enumerate(("near","middle","far")):
            left, right = cfg.x_edges[k:k+2]
            x=xyz[:,0]
            local = (x>=left) & ((x<=right) if k==2 else (x<right))
            observed = np.asarray(masks)[:,local]
            part = []
            for a,b in combinations(range(len(seeds)),2):
                union = int(np.count_nonzero(observed[a] | observed[b]))
                intersection = int(np.count_nonzero(observed[a] & observed[b]))
                part.append(dict(condition=label(size), region=region, seed_a=seeds[a], seed_b=seeds[b],
                                 intersection=intersection, union=union, iou=intersection/union if union else None))
            valid = [r for r in part if r["iou"] is not None]
            worst = min(valid,key=lambda r:r["iou"]) if valid else {}
            summary.append(dict(condition=label(size),region=region,raw_roi_rows=int(local.sum()),pairs=len(part),
                                minimum_iou=worst.get("iou"),worst_seed_a=worst.get("seed_a"),
                                worst_seed_b=worst.get("seed_b"),**distribution(r["iou"] for r in part)))
            pairs.extend(part)
    np.savez_compressed(output/"seed_masks.npz", **packed, length=len(xyz), seeds=seeds)
    write_csv(output/"seed_models.csv",model_rows)
    write_csv(output/"seed_pairs.csv",pairs)
    write_csv(output/"seed_summary.csv",summary)


def pipeline_times(root, layout, plan, pipeline, sizes, edges, budget, output):
    """Read the original file for every run; reporting and static configuration setup are outside timing."""
    records = []
    for i,(seq,frame,_) in enumerate(plan):
        path = root/layout["scan"].format(sequence=seq,frame=frame)
        for size in (sizes if i%2==0 else sizes[::-1]):
            pipeline["ground"]["parameters"].update(x_edges=edges, fit_voxel_size=size)
            start=perf_counter()
            raw=load_kitti_bin(path)
            loaded=perf_counter()
            result=run_pipeline(raw,pipeline)
            finished=perf_counter()
            records.append(dict(sequence=seq, frame=frame, condition=label(size), raw_points=len(raw),
                                roi_points=len(result.roi), ground_points=int(result.ground_mask.sum()),
                                voxel_points=len(result.voxel_points), boxes=len(result.boxes),
                                end_to_end_ms=1000*(finished-start),load_ms=1000*(loaded-start),
                                **{name+"_ms":v for name,v in result.timings_ms.items()}))
        if (i+1)%70==0:
            print("Pipeline paired frames:",i+1,flush=True)
    write_csv(output/"pipeline_per_frame.csv",records)
    summary=[]
    for seq in [*sorted({r["sequence"] for r in records}),"all"]:
        for size in sizes:
            part=[r for r in records if r["condition"]==label(size) and (seq=="all" or r["sequence"]==seq)]
            key=dict(sequence=seq,condition=label(size),frames=len(part))
            count=sum(r["end_to_end_ms"]<budget for r in part)
            for metric in ("end_to_end_ms","load_ms","roi_ms","ground_ms","voxel_ms","dbscan_ms","aabb_ms"):
                summary.append(key | dict(metric=metric,below_budget=count,fraction_below_budget=count/len(part),
                                          **distribution(r[metric] for r in part)))
    write_csv(output/"pipeline_summary.csv",summary)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--phase",choices=("develop","validate","pipeline"),required=True)
    args=parser.parse_args()
    paths=[CONFIG/n for n in ("v21_ground_comparison.json","v2_ground_split.json","v2_dataset_scope.json","perception_kitti.yaml")]
    settings,protocol,scope=(json.loads(p.read_bytes()) for p in paths[:3])
    layout=scope["dataset_layout"]
    cfg=GroundConfig(**protocol["ground"], x_edges=settings["x_edges"])
    output=args.output_dir
    if args.phase=="develop":
        output.mkdir(parents=True,exist_ok=False)
    meta = output/(args.phase+"_meta.json")
    if meta.exists() or (args.phase=="pipeline" and (output/"pipeline_per_frame.csv").exists()):
        raise FileExistsError("Use a fresh run directory.")
    sources=paths+[Path(__file__),ROOT/"src/perception_lab/pointcloud/ground.py",
                   ROOT/"scripts/benchmark_ground.py",ROOT/"src/perception_lab/pointcloud/pipeline.py",
                   ROOT/"src/perception_lab/pointcloud/processing.py",ROOT/"src/perception_lab/pointcloud/plane.py"]
    guard={str(p.resolve()):sha(p) for p in sources}
    start=now()
    receipt=output/"selection.json"
    if args.phase=="develop":
        plan=frame_plan(scope,protocol,"dev")
        records=quality(args.data_root,layout,protocol,plan,settings["candidates_m"],cfg,output,"dev")
        decision=select(records,settings) | dict(development_frames=len(plan),source_sha256=guard,
                                                  dev_summary_sha256=sha(output/"dev_summary.csv"))
        save(receipt,decision)
        print("Development selection frozen:",decision["selected"], flush=True)
    else:
        decision=json.loads(receipt.read_bytes())
        if guard!=decision["source_sha256"] or sha(output/"dev_summary.csv")!=decision["dev_summary_sha256"]:
            raise ValueError("Configuration, source or development results changed after selection.")
        sizes=[None,decision["selected"]["size_m"]]
        if args.phase=="validate":
            quality(args.data_root,layout,protocol,frame_plan(scope,protocol,"validation"),sizes,cfg,output,"validation")
            seed_stability(args.data_root,layout,protocol,cfg,sizes,settings["seeds"],output)
        else:
            pipeline_times(args.data_root,layout,frame_plan(scope,protocol,"all"),load_pipeline_config(paths[3]),
                           sizes,cfg.x_edges,settings["pipeline_budget_ms"],output)
    save(meta,dict(start_utc=start,finish_utc=now(),args=[sys.executable,*sys.argv],base_commit=git_head(ROOT),source_sha256=guard,selection_sha256=sha(receipt),
        processor=platform.processor(),python=sys.version,numpy=np.__version__,data_root=str(args.data_root)))


if __name__ == "__main__":
    main()
