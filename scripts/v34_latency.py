"""Standalone online scan-to-ground-mask profiling; evaluate labels only after inference."""
import argparse
import hashlib
import os
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from perception_lab.evaluation.ground_metrics import distribution, ground_counts
from perception_lab.learning.v33_pointnet import PLANE, ROI_MAX, ROI_MIN, make_model, plane_channels
from perception_lab.learning.v34_fast_planes import fit_observed_p3_planes
from perception_lab.pointcloud.ground import GroundConfig, segment_ground_piecewise
from perception_lab.pointcloud.kitti import load_kitti_bin, load_semantickitti_label
from perception_lab.pointcloud.processing import crop_roi_mask
from v33_pointnet_train import peak_rss_mib, write_csv, write_json


STAGES = ("read", "roi", "planes", "features", "h2d", "forward", "threshold", "d2h", "total")
VOXEL = GroundConfig(fit_voxel_size=.25)


def checkpoint(outputs, variant, weight, seed):
    if variant == "P0" and weight == 1:
        return outputs / f"v33_20261129_124751/network/paired_runs/P0_{seed}/best.pt"
    if variant == "P0":
        return outputs / f"v34_round_20261129_b/factorial/new_training/P0_w{weight}_{seed}/best.pt"
    return outputs / f"terrain_sampling_20261129_140028/runs/w{weight}_{seed}/best.pt"


@torch.inference_mode()
def predict(path, model, mode):
    torch.cuda.reset_peak_memory_stats()
    times = [perf_counter()]
    scan = load_kitti_bin(path)
    times.append(perf_counter())
    rows = np.flatnonzero(crop_roi_mask(scan, ROI_MIN, ROI_MAX))
    roi = scan[rows]
    times.append(perf_counter())
    if mode in ("raw", "voxel25"):
        segments, _ = segment_ground_piecewise(roi[:, :3], config=PLANE if mode=="raw" else VOXEL, seed=0)
    elif mode in ("batch", "scatter"):
        segments = fit_observed_p3_planes(roi[:, :3], scatter=mode=="scatter")
    else:
        segments = None
    times.append(perf_counter())
    channels = plane_channels(roi[:, :3], segments) if segments is not None else None
    roi[:, :3] = (roi[:, :3] - (ROI_MAX + ROI_MIN)/2) / ((ROI_MAX-ROI_MIN)/2)
    inputs = np.column_stack((roi, channels)) if channels is not None else roi
    times.append(perf_counter())
    if not len(rows):
        raise ValueError(f"No ROI points in frozen evaluation scan {path}")
    x = torch.from_numpy(inputs)[None].to("cuda")
    torch.cuda.synchronize()
    times.append(perf_counter())
    logits = model(x)[0]
    torch.cuda.synchronize()
    times.append(perf_counter())
    mask = logits >= 0
    torch.cuda.synchronize()
    times.append(perf_counter())
    prediction = mask.cpu().numpy()
    times.append(perf_counter())
    stats = {stage+"_ms": (t-s)*1000 for stage, s, t in zip(STAGES[:-1], times[:-1], times[1:], strict=True)}
    stats["total_ms"] = (times[-1]-times[0])*1000
    stats["gpu_allocated_mib"] = torch.cuda.max_memory_allocated()/2**20
    stats["gpu_reserved_mib"] = torch.cuda.max_memory_reserved()/2**20
    return len(scan), rows, prediction, channels, stats


def summarize(records):
    summary = []
    for case in dict.fromkeys(r["case"] for r in records):
        for seq in ("04", "07", "pooled"):
            group = [r for r in records if r["case"]==case and (seq=="pooled" or r["sequence"]==seq)]
            row = dict(case=case, sequence=seq, frames=len(group))
            for stage in STAGES:
                summary_stage = distribution([r[stage+"_ms"] for r in group])
                for k in ("mean","median","p95"):
                    row[f"{stage}_{k}_ms"] = summary_stage[k]
            for label in ("expanded", "strict"):
                tp, fp, fn = [sum(r[f"{label}_{k}"] for r in group) for k in ("tp","fp","fn")]
                row[label+"_micro_iou"] = tp/(tp+fp+fn)
                row[label+"_macro_iou"] = float(np.mean([
                    r[label+"_tp"] / sum(r[label+"_"+k] for k in ("tp","fp","fn")) for r in group]))
            fp, tn = [sum(r["expanded_"+k] for r in group) for k in ("fp","tn")]
            row["expanded_fpr"] = fp/(fp+tn)
            row["terrain_recall"] = sum(r["terrain_tp"] for r in group)/max(1, sum(r["terrain_n"] for r in group))
            for field in ("roi_points","historical_mask_diff","channels_valid_diff","channels_distance_diff"):
                row[field] = sum(r[field] for r in group)
            row["max_distance_abs_m"] = max(r["max_distance_abs_m"] for r in group)
            for field in ("gpu_reserved_mib", "gpu_allocated_mib"):
                row["peak_"+field] = max(r[field] for r in group)
            summary.append(row)
    return summary


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, default=Path(os.environ.get("PERCEPTION_STORE", Path(__file__).resolve().parents[1])) / "outputs")
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("PERCEPTION_STORE", Path(__file__).resolve().parents[1])) / "data/kitti_odometry/sequences")
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--limit", type=int, help="debug only, first N per sequence")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    cases = [(v, w, "none" if v=="P0" else "raw") for v in ("P0","P3") for w in (1,2,4)]
    cases += [("P3", w, m) for w in (1,2) for m in ("batch","scatter","voxel25")]
    models, paths, assets = {}, {}, []
    for v,w,_ in cases:
        if (v,w) in models:
            continue
        path = checkpoint(args.outputs,v,w,args.seed)
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if (ck["variant"],ck["seed"]) != (v,args.seed):
            raise ValueError(f"Unexpected checkpoint identity {path}")
        model = make_model(v)
        model.load_state_dict(ck["model_state"])
        models[v,w] = model.eval().to("cuda")
        paths[v,w] = path
        assets.append(dict(variant=v,weight=w,seed=args.seed,path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    write_csv(args.out/"assets.csv", assets)
    with torch.inference_mode():
        for (variant,_), model in models.items():
            dummy = torch.zeros(1,55000,6 if variant=="P3" else 4, device="cuda")
            for _ in range(3):
                model(dummy)
            del dummy
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    plan = [(seq,frame) for seq,lo,hi in (("04",190,271),("07",327,477))
            for frame in range(lo, min(hi,lo+args.limit) if args.limit else hi)]
    write_json(args.out/"protocol.json",dict(seed=args.seed, argv=sys.argv, inputs=str(args.data), cases=cases,
        frames=plan, python=sys.version, torch=torch.__version__, numpy=np.__version__, gpu=torch.cuda.get_device_name(),
        system=platform.platform(), env={k:os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")},
        synchronization="blocking wall times per stage, H2D/forward/threshold synchronized; D2H blocks",
        order="rotating case order per frame; each call reopens scan; normal OS filesystem cache",
        caches="GPU model weights resident; shape-only warmup; no cached scan/ROI/features or truth inputs"))
    history = {}
    # Access frozen predictions only during post-inference comparisons.
    for vk,path in paths.items():
        for seq, split in (("04","validation"),("07","diagnosis")):
            history[vk,seq] = np.load(path.parent/(split+"_masks.npz"), allow_pickle=False)
    rows_csv, masks = [], {}
    for i,(seq,frame) in enumerate(plan):
        key = f"{seq}_{frame:06}"
        pointfile = args.data/seq/"velodyne"/f"{frame:06}.bin"
        labelfile = args.data/seq/"labels"/f"{frame:06}.label"
        observations = {}
        shift = i % len(cases)
        for v,w,mode in cases[shift:]+cases[:shift]:
            observations[v,w,mode] = predict(pointfile, models[v,w], mode)
        count, reference_rows = observations["P3",1,"raw"][:2]
        reference_channels = observations["P3",1,"raw"][3]
        ids = load_semantickitti_label(labelfile,expected_points=count)[reference_rows]
        terrain = ids==72
        for (v,w,mode),(n, rows, prediction, channels, stats) in observations.items():
            if not np.array_equal(reference_rows, rows) or n!=count:
                raise ValueError(f"Changed evaluation rows {key}")
            case = f"{v}_w{w}_{mode}"
            packed = np.packbits(prediction, bitorder="little")
            previous = np.unpackbits(history[(v,w),seq][key],bitorder="little",count=len(rows)).astype(bool)
            masks[f"{case}/{key}"] = packed
            row = dict(case=case,sequence=seq,frame=frame,seed=args.seed,scan_points=n,roi_points=len(rows),
                       historical_mask_diff=int((prediction != previous).sum()),
                       terrain_tp=int(np.count_nonzero(prediction & terrain)),terrain_n=int(terrain.sum()),**stats)
            for label in ("strict","expanded"):
                row.update({label+"_"+k:value for k,value in ground_counts(prediction,ids,label).items()})
            if channels is not None:
                distance = np.abs(channels[:,0]-reference_channels[:,0])
                row.update(channels_valid_diff=int(np.count_nonzero(channels[:,1]!=reference_channels[:,1])),
                           channels_distance_diff=int(np.count_nonzero(distance)),max_distance_abs_m=float(distance.max()))
            else:
                row.update(channels_valid_diff=0,channels_distance_diff=0,max_distance_abs_m=0.)
            rows_csv.append(row)
        if (i+1)%25==0:
            print(f"{i+1}/{len(plan)} scans",flush=True)
        del observations
    for archive in history.values():
        archive.close()
    write_csv(args.out/"frames.csv",rows_csv)
    write_csv(args.out/"summary.csv",summarize(rows_csv))
    np.savez_compressed(args.out/"predictions.npz",**masks)
    write_json(args.out/"run.json",dict(frames=len(plan),method_scans=len(rows_csv),failures=0,
               process_peak_rss_mib=peak_rss_mib(),mask_order="little-endian packed original ROI rows"))
    print(f"completed {len(plan)} scans, {len(rows_csv)} individual predictions, {args.out}",flush=True)


if __name__=="__main__":
    main()
