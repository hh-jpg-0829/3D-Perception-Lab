"""Export timings, paired failed detections and figures from a completed V4 R2 run."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image


def read_csv(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def detector_timings(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["condition"],row["method"]].append(row)
    result = []
    for (cond, method), observations in groups.items():
        ok = [x for x in observations if x["status"]=="ok"]
        row = dict(condition=cond, method=method, requested=len(observations), failed=len(observations)-len(ok))
        for name in ("read_ms", "simulated_corruption_ms", "recovery_ms", "detector_ms", "e2e_ms"):
            values = np.array([float(x[name]) for x in ok])
            for label, value in zip(("mean","median","p95"),(np.mean(values),np.median(values),np.percentile(values,95))):
                row[name+"_"+label] = float(value)
        for name in ("peak_allocated_bytes","peak_reserved_bytes"):
            row[name.replace("bytes","MiB")] = max(int(x[name]) for x in ok)/(1024**2)
        result.append(row)
    return result


def plot_ap(ap_rows, target, frame_count=120):
    classes = ("Car", "Pedestrian", "Cyclist")
    rows = [x for x in ap_rows if x["metric"]=="3d" and x["difficulty"]=="moderate"]
    keys = list(dict.fromkeys((x["condition"], x["method"]) for x in rows))
    values = {(x["condition"],x["method"],x["category"]):float(x["ap_r40_percent"]) for x in rows}
    array = np.array([[values[condition, method, cls] for cls in classes] for condition, method in keys])
    fig, ax = plt.subplots(figsize=(8,8),layout="constrained")
    colors = ax.imshow(array, vmin=0,vmax=100,aspect="auto",cmap="viridis")
    ax.set_xticks(range(3),classes)
    ax.set_yticks(range(len(keys)), [f"{c}  /  {m}" for c,m in keys])
    ax.set_title(f"PointPillars on {frame_count:,} fixed KITTI Object val scans\nModerate 3D AP_R40 (%)")
    for y, x in np.ndindex(array.shape):
        value = array[y,x]
        ax.text(x,y,f"{value:.1f}",ha="center",va="center",color="black" if value>52 else "white")
    fig.colorbar(colors,ax=ax,shrink=.8,label="AP_R40 (%)")
    fig.savefig(target,dpi=150)
    plt.close(fig)


def paired_failures(rows):
    records = {(r["frame"],r["condition"],r["method"],r["category"],int(r["gt_index"])):r for r in rows}
    differences = []
    for key, row in records.items():
        frame, condition, method, category, index = key
        if method == "no_processing":
            continue
        reference = records.get((frame, condition, "no_processing", category, index))
        if reference is None or reference["hit"] == row["hit"]:
            continue
        differences.append(dict(frame=frame,condition=condition,method=method,category=category,gt_index=index,
            unprocessed_hit=int(reference["hit"]),processed_hit=int(row["hit"]),
            camera_z_m=float(row["camera_z_m"]),clean_inbox_points=int(row["clean_inbox_points"])))
    return differences


def plot_failure(run, training, changes, out):
    losses = defaultdict(list)
    for row in changes:
        if row["method"]=="range_fill" and row["unprocessed_hit"]==1:
            losses[row["condition"],row["frame"]].append(row)
    if not losses:
        return None
    condition, frame = sorted(losses, key=lambda k:(-len(losses[k]), k))[0]
    chosen = losses[condition, frame]
    preds = pickle.loads((run/"observations"/frame/"predictions.pkl").read_bytes())
    gt_lines = (training/"label_2"/(frame+".txt")).read_text().splitlines()
    with Image.open(training/"image_2"/(frame+".png")) as im:
        rgb = np.asarray(im.convert("RGB"))
    fig, axes = plt.subplots(2,1,figsize=(12,7.4),layout="constrained")
    for ax, method in zip(axes,("no_processing","range_fill")):
        ax.imshow(rgb)
        pred = preds[condition+"_"+method]
        for bbox, name, conf in zip(pred["bbox"],pred["name"],pred["score"]):
            l,t,r,b = bbox
            ax.add_patch(Rectangle((l,t),r-l,b-t,fill=False,ec="#55c8ff",lw=.9))
        for row in chosen:
            l,t,r,b = map(float,gt_lines[row["gt_index"]].split()[4:8])
            ax.add_patch(Rectangle((l,t),r-l,b-t,fill=False,ec="yellow",lw=2,ls="--"))
            ax.text(l,max(8,t-4),str(row["gt_index"]),c="yellow",fontsize=8,backgroundcolor="black")
        ax.set_xlim(0,rgb.shape[1]); ax.set_ylim(rgb.shape[0],0); ax.set_axis_off()
        ax.set_title(f"{frame}   {condition} / {method}   |   all predictions (blue), lost GT (yellow dashed)")
    fig.savefig(out/"paired_failure.png",dpi=145)
    plt.close(fig)
    return dict(frame=frame, condition=condition, method="range_fill", count=len(chosen), objects=chosen,
                selection="maximum count of 1 -> 0 Moderate matched GT versus the same corrupted input, then lexical condition/frame")


def main(run, scores, out, training):
    out.mkdir(parents=True,exist_ok=False)
    rows = read_csv(run/"frames.csv")
    times = detector_timings(rows)
    write_csv(out/"latency.csv", times)
    ap = read_csv(scores/"ap_r40.csv")
    plot_ap(ap, out/"moderate_ap.png")
    changes = paired_failures(read_csv(scores/"gt_outcomes.csv"))
    if changes:
        write_csv(out/"paired_gt_changes.csv", changes)
    example = plot_failure(run, training, changes, out)
    figs = {}
    for path in sorted(out.glob("*.png")):
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            figs[path.name] = im.size
    (out/"summary.json").write_text(json.dumps(dict(figure_sizes=figs, example=example,
          count_changed_gt= len(changes), archive= str(run), valid_frame_branch_rows=len(rows)), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run","scores","out","training"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    main(args.run,args.scores,args.out,args.training)
