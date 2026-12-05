"""Summarize all paired frame results and draw the predeclared development example."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from perception_lab.pointcloud.kitti import load_kitti_bin
from v4_geometry_benchmark import save_csv, save_json, fingerprint


def cell(group, key, statistic):
    values = [float(r[key]) for r in group if r[key] != ""]
    return float(statistic(values)) if values else None


def baseline_table(rows, conditions, methods):
    summary = []
    for condition in conditions:
        for method in methods:
            group = [r for r in rows if (r["condition"],r["method"]) == (condition,method)]
            if not group:
                raise ValueError(f"Missing {condition}/{method}")
            fields = ["chamfer_m","precision","recall","f_score","bev_iou","output_points","generated_by_method",
                      "point_retention","original_observed_retention","removed_row_fill_recall","injected_rejection","changed_row_rejection"]
            result = {name:cell(group,name,np.mean) for name in fields}
            result["milliseconds_mean"] = cell(group,"method_ms",np.mean)
            result["milliseconds_median"] = cell(group,"method_ms",np.median)
            result["milliseconds_p95"] = cell(group,"method_ms",lambda x:np.percentile(x,95))
            summary.append(dict(condition=condition,method=method,frames=len(group),**result))
    return summary


def draw_summary(summary, conditions, methods, path):
    fig, axes = plt.subplots(1,2,figsize=(13,5.8),layout="constrained")
    markers = ["o","s","^","X","D"]
    colors = ["#1e293b","#0072b2","#cc6600","#8c4083","#008060"]
    for i, method in enumerate(methods):
        subset = [r for r in summary if r["method"] == method]
        for ax, field in zip(axes,["f_score","bev_iou"]):
            ax.scatter([100*r[field] for r in subset], np.arange(len(conditions))+(i-(len(methods)-1)/2)*.12,
                       color=colors[i%len(colors)],marker=markers[i%len(markers)],label=method,s=36)
    for ax,title in zip(axes,["F-score at 0.20 m (%)","BEV occupancy IoU at 0.25 m (%)"]):
        ax.set(xlabel=title,xlim=(-1,101),yticks=np.arange(len(conditions)),
               yticklabels=[c.replace("_"," ") for c in conditions])
        ax.invert_yaxis()
        ax.grid(axis="x",alpha=.25)
    fig.suptitle(f"Simulated observation changes on KITTI | mean over {summary[0]['frames']} paired scans")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=5,frameon=False)
    fig.savefig(path,dpi=145)
    plt.close(fig)


def draw_example(root, manifest, path):
    chosen = next(r for r in manifest if r["sequence"]=="07" and int(r["frame"])==359)
    raw = load_kitti_bin(chosen["path"])
    folder = root/"07_000359"/"beam_missing"
    with np.load(folder/"observation.npz") as pair:
        observed = pair["points"]
        missing = raw[pair["deleted_indices"]]
    with np.load(folder/"range_fill.npz") as rec:
        generated = rec["generated_points"]
    fig, axes = plt.subplots(1,3,figsize=(13.2,4.1),sharex=True,sharey=True,layout="constrained")
    for ax in axes:
        ax.set(xlim=(0,26),ylim=(-9,9),aspect="equal",xlabel="LiDAR x (m)")
        ax.grid(alpha=.12)
    axes[0].set_ylabel("LiDAR y (m)")
    def plot(ax, points, color, label, size):
        vis=(points[:,0]>=0)&(points[:,0]<=26)&(points[:,1]>=-9)&(points[:,1]<=9)
        ax.scatter(points[vis,0],points[vis,1],s=size,color=color,alpha=.62,linewidths=0,label=label)
    for ax in axes:
        plot(ax, observed, "#777777", "Surviving observation",.24)
    plot(axes[0], missing, "#0072b2","Deleted reference rows",.48)
    plot(axes[2], generated, "#bc5100","Newly estimated points",.58)
    for ax,title in zip(axes,["Clean scan with selected beams","After simulated beam deletion","After gated range interpolation"]):
        ax.set_title(title,fontsize=10)
        ax.legend(loc="upper right",fontsize=7,markerscale=4,framealpha=.9)
    fig.suptitle("KITTI 07/000359 | identical BEV crop, inference used observations only")
    fig.savefig(path,dpi=155)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    config=json.loads((args.run/"protocol.json").read_text())["config"]
    with (args.run/"scores.csv").open(newline="",encoding="utf8") as f:
        rows=list(csv.DictReader(f))
    with (args.run/"input_manifest.csv").open(newline="",encoding="utf8") as f:
        manifest=list(csv.DictReader(f))
    args.output.mkdir(parents=True,exist_ok=False)
    summary=baseline_table(rows,config["conditions"],config["methods"])
    save_csv(args.output/"by_condition_method.csv",summary)
    draw_summary(summary,config["conditions"],config["methods"],args.output/"paired_geometry.png")
    if (any(r["sequence"]=="07" and int(r["frame"])==359 for r in manifest)
            and "beam_missing" in config["conditions"] and "range_fill" in config["methods"]):
        draw_example(args.run,manifest,args.output/"07_000359_beams.png")
    info={}
    for path in args.output.glob("*.png"):
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            info[path.name]=dict(width=im.width,height=im.height,sha256=fingerprint(path))
    save_json(args.output/"figures.json",info)
    print(f"{len(summary)} groups; {len(info)} verified figures")


if __name__=="__main__":
    main()
