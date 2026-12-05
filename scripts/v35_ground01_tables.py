"""Summarize frozen ground predictions, with separate training and corruption replication units."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from v35_ground01 import csv_rows, save_rows, write_json, sha


METRICS=("expanded_micro_iou","expanded_macro_iou","strict_micro_iou","strict_macro_iou",
         "terrain_recall","expanded_fpr","expanded_precision","expanded_recall",
         "class40_recall","class44_recall","class48_recall","class49_recall","class60_recall")


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out",type=Path,required=True)
    out=a.parse_args().out
    folder=out/"tables"
    folder.mkdir()
    groups=defaultdict(list)
    for row in csv_rows(out/"results/per_run.csv"):
        groups[row["method"],row["condition"],row["scope"],row["support"]].append(row)
    summary=[]
    for (method,condition,scope,support),records in groups.items():
        seeds=sorted({r["train_seed"] for r in records})
        perturb=sorted({r["perturb_seed"] for r in records})
        row=dict(method=method,condition=condition,scope=scope,support=support,
                 train_seeds=len(seeds),perturb_seeds=len(perturb),frames_per_run=600,
                 failed_predictions=sum(int(r["failures"]) for r in records))
        for metric in (*METRICS,"mean_ms","median_ms","p95_ms"):
            # First average corruption replications within a fixed training seed.
            values=[]
            for seed in seeds:
                observed=[float(r[metric]) for r in records if r["train_seed"]==seed and r[metric]!=""]
                if observed:
                    values.append(mean(observed))
            row[metric]=mean(values) if values else None
            row[metric+"_train_sd"]=stdev(values) if len(values)>1 else None
            row[metric+"_valid_train_seeds"]=len(values)
        summary.append(row)
    save_rows(folder/"by_method.csv",summary)
    by_key={(r["method"],r["condition"],r["scope"],r["support"]):r for r in summary}
    methods=("P0","P3_1x","P3_2x","P3_4x","raw3","patchworkpp")
    full=[by_key[m,"clean","all","observed"] for m in methods]

    # This is a descriptive secondary analysis after the entire score table exists.
    frame_values=defaultdict(dict)
    with (out/"results/frames.csv").open(encoding="utf8",newline="") as stream:
        for r in csv.DictReader(stream):
            if (r["condition"]=="clean" and r["support"]=="observed" and r["scope"]=="all"
                    and r["method"] in ("P3_1x","P3_2x")):
                frame_values[int(r["frame"]),int(r["train_seed"])][r["method"]]=float(r["expanded_iou"])
    paired=[]
    for frame in range(600):
        vals=[frame_values[frame,s] for s in (20261127,20261128,20261129)]
        base=mean(v["P3_1x"] for v in vals)
        cand=mean(v["P3_2x"] for v in vals)
        paired.append(dict(frame=frame,base_iou=base,candidate_iou=cand,change_pp=100*(cand-base)))
    save_rows(folder/"paired_clean_frames.csv",paired)

    fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout="constrained",gridspec_kw={"width_ratios":[1,1.5]})
    markers=["o","^","D","s","v","X"]
    colors=["#747474","#0072B2","#D55E00","#009E73","#78529C","#171717"]
    for label,r,marker,color in zip(methods,full,markers,colors,strict=True):
        axes[0].scatter(100*r["expanded_fpr"],100*r["terrain_recall"],marker=marker,c=color,s=70,label=label)
    axes[0].set(xlabel="Non-ground false-positive rate (%)",ylabel="Terrain recall (%)",
                title="A   Accuracy trade-off",ylim=(0,102),xlim=(0,max(r["expanded_fpr"] for r in full)*108))
    axes[0].legend(ncols=2,fontsize=8)
    deltas=[r["change_pp"] for r in paired]
    axes[1].plot(range(600),deltas,lw=1.1,color="#0072B2")
    axes[1].axhline(0,lw=.8,color="black",linestyle="--")
    axes[1].set(xlabel="KITTI 01 frame",ylabel="Expanded IoU change (percentage points)",
                title="B   P3 2x minus P3 1x",xlim=(0,599))
    for ax in axes:
        ax.grid(True,alpha=.2)
    fig.suptitle("KITTI 01 external replication | 600 consecutive clean scans",fontweight="bold")
    fig.savefig(folder/"clean_comparison.png",dpi=160)
    plt.close(fig)
    p=by_key["P3_2x","clean","all","observed"]
    b=by_key["P3_1x","clean","all","observed"]
    best=max(paired,key=lambda r:r["change_pp"])
    worst=min(paired,key=lambda r:r["change_pp"])
    with Image.open(folder/"clean_comparison.png") as im:
        im.verify()
    write_json(folder/"evidence.json",dict(fpr_limit=b["expanded_fpr"]*1.25,
               candidate_fpr=p["expanded_fpr"],within_budget=p["expanded_fpr"]<=b["expanded_fpr"]*1.25,
               best_frame=best,worst_frame=worst,positive_frames=sum(v>0 for v in deltas),
               negative_frames=sum(v<0 for v in deltas),equal_frames=sum(v==0 for v in deltas),
               results_sha256=sha(out/"results/per_run.csv"),figure_sha256=sha(folder/"clean_comparison.png"),
               metric_aggregation="Equal training seeds, after equal corruption seeds within condition. Timing only fixed representative network seed. SD measures training randomness. Dataset is one contiguous drive."))


if __name__=="__main__":
    main()
