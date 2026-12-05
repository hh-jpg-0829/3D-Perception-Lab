"""Aggregate all development seeds; display every seed and retain the denominator."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from perception_lab.evaluation.ground_metrics import ground_scores


def read(path):
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def write(path,rows):
    with path.open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


def summarize(frame_rows,definition):
    def total(k):return sum(int(r[k]) for r in frame_rows)
    scores=ground_scores(*(total(f"{definition}_{k}") for k in ("tp","fp","fn")))
    iou=[ground_scores(*(int(r[f"{definition}_{k}"]) for k in ("tp","fp","fn")))["iou"] for r in frame_rows]
    time=[float(r["network_ms"]) for r in frame_rows]
    return dict(frames=len(frame_rows),**scores,macro_iou=np.mean([v for v in iou if v is not None]),
                terrain_recall=total("terrain_tp")/total("terrain"),false_positives=total(f"{definition}_fp"),
                timed_forward_mean_ms=np.mean(time),timed_forward_median_ms=np.median(time),
                timed_forward_p95_ms=np.percentile(time,95))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("run","out"):p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    selection=json.loads((args.run/"selection.json").read_text())
    individual=[]
    for d in sorted(args.run.glob("P*_*")):
        run=json.loads((d/"result.json").read_text())
        rows=read(d/"per_frame.csv")
        for split in ("validation","diagnosis"):
            selected=[r for r in rows if r["split"]==split]
            for definition in ("expanded","strict"):
                individual.append(dict(method=run["variant"],train_seed=run["seed"],split=split,
                    definition=definition,**summarize(selected,definition)))
    write(args.out/"per_seed.csv",individual)
    groups=defaultdict(list)
    for r in individual:groups[(r["method"], r["split"], r["definition"])].append(r)
    averaged=[]
    for (variant,split,d),group in groups.items():
        row=dict(method=variant,split=split,definition=d,frames_per_seed=group[0]["frames"],seeds=len(group))
        for m in ("precision","recall","iou","macro_iou","terrain_recall","false_positives",
                  "timed_forward_mean_ms","timed_forward_median_ms","timed_forward_p95_ms"):
            arr=[r[m] for r in group]
            row[m+"_mean"]=np.mean(arr);row[m+"_sd"]=np.std(arr,ddof=1)
        averaged.append(row)
    write(args.out/"ablation_summary.csv",averaged)
    fig,axes=plt.subplots(1,2,figsize=(8,3.7),layout="constrained",sharey=True)
    colors=["#005a72","#ae4d19","#34434b"]
    for ax,split in zip(axes,["validation","diagnosis"]):
        for i,seed in enumerate(sorted({r["train_seed"] for r in individual})):
            values=[r["iou"] for r in individual if r["definition"]=="expanded" and r["split"]==split and r["train_seed"]==seed]
            ax.plot(range(4),values,marker=["o","s","^"][i],linestyle=["-","--",":"][i],color=colors[i],label=str(seed))
        ax.set(xticks=range(4),xticklabels=["P0","P1","P2","P3"],ylim=(0.5,1.0),
               title="04 validation · 81 frames" if split=="validation" else "07 development · 150 frames")
        ax.grid(axis="y",alpha=.2)
        ax.legend(title="Training seed",fontsize=8)
    axes[0].set_ylabel("Expanded ground micro-IoU")
    fig.savefig(args.out/"ablation_seeds.png",dpi=160)
    print("selected:",selection["candidate"])
    for r in averaged:
        if r["definition"]=="expanded":
            print(r["method"],r["split"],*[round(r[k],5) for k in ("iou_mean","iou_sd","terrain_recall_mean","precision_mean","recall_mean")])


if __name__=="__main__":
    main()
