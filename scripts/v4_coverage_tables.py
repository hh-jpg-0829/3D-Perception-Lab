"""Merge full-set metrics, verify method coverage and export paired effects without training."""
import argparse
import csv
import json
import os
from pathlib import Path
import pickle

import numpy as np
from PIL import Image
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from v4_detector_report import paired_failures, plot_ap
from v4_geometry_benchmark import save_csv,save_json,fingerprint

METHODS=("no_processing","sor","ror","range_fill")
CONDITIONS=("clean","beam_missing","outlier_injection","cross_talk","incomplete_echo")


def read(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def uniquely_keyed(rows,keys,expected):
    result={tuple(r[k] for k in keys):r for r in rows}
    if len(rows)!=len(result) or set(result)!=set(expected):
        raise ValueError(f"Missing or duplicate rows for {keys}")
    return result


def export_loss_example(root, out, training, changes):
    """Illustrate the highest count of lost common-evaluable GT, with fixed lexical tie break."""
    losses={}
    for r in changes:
        if r["method"]=="range_fill" and r["unprocessed_hit"]==1:
            losses.setdefault((r["condition"],r["frame"]),[]).append(r)
    if not losses:
        return None
    condition,frame=min(losses,key=lambda k:(-len(losses[k]),k))
    chosen=losses[condition,frame]
    gt=(training/"label_2"/(frame+".txt")).read_text().splitlines()
    with Image.open(training/"image_2"/(frame+".png")) as im:
        rgb=np.asarray(im.convert("RGB"))
    folder=root/("r2/full_run" if condition=="cross_talk" else "detection_coverage")
    fig,axes=plt.subplots(2,1,figsize=(12,7.5),layout="constrained")
    for ax,method in zip(axes,("no_processing","range_fill")):
        with (folder/(condition+"_"+method+".pkl")).open("rb") as f:
            anno=next(r for r in pickle.load(f) if r["frame_id"]==frame)
        ax.imshow(rgb)
        for left,top,right,bottom in anno["bbox"]:
            ax.add_patch(Rectangle((left,top),right-left,bottom-top,fill=False,ec="#56b4e9",lw=.9))
        for row in chosen:
            left,top,right,bottom=map(float,gt[row["gt_index"]].split()[4:8])
            ax.add_patch(Rectangle((left,top),right-left,bottom-top,fill=False,ec="#ffd400",lw=2,ls="--"))
        ax.set(xlim=(0,rgb.shape[1]),ylim=(rgb.shape[0],0))
        ax.set_axis_off()
        ax.set_title(f"Object/{frame}   {condition} / {method}   |   predicted boxes (blue), lost GT (dashed yellow)")
    fig.savefig(out/"full_failure.png",dpi=145)
    plt.close(fig)
    return dict(condition=condition,frame=frame,method="range_fill",objects=chosen,
                rule="most paired hit-to-miss changes after range_fill, then condition/frame ascending")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--training",type=Path,default=Path(os.environ.get("PERCEPTION_STORE", Path(__file__).resolve().parents[1])) / "data/kitti_object_val_v35/training")
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    primary=args.root/"r2/full_scores"
    supplement=args.root/"coverage_scores"
    spec=[(c,m) for c in CONDITIONS for m in (("no_processing",) if c=="clean" else METHODS)]
    classes=("Car","Pedestrian","Cyclist")
    ap=[*read(primary/"ap_r40.csv"),*read(supplement/"ap_r40.csv")]
    keys=("condition","method","category","metric","difficulty")
    expected=[(*s,cls,metric,d) for s in spec for cls in classes for metric in ("3d","bev") for d in ("easy","moderate","hard")]
    scores=uniquely_keyed(ap,keys,expected)
    ordered=[scores[k] for k in expected]
    save_csv(args.output/"all_ap_r40.csv",ordered)
    plot_ap(ordered,args.output/"full_moderate_ap.png",frame_count=3769)
    obscores=[]
    for r in ordered:
        c,m,cls,metric,d=[r[k] for k in keys]
        v=float(r["ap_r40_percent"])
        base=float(scores[c,"no_processing",cls,metric,d]["ap_r40_percent"])
        clean=float(scores["clean","no_processing",cls,metric,d]["ap_r40_percent"])
        obscores.append(dict(condition=c,method=m,category=cls,metric=metric,difficulty=d,ap_percent=v,
                             change_vs_corrupted_pp=v-base,change_vs_clean_pp=v-clean))
    save_csv(args.output/"paired_ap_deltas.csv",obscores)
    for name,groups in (("operating_points",None),("strata",("near","far","sparse","dense"))):
        data=[*read(primary/(name+".csv")),*read(supplement/(name+".csv"))]
        key=("condition","method","category")
        want=[(*s,cls) for s in spec for cls in classes]
        if groups is not None:
            key+=("group",)
            want=[(*k,g) for k in want for g in groups]
        idx=uniquely_keyed(data,key,want)
        save_csv(args.output/(name+".csv"),[idx[k] for k in want])
    runtime=[]
    for scope,source in (("registered_cross_talk",args.root/"r2/full_run/fresh_frames.csv"),
                         ("post_pilot_all_remaining",args.root/"detection_coverage/fresh_frames.csv")):
        rows=read(source)
        for c,m in dict.fromkeys((r["condition"],r["method"]) for r in rows):
            batch=[r for r in rows if (r["condition"],r["method"])==(c,m)]
            if len(batch)!=3649 or len(set(r["frame"] for r in batch))!=3649 or any(r["status"]!="ok" for r in batch):
                raise ValueError(f"Incomplete timing ledger for {c}/{m}")
            row=dict(scope=scope,condition=c,method=m,new_frames=len(batch))
            for field in ("read_ms","recovery_ms","model_nms_ms","detector_ms","e2e_ms"):
                v=np.array([float(r[field]) for r in batch])
                row.update({field+"_mean":v.mean(),field+"_median":np.median(v),field+"_p95":np.percentile(v,95)})
            for field in ("allocated","reserved"):
                row["peak_"+field+"_MiB"]=max(int(r["peak_"+field+"_bytes"]) for r in batch)/(1024**2)
            runtime.append(row)
    save_csv(args.output/"all_fresh_latency.csv",runtime)
    changes=[]
    for score_dir in (primary,supplement):
        changes.extend(paired_failures(read(score_dir/"gt_outcomes.csv")))
    if changes:
        save_csv(args.output/"common_gt_changes.csv",changes)
    failure=export_loss_example(args.root,args.output,args.training,changes)
    save_json(args.output/"receipt.json",dict(frames=3769,branches=len(spec),ap_rows=len(ap),new_latency_groups=len(runtime),
              common_evaluable_gt_changes=len(changes),failure_example=failure,
              primary_ap_sha256=fingerprint(primary/"ap_r40.csv"),
              supplementary_ap_sha256=fingerprint(supplement/"ap_r40.csv")))


if __name__=="__main__":
    main()
