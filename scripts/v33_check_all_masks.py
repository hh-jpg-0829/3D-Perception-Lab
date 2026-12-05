"""Recompute every formal segmentation confusion matrix from the saved predictions."""

import argparse
from collections import Counter
import csv
from itertools import groupby
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_v33_frozen_results import GROUND, NETWORK, SUBSETS, observed_roi, require, unpack


def frame_rows(stream):
    for frame, rows in groupby(csv.DictReader(stream), lambda r: int(r["frame"])):
        yield frame, {(r["method"], int(r["train_seed"]), r["subset"], r["definition"]): r for r in rows}


def category_indices(labels, x):
    # Background, ignored, strict-road, terrain, sidewalk and other-ground are disjoint.
    labels_to_groups = np.zeros(65536, dtype=np.uint8)
    labels_to_groups[[0,1]] = 1
    labels_to_groups[[40,44,60]] = 2
    labels_to_groups[[72,48,49]] = (3,4,5)
    region = (x >= 5).astype(np.intp) + (x >= 20)
    return 6 * region + labels_to_groups[labels]


def confirm_rows(pred, group, total, reported, method, model_seed):
    yes = np.bincount(group[pred], minlength=18).reshape(3,6)
    for zone, y, n in zip(SUBSETS, (yes.sum(0),*yes), (total.sum(0),*total), strict=True):
        predicted = y.sum()-y[1]
        valid = n.sum()-n[1]
        for definition, positives in (("strict",slice(2,3)),("expanded",slice(2,6))):
            tp, gt = y[positives].sum(), n[positives].sum()
            fp, fn = predicted-tp, gt-tp
            calculated = dict(tp=tp,fp=fp,fn=fn,tn=valid-tp-fp-fn,ignored=n[1],
                              terrain_tp=y[3],terrain_n=n[3],sidewalk_tp=y[4],sidewalk_n=n[4])
            row=reported.pop((method,model_seed,zone,definition))
            require(all(int(row[k])==v for k,v in calculated.items()), f"Mask/count disagreement {row['sequence']}/{row['frame']}/{method}/{model_seed}/{zone}/{definition}")


def case_readback(data, ground, network, seq, bounds, cond, seed, roi_limits, stats):
    case=f"{seq}_{cond}_{seed}"
    folder=data/"sequences"/seq
    with (ground/(case+".csv")).open(encoding="utf8",newline="") as gs, \
            (network/case/"per_frame.csv").open(encoding="utf8",newline="") as ns, \
            ZipFile(ground/(case+"_predictions.zip")) as g, np.load(network/case/"predictions.npz") as n:
        for frame,(gf,geometry),(nf,learned) in zip(range(bounds[0],bounds[1]+1),frame_rows(gs),frame_rows(ns),strict=True):
            require(frame==gf==nf, f"Wrong frame order at {case}/{frame}")
            raw=np.fromfile(folder/"velodyne"/f"{frame:06}.bin",dtype="<f4").reshape(-1,4)
            rows,x=observed_roi(raw,seq,frame,cond,seed,roi_limits)
            truth=np.fromfile(folder/"labels"/f"{frame:06}.label",dtype="<u4")[rows] & 65535
            group=category_indices(truth,x)
            qty=np.bincount(group,minlength=18).reshape(3,6)
            for method,tseed in [(m,0) for m in GROUND]+NETWORK:
                bits=(np.frombuffer(g.read(f"{frame:06}/{method}.bits"),dtype=np.uint8)
                      if tseed==0 else n[f"{frame:06}_{method}_{tseed}"])
                confirm_rows(unpack(bits,len(rows)),group,qty,geometry if tseed==0 else learned,method,tseed)
                stats["binary_masks"]+=1
                stats["csv_confusion_matrices"]+=8
            require(not (geometry or learned),f"Unexpected method/region/seed {case}/{frame}")
            stats["evaluation_point_decisions"]+=len(rows)*(len(GROUND)+len(NETWORK))
            stats["shared_observations"]+=1


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("data","ground","network","output"):
        p.add_argument("--"+arg,type=Path,required=True)
    a=p.parse_args()
    repo=Path(__file__).resolve().parents[1]
    protocol=json.loads((repo/"configs/v33_evaluation.json").read_bytes())
    scope=json.loads((repo/"configs/v33_data_scope.json").read_bytes())["sequences"]
    stats=Counter()
    for seq,s in scope.items():
        for cond in protocol["conditions"]:
            for seed in ([0] if cond=="clean" else protocol["perturbation_seeds"]):
                case_readback(a.data,a.ground,a.network,seq,s["scans"],cond,seed,protocol["bounds_m"],stats)
                print(seq,cond,seed,"complete",flush=True)
    with a.output.open("x",encoding="utf8") as f:
        json.dump({"status":"ALL_SAVED_ROI_MASK_COUNTS_MATCH","counts":dict(stats),
                   "definitions":["strict","expanded"],"zones":SUBSETS,
                   "unit":"Repeated decisions on shared points include models, conditions and seeds."},f,indent=2)
