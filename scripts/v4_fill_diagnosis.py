"""Distinguish new coverage from interpolation near already represented deleted rows."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from perception_lab.pointcloud.kitti import load_kitti_bin
from v4_geometry_benchmark import save_csv


def summarize_support(original, observed, deleted, generated, tolerance):
    pos = original[deleted,:3]
    near_observed = cKDTree(observed[:,:3]).query(pos)[0] <= tolerance
    near_new = cKDTree(generated[:,:3]).query(pos)[0] <= tolerance
    unsupported = ~near_observed
    return dict(deleted=len(deleted), already_supported=int(near_observed.sum()),
                holes=len(pos)-int(near_observed.sum()), near_new=int(near_new.sum()),
                newly_supported=int((unsupported & near_new).sum()),
                still_missing=int((unsupported & ~near_new).sum()), generated=len(generated),
                generated_far_from_reference=int((cKDTree(original[:,:3]).query(generated[:,:3])[0]>tolerance).sum()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    with (args.run/"input_manifest.csv").open(encoding="utf8",newline="") as f:
        inputs=list(csv.DictReader(f))
    rows=[]
    for frame in inputs:
        original=load_kitti_bin(frame["path"])
        for condition in ("random_dropout","sector_dropout","beam_missing","incomplete_echo"):
            loc=args.run/(frame["sequence"]+"_"+str(frame["frame"]).zfill(6))/condition
            with np.load(loc/"observation.npz") as obs, np.load(loc/"range_fill.npz") as rec:
                metrics=summarize_support(original,obs["points"],obs["deleted_indices"],rec["generated_points"],.2)
                rows.append(dict(sequence=frame["sequence"],frame=frame["frame"],condition=condition,**metrics))
    args.output.mkdir(parents=True,exist_ok=False)
    save_csv(args.output/"frames.csv",rows)
    pooled=[]
    for condition in dict.fromkeys(r["condition"] for r in rows):
        segment=[r for r in rows if r["condition"]==condition]
        counts={k:sum(r[k] for r in segment) for k in metrics}
        pooled.append(dict(condition=condition,frames=len(segment),**counts,
                           new_coverage_of_holes=counts["newly_supported"]/counts["holes"] if counts["holes"] else None))
    save_csv(args.output/"pooled.csv",pooled)
    print(f"{len(rows)} frame cases, {len(pooled)} pooled conditions, tolerance 0.20 m")


if __name__=="__main__":
    main()
