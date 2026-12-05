"""Replay three expressly designated development examples from the previous frozen pilot."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np

from perception_lab.evaluation.ground_metrics import ground_counts, ground_scores
from perception_lab.pointcloud.kitti import load_kitti_bin, load_semantickitti_label
from perception_lab.pointcloud.processing import crop_roi_mask
from v33_pointnet_diagnosis import geometric_prediction, load_models


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","pilot","ground","out"):p.add_argument("--"+k,type=Path,required=True)
    args=p.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    with (args.pilot/"per_frame.csv").open(encoding="utf8") as f:
        rows=[r for r in csv.DictReader(f) if r["sequence"]=="07"]
    median=np.median([float(r["iou"]) for r in rows])
    typical=int(min(rows,key=lambda r:abs(float(r["iou"])-median))["frame"])
    keys=(("04",190,"validation example"),("07",typical,"nearest median IoU"),("07",451,"lowest pilot IoU"))
    models=load_models(args.ground)
    fig,axes=plt.subplots(3,3,figsize=(12,8),sharex=True,sharey=True,layout="constrained")
    fig.suptitle("Terrain errors on original ROI rows · frozen pilot and geometry")
    palette=ListedColormap(["#d1d4d6","#006775","#de6b21"])
    norm=BoundaryNorm([-.5,.5,1.5,2.5],3)
    for aa,(seq,frame,label) in zip(axes,keys):
        base=args.data/"sequences"/seq
        scan=load_kitti_bin(base/"velodyne"/f"{frame:06}.bin")
        ids=load_semantickitti_label(base/"labels"/f"{frame:06}.label",expected_points=len(scan))
        raw=np.flatnonzero(crop_roi_mask(scan,[-10,-12,-2.5],[35,12,2]))
        xyz,ids=scan[raw,:3],ids[raw]
        with np.load(args.pilot/"predictions"/f"{seq}_{frame:06}.npz") as saved:
            assert np.array_equal(raw,saved["raw_rows"])
            net=np.unpackbits(saved["predicted_ground_little_bits"],count=len(raw),bitorder="little").astype(bool)
        geom=geometric_prediction(xyz,models[(seq,frame)])
        truth=np.zeros(len(ids),np.uint8);truth[np.isin(ids,[40,44,48,49,60])]=1;truth[ids==72]=2
        plots=[(truth,f"{seq}/{frame:06} · {label}")]
        for pred,name in [(net,"PointNet"),(geom,"Three planes")]:
            terrain=ids==72
            layer=np.zeros(len(ids),np.uint8);layer[terrain&pred]=1;layer[terrain&~pred]=2
            counts=ground_counts(pred,ids,"expanded")
            score=ground_scores(*(counts[k] for k in ("tp","fp","fn")))["iou"]
            rec=(terrain&pred).sum()/max(terrain.sum(),1)
            plots.append((layer,f"{name} · terrain R {rec:.2f} · IoU {score:.2f}"))
        for ax,(layer,title) in zip(aa,plots):
            order=np.argsort(layer,kind="stable")
            ax.scatter(xyz[order,0],xyz[order,1],s=.45,c=layer[order],cmap=palette,norm=norm,
                       linewidths=0,rasterized=True)
            ax.set(aspect="equal",xlim=(-10,35),ylim=(-12,12),title=title)
    axes[0,0].set_ylabel("LiDAR Y (m)")
    for ax in axes[-1]:ax.set_xlabel("LiDAR X (m)")
    fig.supxlabel("Left: other / non-terrain ground / terrain. Middle and right: other / terrain found / terrain missed.\n"
                  "Gray / teal / orange respectively. Only original ROI observations are plotted.",fontsize=10)
    fig.savefig(args.out,dpi=150)
    print("Plotted",keys)


if __name__=="__main__":
    main()
