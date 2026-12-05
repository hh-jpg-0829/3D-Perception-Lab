"""Development-only lateral road profiles and semantic diagnostic planes on frozen problem frames."""
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from perception_lab.pointcloud.ground import segment_ground_piecewise
from perception_lab.pointcloud.kitti import load_kitti_bin, load_semantickitti_label
from perception_lab.pointcloud.processing import crop_roi_mask


def table(path, rows):
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main(data, output):
    output.mkdir(parents=True, exist_ok=False)
    profiles, planes = [], []
    cases = [("04", 0), ("04", 113), ("07", 393), ("07", 451), ("07", 452)]
    fig, axes = plt.subplots(len(cases), 1, figsize=(9, 11), sharex=True, layout="constrained")
    for axis, (seq, frame) in zip(axes, cases, strict=True):
        folder = data / "sequences" / seq
        scan = load_kitti_bin(folder / "velodyne" / f"{frame:06}.bin")
        labels = load_semantickitti_label(folder / "labels" / f"{frame:06}.label", expected_points=len(scan))
        keep = crop_roi_mask(scan, [-10,-12,-2.5], [35,12,2])
        xyz, ids = scan[keep, :3].astype(float), labels[keep]
        model = segment_ground_piecewise(xyz)[0][0].plane
        select = xyz[:,0] < 5
        xyz, ids = xyz[select], ids[select]
        for name, cls, color in [("road",40,"#006592"),("sidewalk",48,"#ad5200"),("terrain",72,"#00795b")]:
            z_profile = []
            for y in range(-12, 12):
                points = xyz[(ids == cls) & (xyz[:,1] >= y) & ((xyz[:,1] <= y+1) if y==11 else (xyz[:,1] < y+1))]
                z = points[:,2]
                quant = np.percentile(z,[10,50,90]) if len(z) else [None]*3
                profiles.append(dict(sequence=seq,frame=frame,category=name,y_min_m=y,count=len(z),
                                     density_points_per_m2=len(z)/15,z_p10_m=quant[0],z_median_m=quant[1],z_p90_m=quant[2]))
                z_profile.append(quant[1])
            axis.plot(np.arange(-11.5,12), z_profile, marker=".",label=name,color=color)
            for side,region in [("left",xyz[:,1]>=0),("right",xyz[:,1]<0)]:
                pts=xyz[region & (ids==cls)]
                values=dict(nx=None,ny=None,nz=None,cross_slope_deg=None,own_abs_residual_med_m=None,
                            raw3_abs_residual_med_m=None)
                if len(pts)>=30:
                    _,_,axes3=np.linalg.svd(pts-pts.mean(axis=0),full_matrices=False)
                    normal=axes3[-1] * (1 if axes3[-1,2]>=0 else -1)
                    values.update(nx=normal[0],ny=normal[1],nz=normal[2],
                                  cross_slope_deg=np.degrees(np.arctan2(-normal[1],normal[2])),
                                  own_abs_residual_med_m=np.median(abs((pts-pts.mean(axis=0)) @ normal)))
                    if model is not None:
                        values["raw3_abs_residual_med_m"]=np.median(abs(pts@model[:3]+model[3]))
                planes.append(dict(sequence=seq,frame=frame,category=name,side=side,points=len(pts),**values))
        axis.set(title=f"{seq}/{frame:06}  |  near range",ylabel="Median Z (m)")
    axes[0].legend(ncols=3)
    axes[-1].set_xlabel("LiDAR lateral Y (m) · 1 m bins")
    fig.savefig(output/"profiles.png",dpi=145)
    plt.close(fig)
    table(output/"profiles.csv",profiles)
    table(output/"planes.csv",planes)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    main(args.data,args.output)
