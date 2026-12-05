"""Read only the pilot training/validation/diagnostic drives and frozen predictions."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from perception_lab.learning.ground_data import ground_targets, training_rows
from perception_lab.pointcloud.kitti import load_kitti_bin, load_semantickitti_label
from perception_lab.pointcloud.processing import crop_roi_mask

ROOT = Path(__file__).resolve().parents[1]


def write_csv(path, rows):
    with path.open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def xy_context(xyz):
    """1-m grid density; least-squares dz/dxy from all returns in each well-conditioned cell."""
    xy = xyz[:, :2].astype(np.float64)
    cell = np.floor(xy).astype(np.int64)
    cell -= cell.min(axis=0)
    index = cell[:, 0] * (cell[:, 1].max()+1) + cell[:, 1]
    counts = np.bincount(index)
    weights = np.maximum(counts, 1)
    x, y = xy.T
    z = xyz[:, 2].astype(np.float64)
    def mean(v):
        return np.bincount(index, weights=v) / weights
    mx, my, mz = mean(x), mean(y), mean(z)
    xx, yy, xy_cov = mean(x*x)-mx*mx, mean(y*y)-my*my, mean(x*y)-mx*my
    xz, yz = mean(x*z)-mx*mz, mean(y*z)-my*mz
    det = xx*yy-xy_cov**2
    smallest = 0.5*(xx+yy - np.sqrt((xx-yy)**2+4*xy_cov**2))
    valid = (counts >= 8) & (smallest > 1e-4)
    slope = np.full(len(counts), np.nan)
    a = (yy[valid]*xz[valid] - xy_cov[valid]*yz[valid]) / det[valid]
    b = (xx[valid]*yz[valid] - xy_cov[valid]*xz[valid]) / det[valid]
    slope[valid] = np.degrees(np.arctan(np.hypot(a, b)))
    return counts[index], slope[index]


def bin_values(values, edges):
    ibin = np.searchsorted(edges, values, side="right")
    labels = [f"[{a},{b})" for a,b in zip(["-inf",*edges],[*edges,"inf"])]
    ibin[~np.isfinite(values)] = len(labels)
    return ibin, labels + ["undefined"]


def load_models(directory):
    out = {}
    for name in ("dev_fit.csv", "validation_fit.csv"):
        with (directory/name).open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["condition"] == "raw":
                    out[(r["sequence"],int(r["frame"]))] = json.loads(r["models"])
    return out


def geometric_prediction(xyz, models):
    mask = np.zeros(len(xyz), dtype=bool)
    regions = np.searchsorted([5.,20.], xyz[:,0], side="right")
    for j, segment in enumerate(models):
        p = segment["plane"]
        if p is not None:
            hit = regions == j
            local = xyz[hit].astype(np.float64)
            mask[hit] = np.abs(local[:,0]*p[0]+local[:,1]*p[1]+local[:,2]*p[2]+p[3]) <= 0.10
    return mask


def run(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    config = json.loads((ROOT/"configs/v3_pointnet_ground.json").read_text())
    edges = json.loads((ROOT/"configs/v33_pointnet.json").read_text())["diagnostic_bins"]
    args.out.mkdir(parents=True,exist_ok=False)
    models = load_models(args.ground)
    totals = defaultdict(Counter)
    strata = defaultdict(lambda: np.zeros(6, np.int64))
    sample_rows, frame_errors = [], []
    for split, source_split in (("train","train"),("validation","validation"),("diagnosis","test")):
        for seq, (first,last) in config["splits"][source_split].items():
            assert seq in ("04","07")
            base = args.data/"sequences"/seq
            for frame in range(first,last+1):
                scan = load_kitti_bin(base/"velodyne"/f"{frame:06}.bin")
                labels = load_semantickitti_label(base/"labels"/f"{frame:06}.label",expected_points=len(scan))
                rows = np.flatnonzero(crop_roi_mask(scan,config["roi_min"],config["roi_max"]))
                ids, xyz = labels[rows], scan[rows,:3]
                types, counts = np.unique(ids,return_counts=True)
                totals[split].update(dict(zip(types.tolist(),counts.tolist())))
                if split == "train":
                    for epoch in range(1,config["epochs"]+1):
                        chosen = training_rows(len(rows),config["sample_points"],config["seed"],epoch,(seq,frame))
                        targets = ground_targets(ids[chosen],"expanded")
                        sample_rows.append(dict(epoch=epoch,sequence=seq,frame=frame,n=len(chosen),
                              valid=int((targets>=0).sum()), ground=int((targets==1).sum()),
                              terrain=int((ids[chosen]==72).sum()), frame_terrain=int((ids==72).sum())))
                    continue
                with np.load(args.pilot/"predictions"/f"{seq}_{frame:06}.npz",allow_pickle=False) as data:
                    if not np.array_equal(rows, data["raw_rows"]): raise ValueError("Raw row mismatch")
                    network = np.unpackbits(data["predicted_ground_little_bits"],count=len(rows),bitorder="little").astype(bool)
                geometry = geometric_prediction(xyz,models[(seq,frame)])
                density,slope = xy_context(xyz)
                dims = dict(range_m=np.hypot(xyz[:,0],xyz[:,1]),density_points_m2=density,
                            height_m=xyz[:,2],slope_deg=slope)
                bounds = {"all":(np.zeros(len(rows),int),["all"])}
                bounds.update({k:bin_values(v,edges[k]) for k,v in dims.items()})
                terrain = ids==72
                valid = ~np.isin(ids,[0,1])
                truth = ground_targets(ids,"expanded")==1
                frame_errors.append(dict(split=split,sequence=seq,frame=frame,terrain=int(terrain.sum()),
                    terrain_tp_net=int(np.count_nonzero(terrain&network)),
                    terrain_tp_geom=int(np.count_nonzero(terrain&geometry)),
                    net_ground_fn=int(np.count_nonzero(truth&~network))))
                for dim,(index, bin_names) in bounds.items():
                    for name, pred in (("frozen_pointnet",network),("raw_three",geometry)):
                        for k, selected in enumerate((valid,terrain,terrain&pred,truth,truth&~pred,valid&~truth&pred)):
                            arr=np.bincount(index[selected],minlength=len(bin_names))
                            for bn,number in zip(bin_names,arr): strata[(split,name,dim,bn)][k]+=number
    write_csv(args.out/"class_distribution.csv",[dict(split=s,semantic_id=i,points=n,
           roi_fraction=n/sum(d.values())) for s,d in totals.items() for i,n in sorted(d.items())])
    write_csv(args.out/"training_sampling.csv",sample_rows)
    write_csv(args.out/"frame_errors.csv",frame_errors)
    rows=[]
    for (s,m,dim,b),cnt in strata.items():
        valid, terrain, tp,gt,fn,fp=map(int,cnt)
        rows.append(dict(split=s,method=m,dimension=dim,bin=b,valid=valid,terrain=terrain,terrain_tp=tp,
            terrain_recall=tp/terrain if terrain else None,terrain_miss_rate=1-tp/terrain if terrain else None,
            expanded_truth=gt,expanded_fn=fn,non_ground_fp=fp))
    write_csv(args.out/"strata.csv",rows)
    with (args.pilot/"epochs.csv").open() as f:
        for r in csv.DictReader(f):
            match=[v for v in sample_rows if v["epoch"]==int(r["epoch"])]
            assert sum(v["ground"] for v in match)==int(r["train_ground"])
            assert sum(v["valid"] for v in match)==int(r["train_labelled"])
    fig,axes=plt.subplots(1,2,figsize=(9,3.6),layout="constrained",sharey=True)
    for ax, split in zip(axes,["validation","diagnosis"]):
        for name,style in [("raw_three","s--"),("frozen_pointnet","o-")]:
            rr=[r for r in rows if r["split"]==split and r["method"]==name and r["dimension"]=="range_m" and r["bin"]!="undefined"]
            ax.plot(range(len(rr)),[r["terrain_recall"] for r in rr],style,label=name)
            ax.set_xticks(range(len(rr)),["<10","10–20","20–30","≥30"])
        ax.set(title="04 validation" if split=="validation" else "07 diagnosis",xlabel="Planar range (m)",ylim=(0,1.04))
        ax.legend()
    axes[0].set_ylabel("Terrain recall (true class 72)")
    fig.savefig(args.out/"terrain_recall.png",dpi=150)
    print("source split counts",[(s,sum(c.values()),c[72]) for s,c in totals.items()])
    print("sampling",sum(x["terrain"] for x in sample_rows),sum(x["n"] for x in sample_rows))
    print([r for r in rows if r["dimension"]=="all"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("data","pilot","ground","out"):p.add_argument("--"+key,type=Path,required=True)
    run(p.parse_args())
