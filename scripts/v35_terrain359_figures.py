"""Draw common-view evidence for the five archived observations of KITTI 07/000359."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

from perception_lab.evaluation.ground_metrics import GROUND_IDS
from v34_robo3d import load_table
from v34_robo3d_results import align_rows


GROUND = "#0072b2"
NON_GROUND = "#a2a4a6"
MISSED = "#c24618"
RECOVERED = "#008461"
SEED = 20261128


def cloud(ax, xyz, norm):
    return ax.scatter(xyz[:, 0], xyz[:, 1], c=xyz[:, 2], cmap="viridis", norm=norm,
                      linewidths=0, s=.6, rasterized=True)


def dots(ax, xyz, selected, color, size=.8, marker="o"):
    ax.scatter(xyz[selected, 0], xyz[selected, 1], s=size, c=color, marker=marker,
               linewidths=0, rasterized=True)


def binary(ax, xyz, valid, positive):
    dots(ax, xyz, valid & ~positive, NON_GROUND)
    dots(ax, xyz, valid & positive, GROUND)


def case_figure(out, case, scan, ids, raw_rows, raw_pred, data, norm):
    rows = data["roi_original_rows"]
    xyz, labels = scan[rows], ids[rows]
    terrain = labels == 72
    valid = ~np.isin(labels, [0, 1])
    positions = align_rows(raw_rows, rows)
    current = data[f"P3w2_{SEED}"]
    baseline = raw_pred[positions]
    fig, axes = plt.subplots(3, 3, figsize=(12, 8), sharex=True, sharey=True, layout="constrained")
    titles = ["Clean ROI  /  height", "Observed ROI  /  height", "Ground truth  /  expanded ground",
              "P0 1x", "P3 1x", "P3 2x", "Patchwork++", "Ground truth  /  terrain only",
              "P3 2x  /  changes on terrain"]
    clean = scan[raw_rows]
    cloud(axes.flat[0], clean, norm)
    artist = cloud(axes.flat[1], xyz, norm)
    fig.colorbar(artist, ax=axes[0, :2].tolist(), shrink=.7, label="z (m)", location="bottom", pad=.02)
    binary(axes.flat[2], xyz, valid, np.isin(labels, GROUND_IDS["expanded"]))
    for ax, name in zip(axes.flat[3:7], [f"P0_{SEED}", f"P3w1_{SEED}", f"P3w2_{SEED}", "Patchwork"]):
        binary(ax, xyz, valid, data[name])
    dots(axes.flat[7],xyz,valid & ~terrain,NON_GROUND)
    dots(axes.flat[7],xyz,terrain,"#7a5195",size=1)
    dots(axes.flat[8],xyz,valid,NON_GROUND,size=.3)
    dots(axes.flat[8],xyz,terrain & baseline & ~current,MISSED,size=3,marker="v")
    dots(axes.flat[8],xyz,terrain & ~baseline & current,RECOVERED,size=3,marker="^")
    for ax, title in zip(axes.flat, titles):
        ax.set(title=title, xlim=(-10,35), ylim=(-12,12), aspect="equal")
        ax.tick_params(labelsize=8)
    for ax in axes[-1,:]:
        ax.set_xlabel("LiDAR x (m)")
    for ax in axes[:,0]:
        ax.set_ylabel("LiDAR y (m)")
    fig.suptitle(f"KITTI 07/000359  |  {case[3:]}  |  network seed {SEED}\n"
                 "Blue ground, grey non-ground. Terrain-only panel in purple. Last panel compares the same surviving rows.",
                 fontsize=12)
    handles = [Line2D([],[],color=color,marker=marker,ls="",label=label) for color,marker,label in
               ((MISSED,"v","newly missed"), (RECOVERED,"^","recovered"))]
    axes.flat[8].legend(handles=handles, fontsize=7, loc="upper right")
    dest = out/(case+".png")
    fig.savefig(dest, dpi=155, facecolor="white")
    plt.close(fig)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    out = args.root/"figures"
    out.mkdir(exist_ok=False)
    norm = Normalize(-2.5,2)
    with np.load(args.root/"original.npz", allow_pickle=False) as original:
        scan, labels, roi = (original[k] for k in ("xyzi", "semantic_id", "roi"))
    with np.load(args.root/"07_clean_0.npz", allow_pickle=False) as clean:
        base_pred = clean[f"P3w2_{SEED}"]
    limit = 10*np.ceil(np.max(np.abs(scan[:, :2]))/10)
    fig, axes = plt.subplots(2,3,figsize=(12,7),sharex=True,sharey=True,layout="constrained")
    full_norm = Normalize(float(scan[:,2].min()),float(scan[:,2].max()))
    paths = []
    for ax, item in zip(axes.flat, load_table(args.root/"support.csv")):
        key = "_".join(("07", item["condition"],item["perturb_seed"]))
        with np.load(args.root/(key+".npz"), allow_pickle=False) as data:
            paths.append(case_figure(out,key,scan,labels,roi,base_pred,data,norm))
            retained = scan[data["raw_survivors"]]
            art = cloud(ax, retained, full_norm)
        ax.set(title=f"{key[3:]}\n{len(retained):,} points", xlim=(-limit,limit),ylim=(-limit,limit),
               aspect="equal",xlabel="LiDAR x (m)",ylabel="LiDAR y (m)")
    axes.flat[-1].set_visible(False)
    fig.colorbar(art,ax=axes.flat[:5].tolist(),shrink=.7,label="z (m)")
    fig.suptitle("07/000359   |   Full scans   |   shared position and height scales")
    paths.append(out/"full_scans.png")
    fig.savefig(paths[-1],dpi=155,facecolor="white")
    plt.close(fig)
    metadata = {}
    for path in paths:
        with Image.open(path) as im:
            im.load()
            metadata[path.name] = {"width":im.width,"height":im.height,"format":im.format}
    (out/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf8")
    print("wrote and decoded", len(paths), "figures")


if __name__=="__main__":
    main()
