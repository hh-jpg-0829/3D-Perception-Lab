"""Show the most adverse single-model outcome and strongest counterexample on shared rows."""
import argparse
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from perception_lab.evaluation.ground_metrics import GROUND_IDS, IGNORE_IDS
from v34_robo3d import digest, load_table, table, unpack
from v34_robo3d_results import align_rows, groups


def pp(row):
    return 100*(float(row["paired_clean_expanded_iou"])-float(row["observed_expanded_iou"]))


def render(args, row, name):
    seq, stem = row["sequence"], f"{int(row['frame']):06}"
    family = "geometry" if row["method"] == "patchworkpp" else row["method"]
    model = "patchworkpp" if family == "geometry" else row["training_seed"]
    clean = seq+"_clean_0"
    case = "_".join([seq, row["condition"], row["perturb_seed"]])
    base = args.data/"sequences"/seq
    scan = np.fromfile(base/"velodyne"/(stem+".bin"), dtype="<f4").reshape(-1, 4)
    labels = np.fromfile(base/"labels"/(stem+".label"), dtype="<u4") & 65535
    record = next(r for r in load_table(args.root/"geometry"/case/"manifest.csv") if r["frame"] == row["frame"])
    if digest(scan.tobytes()) != record["scan_sha256"]:
        raise ValueError("Input cloud changed")
    with ExitStack() as stack:
        def read(group, condition, member):
            archive = stack.enter_context(ZipFile(args.root/group/condition/"masks.zip"))
            return archive.read(stem+"/"+member)

        pristine = np.flatnonzero(unpack(read("geometry", clean, "roi"), len(scan)))
        kept = np.flatnonzero(unpack(read("geometry", case, "roi"), len(scan)))
        indices = align_rows(pristine, kept)
        clean_pred = unpack(read(family, clean, model), len(pristine))[indices]
        prediction = unpack(read(family, case, model), len(kept))
    xy = scan[kept, :2]
    ids = labels[kept]
    valid = ~np.isin(ids, IGNORE_IDS)
    ground = np.isin(ids, GROUND_IDS["expanded"])
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(11, 4), layout="constrained")
    for ax, pred, title in zip(axes, [clean_pred, prediction], ["Clean input / surviving rows", "Degraded input / same rows"]):
        ax.scatter(*xy[valid & (pred == ground)].T, s=.35, c="#c6cbd1", linewidths=0, rasterized=True, label="Correct")
        for mask, color, legend in ((ground & ~pred, "#a63730", "False negative"), (valid & ~ground & pred, "#165c91", "False positive")):
            ax.scatter(*xy[mask].T, s=1, c=color, linewidths=0, rasterized=True, label=legend)
        ax.set(xlabel="LiDAR x (m)", title=title, aspect="equal", xlim=(-10,35), ylim=(-12,12))
    axes[0].set_ylabel("LiDAR y (m)")
    axes[1].legend(loc="upper right", markerscale=3, fontsize=8)
    fig.suptitle(f"{seq}/{stem}  {row['condition']} {row['perturb_seed']}  {row['method']} {model}  |  paired IoU drop {pp(row):+.2f} pp")
    fig.savefig(args.output/(name+".png"), dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    results = args.root/"results"
    rows = [r for r in load_table(results/"per_frame.csv") if r["condition"] != "clean"]
    examples = []
    for name, pick in (("largest_loss", max), ("largest_gain", min)):
        case = pick(rows, key=pp)
        render(args, case, name)
        examples.append(dict(case=name, **case))
    table(args.output/"examples.csv", examples)
    spread = []
    keys = ("sequence", "condition", "method")
    for identity, records in groups(load_table(results/"per_run.csv"), keys).items():
        for metric in ("expanded_iou", "strict_iou", "terrain_recall", "expanded_fpr"):
            row = dict(zip(keys, identity), metric=metric)
            for axis in ("training_seed", "perturb_seed"):
                values = [np.mean([float(r["observed_"+metric]) for r in sample])
                          for sample in groups(records, (axis,)).values()]
                row[axis+"_n"] = len(values)
                row[axis+"_sd"] = float(np.std(values, ddof=1)) if len(values)>1 else ""
            spread.append(row)
    table(args.output/"seed_spread.csv", spread)


if __name__ == "__main__":
    main()
