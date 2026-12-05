"""Match the two spherical IP-Basic adapters on identical observed rows."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

from perception_lab.pointcloud.kitti import load_kitti_bin
from perception_lab.robustness.v4_pairs import corrupt_scan


def read_csv(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("x", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--geometry", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    sources = {(r["sequence"], int(r["frame"])): r for r in read_csv(args.geometry / "input_manifest.csv")}
    geometric = {(r["sequence"], int(r["frame"]), r["condition"], r["method"]): r
                 for r in read_csv(args.geometry / "scores.csv")}
    results, previous_frame = [], None
    for raw in read_csv(args.upstream / "per_frame.csv"):
        seq, frame, condition = raw["sequence"], int(raw["frame"]), raw["condition"]
        source = sources[(seq, frame)]
        if source["seed"] != raw["seed"] or source["sha256"] != raw["scan_sha256"]:
            raise RuntimeError("Upstream and local input manifest mismatch")
        if previous_frame != (seq, frame):
            clean = load_kitti_bin(source["path"])
            reference = cKDTree(clean[:, :3])
            previous_frame = seq, frame
        pair = corrupt_scan(clean, condition, seed=int(source["seed"]))
        folder = args.geometry / f"{seq}_{frame:06d}" / condition
        with np.load(args.upstream / raw["points_archive"]) as archive:
            upstream = archive["xyzi"]
            if not np.array_equal(archive["observed_source"], pair.source_index):
                raise RuntimeError("Upstream observed row mismatch")
        with np.load(folder / "observation.npz") as archive:
            if not np.array_equal(archive["points"], pair.points):
                raise RuntimeError("Replayed XYZI differs from main observation")
        with np.load(folder / "range_fill.npz") as archive:
            gated = archive["generated_points"]
        for method, gen in (("ipbasic_official", upstream), ("range_fill", gated)):
            generated_good = int(np.count_nonzero(reference.query(gen[:, :3])[0] <= 0.20))
            removed = clean[pair.deleted_indices, :3]
            recovered = (int(np.count_nonzero(cKDTree(gen[:, :3]).query(removed)[0] <= 0.2))
                         if len(gen) and len(removed) else 0)
            metric = raw if method == "ipbasic_official" else geometric[seq, frame, condition, method]
            results.append(dict(sequence=seq, frame=frame, condition=condition, method=method,
                                added=len(gen), generated_within_20cm=generated_good, deleted=len(removed),
                                deleted_close_to_generated=recovered, f_score=float(metric["f_score"]),
                                chamfer_m=float(metric["chamfer_m"]), bev_iou=float(metric["bev_iou"])))
    write_csv(args.out / "paired.csv", results)
    conditions = list(dict.fromkeys(r["condition"] for r in results))
    summary = []
    for cond in conditions:
        for method in ("ipbasic_official", "range_fill"):
            group = [r for r in results if r["condition"] == cond and r["method"] == method]
            added = sum(r["added"] for r in group)
            deleted = sum(r["deleted"] for r in group)
            summary.append(dict(condition=cond, method=method, frames=len(group),
                          mean_added=added / len(group),
                          generated_precision=sum(r["generated_within_20cm"] for r in group) / added if added else None,
                          deleted_recall=sum(r["deleted_close_to_generated"] for r in group) / deleted if deleted else None,
                          mean_f_score=np.mean([r["f_score"] for r in group]),
                          mean_chamfer_m=np.mean([r["chamfer_m"] for r in group]),
                          mean_bev_iou=np.mean([r["bev_iou"] for r in group])))
    write_csv(args.out / "summary.csv", summary)
    plot_conditions = ["random_dropout", "sector_dropout", "beam_missing", "incomplete_echo"]
    labels = ["Random drop", "Sector drop", "Beam missing", "Incomplete echo"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained", sharey=True)
    for method, color, marker, title in (("ipbasic_official", "#AF4D13", "s", "Upstream core"),
                                         ("range_fill", "#156B9E", "o", "Gated adapter")):
        selected = [next(r for r in summary if r["condition"] == cond and r["method"] == method)
                    for cond in plot_conditions]
        for axis, key in zip(axes, ("generated_precision", "deleted_recall")):
            offset = -0.11 if method == "ipbasic_official" else 0.11
            axis.scatter(np.arange(len(labels)) + offset, [100 * r[key] for r in selected], color=color,
                         marker=marker, s=50, label=title, zorder=3)
    axes[0].set_title("Generated points near measured geometry")
    axes[1].set_title("Deleted measurements near a generated point")
    for ax in axes:
        ax.set_xticks(np.arange(len(labels)), labels, rotation=18, ha="right")
        ax.set_xlim(-0.5, 3.5)
        ax.set_ylim(-2, 102)
        ax.grid(axis="y", color="#cccccc", lw=0.6)
    axes[0].set_ylabel("Pooled fraction within 0.20 m (%)")
    axes[1].legend(loc="upper right", frameon=False)
    fig.suptitle("Spherical range filling on KITTI 04/07  |  12 paired scans per condition")
    fig.savefig(args.out / "support_tradeoff.png", dpi=145)
    plt.close(fig)
    print(f"Paired {len(results)} method observations across {len(conditions)} conditions")


if __name__ == "__main__":
    main()
