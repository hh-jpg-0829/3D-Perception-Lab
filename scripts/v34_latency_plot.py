"""Plot the measured P3 runtimes and approximation effects on the development windows.

Figure preparation used the scientific-visualization workflow from Scientific
Agent Skills (Kassis et al., 2026), https://doi.org/10.48550/arXiv.2609.00065.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("result_directory", type=Path)
    args = parser.parse_args()
    with (args.result_directory/"summary.csv").open(newline="", encoding="utf8") as f:
        rows = {(r["case"], r["sequence"]): r for r in csv.DictReader(f)}
    cases = ("raw", "batch", "scatter", "voxel25")
    names = ("Original", "Batched draws", "Batched + 3×3 fit", "0.25 m voxel")
    with plt.rc_context({"font.size": 10, "axes.spines.right":False, "axes.spines.top":False}):
        fig, axs = plt.subplots(1, 2, figsize=(10.3, 4.8), layout="constrained")
        fig.suptitle("Online P3 inference with the same 2× terrain-weight checkpoint", size=14)
        ix = np.arange(len(cases))
        for column, label, marker, color in (
                ("total_median_ms","Median","o","#0072B2"), ("total_p95_ms","P95","|","#A14B12")):
            values = [float(rows["P3_w2_"+c,"pooled"][column]) for c in cases]
            axs[0].scatter(values, ix, label=label, color=color, marker=marker, s=90, zorder=3)
        for i,c in enumerate(cases):
            row = rows["P3_w2_"+c,"pooled"]
            axs[0].plot([float(row["total_median_ms"]),float(row["total_p95_ms"])],[i,i],color="#999",lw=1)
        axs[0].set(yticks=ix, yticklabels=names, xlabel="Scan file to returned mask (ms)",
                   title="231 real scans · one run per method and frame", xlim=(0,None))
        axs[0].invert_yaxis()
        axs[0].legend(loc="lower right")
        for seq,label,marker,col in (("04","04 validation · 81 frames","o","#0072B2"),
                                     ("07","07 diagnosis · 150 frames","s","#A14B12")):
            base = float(rows["P3_w2_raw",seq]["expanded_micro_iou"])
            vals = [100*(float(rows["P3_w2_"+c,seq]["expanded_micro_iou"])-base) for c in cases]
            axs[1].scatter(vals, ix + (.09 if seq=="04" else -.09), label=label,marker=marker,color=col,s=40)
        axs[1].axvline(0, color="#555", lw=1,ls=":")
        axs[1].set(yticks=ix, yticklabels=names, xlabel="Expanded micro-IoU change (percentage points)",
                   title="Accuracy change from original planes")
        axs[1].invert_yaxis()
        axs[1].legend(loc="best",fontsize=9)
        for ax in axs:
            ax.grid(axis="x", color="#ddd", lw=.55)
            ax.set_axisbelow(True)
        path = args.result_directory/"online_performance.png"
        with path.open("xb") as f:
            fig.savefig(f, format="png", dpi=160, facecolor="white",
                        metadata={"Description":"Source: summary.csv and frames.csv, checkpoint seed 20261127."})
        plt.close(fig)


if __name__=="__main__":
    main()
