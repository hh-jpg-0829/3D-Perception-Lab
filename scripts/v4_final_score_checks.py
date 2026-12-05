"""Compare corrected frozen R2 scores with the archived independent CPU reconstructions."""
import argparse
import csv
import json
from pathlib import Path

from v35_ap_score import CLASSES, DIFFICULTIES, write_csv
from run_v4_detection_eval import read_csv


def check(scores, archive, out):
    out.mkdir(exist_ok=False,parents=True)
    review = archive/"independent_review"
    ref = {}
    for metric in ("3d","bev"):
        for difficulty in DIFFICULTIES:
            for prefix in ("protocol_core_","precompare_"):
                path = review/f"{prefix}{metric}_{difficulty}.json"
                for row in json.loads(path.read_bytes()):
                    key = (row["condition"],row["method"],row["cls"],metric,difficulty)
                    if key in ref or row["frames"] != 3769:
                        raise ValueError(f"Invalid archived independent scores {key}")
                    ref[key] = (row["independent_ap"],path.name)
    # The review repeated all discrepancies produced by OpenCV polygon intersection
    # with independent float64 clipping. Keep provenance of each chosen reference.
    recheck = review/"float64_clip_recheck.json"
    for row in json.loads(recheck.read_bytes()):
        key = tuple(row[k] for k in ("condition","method","category","metric","difficulty"))
        if key not in ref or abs(ref[key][0]-row["opencv"]) > 1e-8:
            raise ValueError(f"Inconsistent polygon recheck for {key}")
        ref[key] = row["float64_clip"], recheck.name
    rows = []
    for row in read_csv(scores/"ap_changes.csv"):
        key = tuple(row[k] for k in ("condition","method","category","metric","difficulty"))
        value, reference = ref.pop(key)
        rows.append(dict(**row, archived_independent_ap=value,reference=reference,
                         delta_to_independent_pp=float(row["ap_r40_percent"])-value))
    if len(rows) != 306 or ref:
        raise ValueError("Incomplete AP comparison")
    write_csv(out/"independent_ap_comparison.csv",rows)
    failures = [r for r in rows if abs(r["delta_to_independent_pp"]) > 1e-6]
    # Fixed-score ledger with all ignored boxes and original FP prediction indexes preserved.
    def counts_key(r):
        return tuple(r[k] for k in ("frame","condition","method","category"))
    def count_row(r):
        return tuple(r[k] for k in ("tp","fp","fn","fp_detection_indexes"))
    old = {counts_key(r):count_row(r) for sub in ("r2/full_scores","coverage_scores")
           for r in read_csv(archive/sub/"frame_counts.csv")}
    changed = []
    for r in read_csv(scores/"frame_counts.csv"):
        before = old.pop(counts_key(r))
        if before != count_row(r):
            changed.append(dict(**r,old_tp=before[0],old_fp=before[1],old_fn=before[2],old_fp_indexes=before[3]))
    if old:
        raise ValueError("Missing frame counts")
    with (out/"changed_frames.csv").open("x",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=("frame","condition","method","category","tp","fp","fn",
                              "fp_detection_indexes","old_tp","old_fp","old_fn","old_fp_indexes"))
        writer.writeheader()
        writer.writerows(changed)
    report = dict(compared=len(rows),above_1e_6_pp=len(failures),max_abs_difference_pp=max(
                  abs(r["delta_to_independent_pp"]) for r in rows),legacy_identical=sum(float(r["delta_pp"])==0 for r in rows),
                  operating_point_rows=3769*17*3,changed_frame_class_rows=len(changed),
                  reference_note="Developer comparison against previously archived independent per-cell values; no new independent review.")
    (out/"receipt.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    if failures:
        raise RuntimeError(f"Unresolved AP reference differences: {len(failures)}")
    return rows


def plot(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    conditions = ("beam_missing","outlier_injection","cross_talk","incomplete_echo")
    methods = ("sor","ror","range_fill")
    ap = {(r["condition"],r["method"],r["category"]):float(r["ap_r40_percent"]) for r in rows
          if r["metric"]=="3d" and r["difficulty"]=="moderate"}
    labels = ["Beam removal","Uniform injection","Cross-talk proxy","Weak echo proxy"]
    fig, axes = plt.subplots(1,3,figsize=(10.5,4.45),sharey=True,layout="constrained")
    extent = max(abs(ap[c,m,k]-ap[c,"no_processing",k]) for c in conditions for m in methods for k in CLASSES)
    for ax,k in zip(axes,CLASSES,strict=True):
        a = np.array([[ap[c,m,k]-ap[c,"no_processing",k] for m in methods] for c in conditions])
        im = ax.imshow(a,cmap="BrBG",vmin=-extent,vmax=extent,aspect="auto")
        ax.set(title=k,xticks=range(3),xticklabels=("SOR","ROR","Fill"),yticks=range(4),yticklabels=labels)
        for i in range(4):
            for j in range(3):
                ax.text(j,i,f"{a[i,j]:+.2f}",ha="center",va="center",
                        color="white" if abs(a[i,j])>.62*extent else "black")
    fig.suptitle("PointPillars on KITTI Object validation (3,769 frames)\nChange from untreated simulated input, Moderate 3D AP R40")
    fig.colorbar(im,ax=axes,shrink=.75,label="Percentage points")
    fig.savefig(out/"moderate_ap_change.png",dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("scores","archive","out"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    results=check(args.scores,args.archive,args.out)
    plot(results,args.out)
