"""Make readable final tables and a figure from the frozen evaluation's aggregate CSVs."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def markdown(headers, rows):
    def line(cells):
        return "| " + " | ".join(str(cell) for cell in cells) + " |"
    return "\n".join([line(headers), line(["---"] * len(headers)), *map(line, rows)])


def main(run, out):
    g = run / "ground_final_tables"
    od = run / "odometry_final/tables"
    methods = ["single", "raw3", "raw4", "voxel3", "voxel4", "P0", "P3", "patchworkpp"]
    titles = ["Single", "3-zone raw", "4-zone raw", "3-zone voxel", "4-zone voxel",
              "PointNet P0", "PointNet P3", "Patchwork++"]
    condition = ["clean", "noise2cm", "noise5cm", "drop30", "drop50"]
    drives = ["05", "08", "09"]
    group = {(r["method"], r["condition"], r["definition"]): r
             for r in read(g / "equal_sequence.csv") if r["subset"] == "all"}
    separate = {(r["method"], r["sequence"]): r for r in read(g / "per_sequence.csv")
                if (r["condition"], r["definition"], r["subset"]) == ("clean", "expanded", "all")}
    oscores = {r["method"]: r for r in read(od / "odometry_equal_drive.csv")}
    by_drive = {(r["method"], r["sequence"]): r for r in read(od / "odometry_by_sequence.csv")}
    sections = []
    ground, robust = [], []
    for m, title in zip(methods, titles, strict=True):
        clean = group[m, "clean", "expanded"]
        ground.append([title, *[f'{float(separate[m,s]["micro_iou"]):.4f}' for s in drives],
                       *[f"{float(clean[k]):.4f}" for k in
                         ("micro_iou", "macro_iou", "terrain_recall", "precision", "recall")],
                       f'{float(clean["p95_ms"]):.1f}'])
        robust.append([title, *[f'{float(group[m,c,"expanded"]["micro_iou"]):.4f}' for c in condition],
                       f'{float(group[m,"clean","strict"]["micro_iou"]):.4f}'])
    sections += ["## 地面分割", "扩展口径，干净输入。序列各 150 帧。最后六列均为三序列等权，P0/P3 再等权平均三个训练种子。",
                 markdown(["方法", *drives, "等权 micro", "等权 macro", "terrain 召回", "P", "R", "P95 ms"], ground),
                 markdown(["方法", "干净", "2 cm 噪声", "5 cm 噪声", "丢 30%", "丢 50%", "严格口径干净"], robust)]
    om = ["I0", "I1", "I2", "I3", "I4", "I5"]
    otitles = ["点到点", "点到面", "Huber", "子图", "Huber + 子图", "KISS-ICP"]
    orows = []
    for m, title in zip(om, otitles, strict=True):
        row = oscores[m]
        orows.append([m + " " + title, *[f'{float(by_drive[m,s]["ate_first_rmse_m"]):.3f}' for s in drives],
                      *[f"{float(row[k]):.3f}" for k in ("ate_first_rmse_m", "ate_se3_rmse_m", "z_rmse_m",
                        "rpe1_translation_m_rmse", "rpe1_rotation_deg_rmse")], f'{float(row["total_ms_p95"]):.1f}',
                      f'{float(row["completeness"]):.0%}', f'{float(row["failure_rate"]):.0%}'])
    sections += ["## 激光里程计", "前三个序列列为首帧对齐 ATE RMSE（米）。其余指标为序列等权，RPE 的间隔为一步。",
                 markdown(["方法", *drives, "等权 ATE m", "SE(3) m", "Z m", "RPE m", "RPE °",
                           "P95 ms", "完整率", "失败率"], orows)]
    changes = []
    for new, base in (("raw4", "raw3"), ("raw4", "patchworkpp"), ("voxel4", "voxel3"),
                      ("P3", "P0"), ("P3", "patchworkpp")):
        a, b = (group[key, "clean", "expanded"] for key in (new, base))
        delta = float(a["micro_iou"]) - float(b["micro_iou"])
        latency = float(a["p95_ms"]) - float(b["p95_ms"])
        changes.append([new, base, "扩展 micro-IoU", f"{100*delta:+.2f} 个百分点",
                        f'{100*delta/float(b["micro_iou"]):+.2f}%', f'{latency:+.2f} ms'])
    for new, base in (("I4", "I1"), ("I4", "I5")):
        a, b = oscores[new], oscores[base]
        delta = float(a["ate_first_rmse_m"]) - float(b["ate_first_rmse_m"])
        changes.append([new, base, "首帧 ATE RMSE", f"{delta:+.3f} m",
                        f'{100*delta/float(b["ate_first_rmse_m"]):+.2f}%',
                        f'{float(a["total_ms_p95"])-float(b["total_ms_p95"]):+.2f} ms'])
    sections += ["## 改进幅度", "差值为候选减参考，相对变化的分母为同条件参考值。ATE 和耗时越低越好。",
                 markdown(["候选", "参考", "指标", "绝对变化", "相对变化", "等权 P95 变化"], changes)]
    out.mkdir(parents=True, exist_ok=False)
    (out / "三类对照表.md").write_text("# v3.3 冻结留出评价\n\n" + "\n\n".join(sections) + "\n", encoding="utf8")
    data = np.array([[float(group[m,c,"expanded"]["micro_iou"]) for c in condition] for m in methods])
    fig, (ax, odax) = plt.subplots(1, 2, figsize=(11.4, 5.1), layout="constrained",
                                   gridspec_kw={"width_ratios": [1.2, 1]})
    ax.imshow(data, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i, j in np.ndindex(data.shape):
        ax.text(j, i, f"{data[i,j]:.3f}", ha="center", va="center",
                color="white" if data[i,j] > 0.61 else "black", fontsize=9)
    ax.set_xticks(range(5), ["Clean", "2 cm", "5 cm", "Drop 30%", "Drop 50%"], fontsize=9)
    ax.set_yticks(range(8), titles)
    ax.set_title("Expanded ground micro-IoU\nEqual mean of 3 sequences", loc="left")
    for i, (s, marker, color) in enumerate(zip(drives, ("o", "s", "^"), ("#006496", "#a34100", "#00694b"))):
        odax.scatter([float(by_drive[m,s]["z_rmse_m"]) for m in om], np.arange(6) + (i-1)*0.18,
                     marker=marker, color=color, label="KITTI " + s, s=37)
    odax.set_yticks(range(6), ["I0  Point-to-point", "I1  Point-to-plane", "I2  Huber",
                              "I3  Submap", "I4  Huber + submap", "I5  KISS-ICP"])
    odax.set_ylim(5.6, -0.6)
    odax.set_xlim(left=0)
    odax.set_xlabel("Vertical position RMSE (m)")
    odax.set_title("Accumulated vertical drift\nEach marker is a 150-frame drive", loc="left")
    odax.grid(axis="x", linewidth=0.5, alpha=0.6)
    odax.legend(loc="lower right", fontsize=8)
    fig.savefig(out / "holdout_ground_and_drift.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    main(a.run, a.output)
