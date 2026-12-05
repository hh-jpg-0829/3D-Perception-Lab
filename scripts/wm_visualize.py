"""Render held-out LiDAR-WM-Lite scores and deterministic failure examples."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np


MODELS = {
    "persistence": ("Persistence", "#282d32", "o"),
    "fusion": ("History vote", "#6d797d", "s"),
    "cnn": ("Stacked CNN", "#0072b2", "^"),
    "convgru": ("ConvGRU", "#009e73", "D"),
    "transformer": ("Temporal Transformer", "#d55e00", "P"),
}
SCORES = {
    "iou": "Micro-IoU",
    "precision": "Precision",
    "recall": "Recall",
    "new_dynamic_recall": "New moving-cell recall",
}
EMPTY = "#17212b"
OCCUPIED = "#d9e1e8"
MOVING = "#f1aa3c"
PREDICTED = "#56b4e9"
MISSED = "#ee866d"


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def score_curves(rows, horizons, out):
    figure, axes = plt.subplots(2, 2, figsize=(10, 7.2), layout="constrained",
                               sharex=True, sharey=True)
    summary = []
    for ax, (metric, label) in zip(axes.flat, SCORES.items(), strict=True):
        for model, (title, color, marker) in MODELS.items():
            means, scatter_x, scatter_y = [], [], []
            for horizon in horizons:
                values = [float(r[metric]) for r in rows if r["model"] == model
                          and int(r["horizon"]) == horizon and r[metric] != ""]
                mean = float(np.mean(values)) if values else np.nan
                sd = float(np.std(values, ddof=1)) if len(values) > 1 else None
                summary.append(dict(model=model, horizon=int(horizon), metric=metric,
                                    n=len(values), mean=mean if values else None, sample_sd=sd))
                means.append(mean)
                scatter_x.extend([horizon] * len(values))
                scatter_y.extend(values)
            ax.plot(horizons, means, color=color, marker=marker, label=title, linewidth=1.5)
            ax.scatter(scatter_x, scatter_y, marker="_", color=color, s=60, alpha=0.55)
        ax.set(title=label, ylim=(0, 1.02), xticks=horizons)
        ax.grid(color="#dce2e5", linewidth=0.6)
        ax.set_axisbelow(True)
    for ax in axes[-1]:
        ax.set_xlabel("Future horizon (frames)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Score")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    figure.suptitle("LiDAR-WM-Lite | Held-out sequence\nMarkers: seed means  ·  Short ticks: individual seeds", fontsize=13)
    png = out / "forecast_scores.png"
    figure.savefig(png, dpi=165)
    plt.close(figure)
    with (out / "curve_summary.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=tuple(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


def choose_cases(rows, horizon, seed, minimum_moving):
    eligible = [r for r in rows if r["model"] == "transformer" and int(r["horizon"]) == horizon
                and int(r["seed"]) == seed and r["iou"]]
    if not eligible:
        return {}

    def ratio(r):
        return int(r["new_dynamic_hits"]) / int(r["new_dynamic_total"])

    def frame_key(r):
        return r["sequence"], int(r["frame"])

    moving = [r for r in eligible if int(r["new_dynamic_total"]) >= minimum_moving]
    ordered = (
        ("missed_moving_cells", sorted(moving, key=lambda r: (ratio(r), -int(r["new_dynamic_total"]), frame_key(r)))),
        ("excess_occupied_cells", sorted(eligible, key=lambda r: (-int(r["fp"]), frame_key(r)))),
        ("low_frame_iou", sorted(eligible, key=lambda r: (float(r["iou"]), frame_key(r)))),
    )
    selected = {}
    used = set()
    for kind, ranked in ordered:
        unique = [r for r in ranked if frame_key(r) not in used]
        if unique:
            selected[kind] = unique[0]
            used.add(frame_key(unique[0]))
    return selected


def failure_panels(case, row, data, horizon, extent, path):
    matches = (data["sequence"].astype(str) == row["sequence"]) & (data["frame"] == int(row["frame"]))
    positions = np.flatnonzero(matches)
    if len(positions) != 1:
        raise ValueError(f"Expected one indexed frame for {row['sequence']}/{row['frame']}")
    index = positions[0]
    step = data["horizons"].tolist().index(horizon)
    truth = data["future"][index, step]
    moving = data["dynamic"][index, step]
    current = data["current"][index]
    transformer = data["pred_transformer"][index, step]
    new_moving = moving & ~current
    chk = dict(tp=(transformer & truth).sum(), fp=(transformer & ~truth).sum(),
               fn=(~transformer & truth).sum(), new_dynamic_total=new_moving.sum(),
               new_dynamic_hits=(new_moving & transformer).sum())
    if any(int(value) != int(row[key]) for key, value in chk.items()):
        raise ValueError("Selected frame counts and stored masks disagree")

    def categories(main, special):
        return main.astype(np.uint8) + special.astype(np.uint8)

    values = [
        ("Current scan", current, (EMPTY, OCCUPIED)),
        (f"Future scan at +{horizon}", categories(truth, moving), (EMPTY, OCCUPIED, MOVING)),
        ("Persistence", data["pred_persistence"][index, step], (EMPTY, PREDICTED)),
        ("History vote", data["pred_fusion"][index, step], (EMPTY, PREDICTED)),
        ("Temporal Transformer", transformer, (EMPTY, PREDICTED)),
        ("Transformer / moving cells", categories(new_moving, new_moving & ~transformer),
         (EMPTY, MOVING, MISSED)),
    ]
    figure, axes = plt.subplots(2, 3, figsize=(10, 7.7), sharex=True, sharey=True,
                               layout="constrained")
    for ax, (title, grid, colors) in zip(axes.flat, values, strict=True):
        ax.imshow(grid.T, origin="lower", extent=extent, interpolation="nearest",
                  cmap=ListedColormap(colors), vmin=0, vmax=len(colors) - 1)
        ax.set_title(title)
        ax.set_aspect("equal")
    for ax in axes[-1]:
        ax.set_xlabel("Forward x (m)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Lateral y (m)")
    markers = (
        (EMPTY, "No occupied cell shown"), (OCCUPIED, "Observed occupied"),
        (MOVING, "Moving label / hit in last panel"), (PREDICTED, "Predicted"),
        (MISSED, "Missed new moving cell"),
    )
    figure.legend(handles=[Patch(color=color, label=label) for color, label in markers],
                  loc="outside lower center", ncols=3, frameon=False)
    titles = {"missed_moving_cells": "Lowest recall on new moving cells",
              "excess_occupied_cells": "Highest occupied-cell false positives",
              "low_frame_iou": "Lowest frame IoU"}
    frame_id = f"{row['sequence']}/{int(row['frame']):06d}"
    subtitle = (f"IoU {float(row['iou']):.3f}  ·  FP {int(row['fp'])}  ·  "
                f"New moving cell hits {row['new_dynamic_hits']}/{row['new_dynamic_total']}")
    figure.suptitle(f"{frame_id} | +{horizon} frames | {titles[case]}\n{subtitle}", fontsize=13)
    figure.savefig(path, dpi=165)
    plt.close(figure)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evaluation", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--failure-horizon", type=int, default=5)
    cli.add_argument("--min-new-moving", type=int, default=20)
    args = cli.parse_args()
    if args.min_new_moving < 1:
        cli.error("--min-new-moving must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    ev = args.evaluation
    src = {name: ev / name for name in ("receipt.json", "metrics.csv", "frame_metrics.csv", "test_predictions.npz")}
    info = json.loads(src["receipt.json"].read_text(encoding="utf8"))
    geo = info["geometry_for_sector"]
    cases = choose_cases(csv_rows(src["frame_metrics.csv"]), args.failure_horizon,
                         info["primary_seed"], args.min_new_moving)
    with np.load(src["test_predictions.npz"], allow_pickle=False) as data:
        horizons = data["horizons"].tolist()
        score_curves(csv_rows(src["metrics.csv"]), horizons, args.output)
        for name, row in cases.items():
            failure_panels(name, row, data, args.failure_horizon,
                           [*geo["x"], *geo["y"]], args.output / f"{name}.png")
    result = dict(primary_seed=info["primary_seed"], failure_horizon=args.failure_horizon,
                  min_new_moving=args.min_new_moving, cases=cases,
                  selection="Transformer primary seed. Select three distinct samples by priority: "
                            "minimum recall among frames with >= minimum new moving cells, remaining maximum FP, "
                            "remaining minimum IoU. Equal recall prefers more moving cells; other ties use earliest ID.",
                  source={str(p.resolve()): checksum(p) for p in src.values()},
                  matplotlib=matplotlib.__version__, numpy=np.__version__)
    with (args.output / "figure_receipt.json").open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
