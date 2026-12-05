"""Plot frozen V1 training logs and the V2 same-architecture training replay."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from PIL import Image


MODELS = {"cnn": "CNN", "convgru": "ConvGRU", "transformer": "Temporal Transformer"}
HORIZONS = (1, 3, 5)
SEED_LINES = ("-", "--", ":")
SEED_COLORS = ("#0072b2", "#d55e00", "#00785b")
SEED_MARKERS = ("o", "s", "^")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_curves(directory, entries, *, replay):
    metrics = ("train_bce", "eval_train_bce", "val_bce") if replay else ("train_bce",)
    curves, files = {}, []
    for model, seed in entries:
        path = directory / f"{model}_{seed}" / "epochs.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        epochs = [int(row["epoch"]) for row in rows]
        expected_range = 12 <= len(rows) <= 40 if replay else len(rows) == 12
        if not expected_range or epochs != list(range(1, len(rows) + 1)):
            raise ValueError(f"Invalid epoch inventory: {path}")
        if any(row["model"] != model or int(row["seed"]) != seed for row in rows):
            raise ValueError(f"Unexpected model or seed: {path}")
        curve = {name: np.asarray([float(row[name]) for row in rows]) for name in metrics}
        iou = np.asarray([[float(value) for value in row["val_iou"].split()] for row in rows])
        means = np.asarray([float(row["val_mean_iou"]) for row in rows])
        if (iou.shape != (len(rows), len(HORIZONS))
                or not np.isfinite(iou).all() or np.any((iou < 0) | (iou > 1))
                or not np.allclose(iou.mean(axis=1), means, rtol=0, atol=1e-8)):
            raise ValueError(f"Invalid validation IoU: {path}")
        if any(not np.isfinite(values).all() or np.any(values < 0) for values in curve.values()):
            raise ValueError(f"Invalid BCE: {path}")
        curve.update(epoch=epochs, iou=iou)
        curves[model, seed] = curve
        files.append({"path": path.resolve().as_posix(), "sha256": digest(path)})
    return curves, files


def style_axis(axis, last_epoch, *, mark_v1_end):
    axis.grid(axis="y", color="#d5dde3", linewidth=0.6)
    axis.set_axisbelow(True)
    axis.set_xlim(0.6, last_epoch + 0.4)
    if mark_v1_end:
        axis.axvline(12, color="#444444", linewidth=0.9, alpha=0.85)
        axis.set_xticks(sorted(set([1, 6, 12, *range(16, last_epoch + 1, 8), last_epoch])))
    else:
        axis.set_xticks([1, 3, 6, 9, 12])
    for edge in ("top", "right"):
        axis.spines[edge].set_visible(False)


def plot_loss(frozen, replay, seeds, output):
    figure, axes = plt.subplots(len(MODELS), 2, sharey=True, figsize=(11, 7.4),
                               layout="constrained")
    last_epoch = max(len(curve["epoch"]) for curve in replay.values())
    for row, (model, title) in enumerate(MODELS.items()):
        original_axis, replay_axis = axes[row]
        for index, seed in enumerate(seeds):
            original, new = frozen[model, seed], replay[model, seed]
            line = SEED_LINES[index]
            original_axis.plot(original["epoch"], original["train_bce"], color="#333333",
                               linestyle=line, linewidth=1.5)
            replay_axis.plot(new["epoch"], new["eval_train_bce"], color="#0072b2",
                             linestyle=line, linewidth=1.5)
            replay_axis.plot(new["epoch"], new["val_bce"], color="#d55e00",
                             linestyle=line, linewidth=1.5)
        original_axis.set_ylabel(f"{title}\nWeighted BCE")
        style_axis(original_axis, 12, mark_v1_end=False)
        style_axis(replay_axis, last_epoch, mark_v1_end=True)
    axes[0, 0].set_title("Frozen V1 | training minibatch log")
    axes[0, 1].set_title("V2 replay | train and validation scored after each epoch")
    for axis in axes[-1]:
        axis.set_xlabel("Epoch")
    handles = [
        Line2D([], [], color="#333333", linestyle=style, label=str(seed))
        for seed, style in zip(seeds, SEED_LINES, strict=True)
    ]
    handles += [
        Line2D([], [], color="#0072b2", label="Replay train"),
        Line2D([], [], color="#d55e00", label="Replay validation"),
    ]
    figure.legend(handles=handles, loc="outside lower center", ncols=5, frameon=False)
    figure.suptitle("Training and validation loss\nV1 recorded training BCE only. Vertical reference = V1 epoch budget.")
    figure.savefig(output / "train_validation_bce.png", dpi=150, facecolor="white")
    plt.close(figure)


def plot_iou(frozen, replay, seeds, output):
    figure, axes = plt.subplots(len(HORIZONS), len(MODELS), sharex=True, sharey=True,
                               figsize=(11, 8.4), layout="constrained")
    last_epoch = max(len(curve["epoch"]) for curve in replay.values())
    for row, horizon in enumerate(HORIZONS):
        for col, (model, title) in enumerate(MODELS.items()):
            axis = axes[row, col]
            for index, seed in enumerate(seeds):
                original, new = frozen[model, seed], replay[model, seed]
                color = SEED_COLORS[index]
                axis.plot(new["epoch"], 100 * new["iou"][:, row], color=color,
                          linestyle=SEED_LINES[index], linewidth=1.45)
                axis.plot(original["epoch"], 100 * original["iou"][:, row], color=color,
                          linestyle="none", marker=SEED_MARKERS[index], markerfacecolor="none",
                          markersize=3.5, markeredgewidth=0.85)
            style_axis(axis, last_epoch, mark_v1_end=True)
            if row == 0:
                axis.set_title(title)
            if col == 0:
                axis.set_ylabel(f"+{horizon} frames\nMicro-IoU (%)")
            if row == len(HORIZONS) - 1:
                axis.set_xlabel("Epoch")
    handles = [
        Line2D([], [], color=color, linestyle=line, marker=marker, markerfacecolor="none",
               label=str(seed))
        for seed, color, line, marker in zip(seeds, SEED_COLORS, SEED_LINES, SEED_MARKERS,
                                             strict=True)
    ]
    handles += [
        Line2D([], [], color="#444444", linestyle="none", marker="o",
               markerfacecolor="none", label="Frozen V1"),
        Line2D([], [], color="#444444", label="V2 replay"),
    ]
    figure.legend(handles=handles, loc="outside lower center", ncols=5, frameon=False)
    figure.suptitle("Validation micro-IoU by forecast horizon\n"
                    "KITTI 07 | per-epoch thresholds | one curve per training seed")
    figure.savefig(output / "validation_iou.png", dpi=150, facecolor="white")
    plt.close(figure)


def image_metadata(path):
    with Image.open(path) as image:
        image.load()
        return {"file": path.name, "sha256": digest(path), "pixels": list(image.size),
                "dpi": list(image.info["dpi"]), "mode": image.mode}


def read_failure_case(path, grid):
    frame, horizon = 202, 5
    with np.load(path, allow_pickle=False) as inputs:
        index = np.flatnonzero(inputs["frame"] == frame)
        step = np.flatnonzero(inputs["horizons"] == horizon)
        if len(index) != 1 or len(step) != 1:
            raise ValueError("Expected one copy of anchor 202 and horizon +5")
        current = inputs["current"][index[0]]
        truth, moving, v1, replay = (
            inputs[key][index[0], step[0]]
            for key in ("truth", "dynamic", "v1_epoch12_convgru", "extended_convgru")
        )
    shape = tuple(round((high - low) / grid["resolution"]) for low, high in (grid["x"], grid["y"]))
    if any(a.shape != shape or a.dtype != np.bool_ for a in (current, truth, moving, v1, replay)):
        raise ValueError("Failure-case masks must use the original boolean BEV grid")
    if np.any(moving & ~truth):
        raise ValueError("Moving labels must be a subset of future occupied cells")
    return current, truth, moving, v1, replay


def score_mask(pred, truth, new_moving):
    tp = int(np.count_nonzero(pred & truth))
    fp = int(np.count_nonzero(pred & ~truth))
    fn = int(np.count_nonzero(~pred & truth))
    hits = int(np.count_nonzero(pred & new_moving))
    count = int(np.count_nonzero(new_moving))
    return {"tp": tp, "fp": fp, "fn": fn, "iou": tp / (tp + fp + fn),
            "new_moving_hits": hits, "new_moving_cells": count}


def plot_failure(score, grid, output):
    receipt = score.parent / "receipt.json"
    current, truth, moving, v1, replay = read_failure_case(score, grid)
    new_moving = moving & ~current
    old_scores = score_mask(v1, truth, new_moving)
    new_scores = score_mask(replay, truth, new_moving)
    background, occupied, orange, blue, green = "#f6f9fb", "#3e4750", "#d55e00", "#0072b2", "#00785b"
    extent = (*grid["x"], *grid["y"])
    output.mkdir(parents=True, exist_ok=False)
    fig, axes = plt.subplots(2, 3, figsize=(11.8, 8.0), layout="constrained",
                             sharex=True, sharey=True)

    def draw(axis, values, colors, title):
        axis.imshow(values.T, origin="lower", extent=extent, cmap=ListedColormap(colors),
                    vmin=-0.5, vmax=len(colors) - 0.5, interpolation="nearest")
        axis.set_title(title)

    draw(axes[0, 0], current, [background, occupied], "Current observation")
    observed = truth.astype(np.uint8) + moving
    draw(axes[0, 1], observed, [background, occupied, orange], "Future observation (+5)")
    draw(axes[0, 2], new_moving, [background, orange], f"Future new moving cells (n={new_scores['new_moving_cells']})")
    for axis, pred, counts, name in zip(axes[1, :2], (v1, replay), (old_scores, new_scores),
                                        ("V1 epoch 12", "V2 longer training"), strict=True):
        errors = (pred & truth).astype(np.uint8) + 2 * (pred & ~truth) + 3 * (~pred & truth)
        subtitle = f"IoU {counts['iou']:.1%} | FP {counts['fp']} | FN {counts['fn']}"
        draw(axis, errors, [background, occupied, orange, blue], f"{name}\n{subtitle}")
    moving_classes = new_moving.astype(np.uint8) + (new_moving & v1) + 2 * (new_moving & replay)
    draw(axes[1, 2], moving_classes, [background, orange, blue, green, occupied],
         f"New moving hits | V1 {old_scores['new_moving_hits']} · V2 {new_scores['new_moving_hits']}")

    def legend(axis, labels, *, below, columns):
        handles = [Patch(color=color, label=name) for color, name in labels]
        axis.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, below),
                    ncols=columns, fontsize=8, frameon=False, columnspacing=0.8)

    legend(axes[0, 1], [(occupied, "Non-moving return"), (orange, "Moving return")],
           below=-0.035, columns=2)
    legend(axes[1, 0], [(occupied, "True occupied"), (orange, "False occupied"), (blue, "Missed occupied")],
           below=-0.15, columns=3)
    legend(axes[1, 2], [(orange, "Missed by both"), (blue, "V1 hit only"),
                         (green, "V2 hit only"), (occupied, "Both hit")], below=-0.15, columns=2)
    for axis in axes[:, 0]:
        axis.set_ylabel("Lateral y (m)")
    for axis in axes[1]:
        axis.set_xlabel("Forward x (m)")
    fig.suptitle("KITTI 01 / anchor 000202 / +5 frames\n"
                 "ConvGRU seed 20261203 in the anchor LiDAR frame")
    path = output / "convgru_01_000202_plus5.png"
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)
    manifest = {
        "source_sha256": digest(Path(__file__)),
        "prediction_path": score.resolve().as_posix(),
        "prediction_sha256": digest(score),
        "evaluation_receipt_sha256": digest(receipt),
        "identity": {"sequence": "01", "anchor": 202, "horizon": 5, "seed": 20261203},
        "grid": grid,
        "counts": {"v1_epoch12": old_scores, "v2_extended": new_scores},
        "png": image_metadata(path),
    }
    (output / "failure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, required=True, help="Original archive root with train/fit")
    parser.add_argument("--fit", type=Path, required=True, help="Phase 1 replay fit directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--score", type=Path, help="Optional KITTI 01 primary_predictions.npz")
    parser.add_argument("--failure-output", type=Path, help="Fresh fixed-case output directory")
    args = parser.parse_args()
    if bool(args.score) != bool(args.failure_output):
        parser.error("--score and --failure-output must be used together")

    original_fit = args.frozen / "train" / "fit"
    frozen_receipt = original_fit / "frozen.json"
    frozen_record = json.loads(frozen_receipt.read_bytes())
    seeds = tuple(sorted(frozen_record["config"]["seeds"]))
    if len(seeds) != len(SEED_LINES) or len(set(seeds)) != len(seeds):
        raise ValueError("Expected three distinct seeds")
    if tuple(frozen_record["horizons"]) != HORIZONS:
        raise ValueError("Unexpected forecast horizons in the frozen archive")
    entries = [(model, seed) for model in MODELS for seed in seeds]
    if args.score:
        receipt = json.loads((args.score.parent / "receipt.json").read_bytes())
        if (receipt["sequence"] != "01" or receipt["windows"] != 592 or receipt["primary_seed"] != 20261203
                or receipt["checkpoints_sha256"] != digest(args.fit / "frozen.json")):
            raise ValueError("Case requires scores from KITTI 01 and the supplied replay fit")
        if args.output.resolve() == args.failure_output.resolve() or args.failure_output.exists():
            raise ValueError("Use separate fresh output directories")
    frozen, upstream = read_curves(original_fit, entries, replay=False)
    replay, sampled = read_curves(args.fit, entries, replay=True)
    args.output.mkdir(parents=True, exist_ok=False)
    with matplotlib.rc_context({"font.family": "DejaVu Sans", "font.size": 9.5,
                                "axes.labelsize": 9.5, "axes.titlesize": 11,
                                "figure.titlesize": 13}):
        plot_loss(frozen, replay, seeds, args.output)
        plot_iou(frozen, replay, seeds, args.output)
        if args.score:
            plot_failure(args.score, frozen_record["grid"], args.failure_output)
    artifacts = [image_metadata(args.output / name)
                 for name in ("train_validation_bce.png", "validation_iou.png")]
    manifest = {
        "source_sha256": digest(Path(__file__)),
        "frozen_protocol_sha256": digest(frozen_receipt),
        "frozen_epoch_logs": upstream,
        "replay_epoch_logs": sampled,
        "png": artifacts,
        "plot_policy": "All individual seed paths. No smoothing, imputation, or seed exclusions. "
                       "IoU converted to percentage. Epoch durations may differ after early stopping.",
        "loss_policy": "V1 is original minibatch training BCE. Replay is post-epoch weighted BCE "
                       "evaluated on both train and validation. V1 validation BCE was unrecorded.",
    }
    (args.output / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    print(f"Rendered two diagnostic figures for {len(replay)} runs in {args.output}")


if __name__ == "__main__":
    main()
