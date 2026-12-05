"""Compare frozen geometric predictions and PointNet on identical expanded-ground ROI frames."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from perception_lab.evaluation.ground_metrics import distribution, ground_scores


COUNTS = ("tp", "fp", "fn", "tn", "ignored")
METHODS = ("raw", "voxel_0.25", "pointnet")


def frame_index(config):
    result = {}
    for split in ("validation", "test"):
        for seq, (first, last) in config["splits"][split].items():
            for frame in range(first, last + 1):
                key = (seq, frame)
                if key in result:
                    raise ValueError(f"Overlapping evaluation frame {key}")
                result[key] = split
    return result


def read_counts(paths, expected, *, neural):
    result = {}
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                key = (row["sequence"], int(row["frame"]))
                if key not in expected:
                    if neural:
                        raise ValueError(f"Unexpected network frame {key}")
                    continue
                method = "pointnet" if neural else row["condition"]
                if neural and row["split"] != expected[key]:
                    raise ValueError(f"Network split mismatch for {key}")
                if not neural and (row["definition"] != "expanded" or method not in METHODS[:2]):
                    continue
                full_key = (*key, method)
                counts = {name: int(row[name]) for name in COUNTS}
                if full_key in result or min(counts.values()) < 0:
                    raise ValueError(f"Duplicate or invalid counts for {full_key}")
                if neural and int(row["roi_points"]) != sum(counts.values()):
                    raise ValueError(f"Network ROI cardinality mismatch for {key}")
                result[full_key] = counts
    return result


def paired_results(expected, values):
    rows = []
    for (seq, frame), split in expected.items():
        truth = None
        for method in METHODS:
            counts = values[(seq, frame, method)]
            tp, fp, fn, tn, ignored = (counts[k] for k in COUNTS)
            support = (tp + fn, fp + tn, ignored)
            if truth is not None and truth != support:
                raise ValueError(f"Positive/negative/ignored support differs at {seq}/{frame}")
            truth = support
            rows.append(dict(split=split, sequence=seq, frame=frame, method=method, **counts,
                             **ground_scores(tp, fp, fn)))
    return rows


def summarize(rows):
    out = []
    for split in ("validation", "test"):
        for method in METHODS:
            selected = [r for r in rows if r["split"] == split and r["method"] == method]
            totals = {k: sum(r[k] for r in selected) for k in COUNTS}
            stats = dict(split=split, method=method, frames=len(selected), **totals)
            for metric, value in ground_scores(totals["tp"], totals["fp"], totals["fn"]).items():
                stats["micro_" + metric] = value
                dist = distribution(r[metric] for r in selected)
                for name in ("mean", "median", "p95", "n"):
                    stats[f"frame_{metric}_{name}"] = dist[name]
            out.append(stats)
    return out


def write_table(path, rows):
    with path.open("x", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def plot_results(path, epochs_path, summary, config):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with epochs_path.open(encoding="utf-8-sig", newline="") as stream:
        epochs = list(csv.DictReader(stream))
    x = [int(row["epoch"]) for row in epochs]
    if x != list(range(1, config["epochs"] + 1)):
        raise ValueError("Incomplete epoch history")
    fig, panels = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
    loss, selection, test = panels
    for key, label, style, color in (("train_bce", "Train", "o-", "#006B73"),
                                      ("validation_bce", "Validation", "s--", "#9E5200")):
        loss.plot(x, [float(row[key]) for row in epochs], style, label=label, color=color)
    loss.set(xlabel="Epoch", ylabel="Binary cross entropy", title="Training loss", ylim=(0, None))
    loss.legend()
    scores = [float(row["validation_micro_iou"]) for row in epochs]
    best = scores.index(max(scores))
    selection.plot(x, scores, "o-", color="#006B73")
    selection.plot(x[best], scores[best], "*", markersize=13, color="#963D22", label=f"Selected epoch {x[best]}")
    sample_sizes = {r["split"]: r["frames"] for r in summary}
    val_sequence = ", ".join(config["splits"]["validation"])
    test_sequence = ", ".join(config["splits"]["test"])
    selection.set(xlabel="Epoch", ylabel="Micro-IoU", ylim=(0, 1.04),
                  title=f"{val_sequence} validation · {sample_sizes['validation']} frames")
    selection.legend(loc="lower right")
    groups = [r for r in summary if r["split"] == "test"]
    for r, label, style, color, offset in zip(groups, ("Raw fit", "0.25 m fit", "PointNet"),
            ("o", "s", "^"), ("#414141", "#B25B00", "#006B73"), (-0.13, 0, 0.13), strict=True):
        test.plot([n + offset for n in range(3)],
                  [r["micro_" + m] for m in ("precision", "recall", "iou")],
                  style, linestyle="none", label=label, color=color, markersize=7)
    test.set(xticks=[0, 1, 2], xticklabels=["Precision", "Recall", "IoU"],
             xlim=(-0.4, 2.4), ylim=(0, 1.04), ylabel="Micro score",
             title=f"{test_sequence} held out · {sample_sizes['test']} frames")
    test.legend(loc="lower left")
    for ax in panels:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/v3_pointnet_ground.json")
    parser.add_argument("--ground-archive", required=True, type=Path)
    parser.add_argument("--network-counts", required=True, type=Path, nargs="+")
    parser.add_argument("--epochs", type=Path, help="Optional training log for a diagnostic figure")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config["ground_definition"] != "expanded":
        raise ValueError("Comparison expects the expanded ground definition")
    expected = frame_index(config)
    tables = [args.ground_archive / name for name in ("dev_counts.csv", "validation_counts.csv")]
    values = read_counts(tables, expected, neural=False)
    values.update(read_counts(args.network_counts, expected, neural=True))
    rows = paired_results(expected, values)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_table(args.output_dir / "paired_frames.csv", rows)
    summary = summarize(rows)
    write_table(args.output_dir / "metrics.csv", summary)
    if args.epochs:
        plot_results(args.output_dir / "pointnet_results.png", args.epochs, summary, config)
        tables.append(args.epochs)
    hashes = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in [args.config, *tables, *args.network_counts]}
    (args.output_dir / "inputs.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
