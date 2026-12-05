"""Pair the three P3 seeds across terrain sampling weights on complete 04/07 ROI frames."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from perception_lab.evaluation.ground_metrics import ground_scores


WEIGHTS = (1, 2, 4)
SEEDS = (20261127, 20261128, 20261129)
SPLITS = {"validation": ("04", range(190, 271)), "diagnosis": ("07", range(327, 477))}
RATES = ("terrain_recall", "fpr", "micro_iou", "macro_iou", "precision", "recall")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    with path.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, definition):
    counts = {k: sum(int(r[f"{definition}_{k}"]) for r in rows) for k in ("tp", "fp", "fn", "tn", "ignored")}
    tp, fp, fn, tn = (counts[k] for k in ("tp", "fp", "fn", "tn"))
    terrain = sum(int(r["terrain"]) for r in rows)
    terrain_tp = sum(int(r["terrain_tp"]) for r in rows)
    per_frame = [ground_scores(*(int(r[f"{definition}_{k}"]) for k in ("tp", "fp", "fn")))["iou"] for r in rows]
    defined = [value for value in per_frame if value is not None]
    scores = ground_scores(tp, fp, fn)
    inference = [float(r["network_ms"]) for r in rows]
    return dict(**counts, terrain=terrain, terrain_tp=terrain_tp, actual_negatives=fp + tn,
                actual_positives=tp + fn, frames=len(rows), macro_defined_frames=len(defined),
                terrain_recall=terrain_tp / terrain if terrain else None,
                fpr=fp / (fp + tn) if fp + tn else None, micro_iou=scores["iou"],
                macro_iou=mean(defined) if defined else None,
                precision=scores["precision"], recall=scores["recall"],
                network_ms_mean=mean(inference), network_ms_median=float(np.median(inference)),
                network_ms_p95=float(np.percentile(inference, 95)))


def group_stats(rows, group_keys, metrics):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in group_keys)].append(row)
    result = []
    for key, members in groups.items():
        if sorted(r["seed"] for r in members) != list(SEEDS):
            raise ValueError(f"Missing or duplicate paired seed for {key}")
        record = dict(zip(group_keys, key), seeds=len(SEEDS))
        for metric in metrics:
            values = [r[metric] for r in members]
            # Leave the statistic undefined if any required seed has no denominator.
            defined = all(v is not None for v in values)
            record[metric + "_mean"] = mean(values) if defined else None
            record[metric + "_sd"] = stdev(values) if defined else None
        result.append(record)
    return result


def training_coverage(path, weight, seed):
    sampling = read_rows(path / "sampling.csv")
    epochs = read_rows(path / "epochs.csv")
    selected = {(int(r["epoch"]), r["sequence"], int(r["frame"])) for r in sampling}
    expected = {(e, "04", f) for e in range(1, 11) for f in range(160)}
    if selected != expected or len(selected) != len(sampling) or any(int(r["sampled"]) != 4096 for r in sampling):
        raise ValueError(f"Incomplete 04 training sample ledger in {path}")
    if sorted(int(r["epoch"]) for r in epochs) != list(range(1, 11)):
        raise ValueError(f"Training budget mismatch in {path}")
    for epoch in epochs:
        valid = sum(int(r["sampled"]) - int(r["ignored"]) for r in sampling if r["epoch"] == epoch["epoch"])
        if valid != int(epoch["train_valid"]):
            raise ValueError(f"Training sample and optimizer ledgers differ in {path}")
    result = json.loads((path / "result.json").read_text(encoding="utf-8-sig"))
    sampled = sum(int(r["sampled"]) for r in sampling)
    terrain = sum(int(r["terrain"]) for r in sampling)
    ignored = sum(int(r["ignored"]) for r in sampling)
    return dict(weight=weight, seed=seed, best_epoch=result["best_epoch"], parameters=result["parameters"],
                epochs=len(epochs), train_frame_exposures=len(sampling), sampled=sampled,
                terrain=terrain, ignored=ignored, terrain_share=terrain / sampled,
                terrain_share_of_valid=terrain / (sampled - ignored), train_s=result["train_s"],
                validation_s=result["validation_s"], peak_train_mib=result["peak_train_mib"])


def paired_figure(path, individual):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10.2, 6.2), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 3, sharex=True, sharey="col")
    styles = [("o", "-", "#00517e"), ("s", "--", "#8c410d"), ("^", ":", "#2e6454")]
    metrics = [("terrain_recall", "Terrain recall"), ("fpr", "Non-ground false-positive rate"),
               ("micro_iou", "Expanded ground micro-IoU")]
    values = {(r["split"], r["seed"], r["weight"]): r for r in individual if r["definition"] == "expanded"}
    for row, split in enumerate(SPLITS):
        for col, (metric, title) in enumerate(metrics):
            ax = axes[row, col]
            for seed, (marker, line, color) in zip(SEEDS, styles):
                rates = [values[split, seed, weight][metric] for weight in WEIGHTS]
                y = [100 * rate if rate is not None else np.nan for rate in rates]
                ax.plot(range(len(WEIGHTS)), y, marker=marker, linestyle=line, color=color, label=str(seed))
            ax.set_xticks(range(len(WEIGHTS)), [f"{w}x" for w in WEIGHTS])
            ax.set_ylabel("%")
            ax.grid(axis="y", alpha=0.22)
            if row == 0:
                ax.set_title(title, fontsize=11)
            if row == 1:
                ax.set_xlabel("Terrain sampling weight")
        axes[row, 0].set_ylabel(("04 validation" if row == 0 else "07 diagnosis") + "\n%")
    axes[0, 0].legend(title="Training seed", fontsize=8, title_fontsize=8)
    fig.suptitle("P3 on full ROI scans · one line per paired training seed")
    fig.savefig(path, dpi=180)


def analyze(runs, out):
    if out.exists():
        raise FileExistsError(out)
    per_seed, coverage, denominators = [], [], {}
    expected = {(split, seq, f) for split, (seq, frames) in SPLITS.items() for f in frames}
    for weight in WEIGHTS:
        for seed in SEEDS:
            path = runs / f"w{weight}_{seed}"
            coverage.append(training_coverage(path, weight, seed))
            rows = read_rows(path / "per_frame.csv")
            observed = {(r["split"], r["sequence"], int(r["frame"])) for r in rows}
            if observed != expected or len(observed) != len(rows):
                raise ValueError(f"Unexpected or duplicate evaluation frames in {path}")
            for split, (seq, _) in SPLITS.items():
                selected = [r for r in rows if r["split"] == split]
                for definition in ("expanded", "strict"):
                    for r in selected:
                        support = tuple(int(r[f"{definition}_{k}"]) for k in ("tp","fp","fn","tn","ignored"))
                        tp, fp, fn, tn, ignored = support
                        if min(support) < 0 or sum(support) != int(r["roi_points"]):
                            raise ValueError(f"Invalid confusion matrix in {path}")
                        truth = (tp + fn, fp + tn, ignored, int(r["terrain"]))
                        key = (split, int(r["frame"]), definition)
                        if denominators.setdefault(key, truth) != truth:
                            raise ValueError(f"Unpaired evaluation rows for {key} in {path}")
                    per_seed.append(dict(weight=weight, seed=seed, sequence=seq, split=split,
                                         definition=definition, **summarize(selected, definition)))

    baseline = {(r["seed"], r["split"], r["definition"]): r for r in per_seed if r["weight"] == 1}
    paired = []
    for row in per_seed:
        if row["weight"] == 1:
            continue
        ref = baseline[row["seed"], row["split"], row["definition"]]
        differences = {k + "_pp": 100 * (row[k] - ref[k]) if None not in (row[k], ref[k]) else None for k in RATES}
        paired.append(dict(weight=row["weight"], reference_weight=1, seed=row["seed"], sequence=row["sequence"],
                           split=row["split"], definition=row["definition"], **differences, fp_points=row["fp"]-ref["fp"]))

    keys = ("weight", "sequence", "split", "definition")
    averages = group_stats(per_seed, keys, (*RATES, "fp", "network_ms_mean", "network_ms_median", "network_ms_p95"))
    deltas = group_stats(paired, ("reference_weight", *keys), (*[m+"_pp" for m in RATES], "fp_points"))
    out.mkdir(parents=True, exist_ok=False)
    for filename, records in (("per_seed", per_seed), ("seed_summary", averages), ("paired_deltas", paired),
                              ("paired_summary", deltas), ("training_coverage", coverage)):
        write_rows(out / (filename + ".csv"), records)
    paired_figure(out / "paired_tradeoffs.png", per_seed)
    print(f"{len(coverage)} training runs, {len(expected)} unique assessment frames, {len(paired)} paired rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    analyze(options.runs, options.out)
