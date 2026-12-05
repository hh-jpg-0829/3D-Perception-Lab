"""Audit observed occupancy and moving-label prevalence in frozen WM caches."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np


ROUTES = {"train": {"04", "05", "08", "09"}, "validation": {"07"}, "test": {"01"}}
HORIZONS = (1, 3, 5)
HISTORY = (-3, -2, -1, 0)


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def validate_cache(data, split, report):
    n = report["splits"][split]["windows"]
    shape = tuple(report["resolution_shape"])
    for key, steps in (("history", HISTORY), ("history_dynamic", HISTORY),
                       ("future", HORIZONS), ("dynamic", HORIZONS)):
        arr = data[key]
        if arr.shape != (n, len(steps), *shape) or arr.dtype != np.bool_:
            raise ValueError(f"{split}: unexpected {key} cache format")
    if (data["sequence"].shape != (n,) or data["frame"].shape != (n,)
            or set(data["sequence"].tolist()) != ROUTES[split]
            or len(set(zip(data["sequence"], data["frame"], strict=True))) != n
            or tuple(data["horizons"]) != HORIZONS or tuple(data["history_offsets"]) != HISTORY):
        raise ValueError(f"{split}: unexpected sample identity or time offsets")
    for semantic, occupied in (("history_dynamic", "history"), ("dynamic", "future")):
        if np.any(data[semantic] & ~data[occupied]):
            raise ValueError(f"{split}: moving-label mask extends beyond occupied cells")
    for key in ("future", "dynamic"):
        expected = report["splits"][split][f"future_{'occupied' if key == 'future' else 'dynamic'}_cells_by_horizon"]
        if data[key].sum(axis=(0, 2, 3)).tolist() != expected:
            raise ValueError(f"{split}: {key} count differs from the frozen data report")


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def future_counts(region, occupied, moving, current_hit, prior_hit):
    selected_occupied = occupied & region
    selected_moving = moving & region
    new_moving = selected_moving & ~current_hit
    unseen_moving = selected_moving & ~prior_hit
    moving_per_window = selected_moving.sum(axis=(1, 2))
    new_per_window = new_moving.sum(axis=(1, 2))
    occupied_count = int(selected_occupied.sum())
    moving_count = int(moving_per_window.sum())
    cell_count = int(region.sum())
    return dict(
        windows=len(region), cell_occurrences=cell_count, future_observed_positive=occupied_count,
        future_no_return_negative=cell_count - occupied_count,
        future_occupied_without_moving_label=occupied_count - moving_count,
        future_moving_positive=moving_count, future_moving_label_negative=cell_count - moving_count,
        future_new_moving_positive=int(new_per_window.sum()),
        future_new_moving_label_negative=cell_count - int(new_per_window.sum()),
        future_moving_unseen_in_any_history=int(unseen_moving.sum()),
        windows_with_moving=int(np.count_nonzero(moving_per_window)),
        windows_with_new_moving=int(np.count_nonzero(new_per_window)),
        moving_share_of_observed=ratio(moving_count, occupied_count),
        moving_share_of_all_cells=ratio(moving_count, cell_count),
        moving_per_window_median=float(np.median(moving_per_window)),
        moving_per_window_p95=float(np.percentile(moving_per_window, 95)),
        new_moving_per_window_p95=float(np.percentile(new_per_window, 95)),
    )


def summarize_group(data, split, sequence):
    eligible = np.ones(len(data["sequence"]), dtype=bool) if sequence == "ALL" else data["sequence"] == sequence
    current_hit = data["history"][eligible, -1]
    prior_hit = data["history"][eligible].any(axis=1)
    prior_moving = data["history_dynamic"][eligible].any(axis=1)
    masks = {
        "all_cells": np.ones_like(prior_hit),
        "history_has_moving_label": prior_moving,
        "history_has_occupancy_without_moving_label": prior_hit & ~prior_moving,
        "no_occupancy_in_history": ~prior_hit,
    }
    future, moving = data["future"][eligible], data["dynamic"][eligible]
    totals, regions = [], []
    sums = ("cell_occurrences", "future_observed_positive", "future_no_return_negative",
            "future_occupied_without_moving_label", "future_moving_positive", "future_new_moving_positive",
            "future_moving_unseen_in_any_history")
    for i, horizon in enumerate(HORIZONS):
        group = dict(split=split, sequence=sequence, horizon=horizon)
        rows = [
            dict(**group, region=name,
                 **future_counts(mask, future[:, i], moving[:, i], current_hit, prior_hit))
            for name, mask in masks.items()
        ]
        if any(sum(r[key] for r in rows[1:]) != rows[0][key] for key in sums):
            raise ValueError(f"History regions do not partition these {split}/{sequence} counts")
        totals.append(rows[0])
        regions.extend(rows[1:])
    return totals, regions


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(run, output):
    inputs = run / "data"
    report_path = inputs / "report.json"
    freeze_path = run / "train/fit/frozen.json"
    freeze = json.loads(freeze_path.read_bytes())
    report_sha = sha256(report_path)
    if report_sha != freeze["data_audit_sha256"]:
        raise ValueError("Data report differs from the frozen training receipt")
    report = json.loads(report_path.read_bytes())
    totals, regions, hashes = [], [], {}
    for split, sequences in ROUTES.items():
        filename = f"{split}.npz"
        path = inputs / filename
        checksum = sha256(path)
        if (checksum != report["evidence_sha256"][filename]
                or split != "test" and checksum != freeze["data_hashes"][split]):
            raise ValueError(f"{filename} differs from the frozen data receipt")
        hashes[filename] = checksum
        with np.load(path, allow_pickle=False) as archive:
            data = {key: archive[key] for key in ("history", "history_dynamic", "future", "dynamic",
                                                  "sequence", "frame", "horizons", "history_offsets")}
        validate_cache(data, split, report)
        for sequence in ("ALL", *sorted(sequences)):
            group_totals, group_regions = summarize_group(data, split, sequence)
            totals.extend(group_totals)
            regions.extend(group_regions)
        del data
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "future_counts.csv", totals)
    write_csv(output / "history_conditioned_counts.csv", regions)
    definitions = {
        "cell_occurrences": "Anchor-window cell occurrences, not unique world positions.",
        "future_no_return_negative": "Zero in the binary observation target. It may include both free and unknown space.",
        "future_occupied_without_moving_label": "Any future measured return without a moving-tagged return in that cell. "
                                                 "This is a proxy for static occupancy, not proof of static geometry.",
        "future_moving_positive": "Any future return tagged moving (SemanticKITTI lower 16-bit labels 252–259) in the cell.",
        "future_moving_label_negative": "Complement of the future moving mask within the selected region. "
                                        "It includes no-return cells and occupied cells without a moving label.",
        "future_new_moving_positive": "Future moving mask intersected with cells unoccupied in the current anchor map.",
        "future_moving_unseen_in_any_history": "Future moving mask intersected with zero occupancy over all four inputs.",
        "future_new_moving_label_negative": "Complement of the new moving mask within the selected region.",
        "history_regions": "Mutually exclusive masks derived from history and its archived diagnostic labels only. "
                           "Labels do not feed models. History absence does not imply free space.",
        "window_percentiles": "Computed over all group windows, including windows with no positive moving cells.",
    }
    receipt = dict(
        argv=sys.argv, original_run=str(run), frozen_sha256=sha256(freeze_path), data_report_sha256=report_sha,
        cache_sha256=hashes, source_sha256=sha256(Path(__file__)), numpy=np.__version__, definitions=definitions,
        sequence_use={"01": "Prior holdout now used only for Phase 1 diagnosis", "00": "Sealed"},
        route_context={row["sequence"]: {key: row[key] for key in ("frames", "moving_observed_frames",
                        "moving_observed_points", "translation_per_frame_m")} for row in report["sequence_audit"]},
        total_rows=len(totals), region_rows=len(regions),
        output_sha256={p.name: sha256(p) for p in sorted(output.glob("*.csv"))},
    )
    with (output / "receipt.json").open("x", encoding="utf8") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Verified three caches. Wrote {len(totals)} split/sequence rows and {len(regions)} history-region rows.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True, help="Frozen V1 experiment root")
    cli.add_argument("--output", type=Path, required=True, help="New diagnostic directory")
    args = cli.parse_args()
    main(args.run, args.output)
