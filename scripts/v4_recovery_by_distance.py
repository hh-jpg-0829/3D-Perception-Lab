"""Measure new coverage and generated-point accuracy in horizontal range bands."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from v4_geometry_benchmark import save_csv


def range_bins(points):
    distance = np.hypot(points[:, 0].astype(float), points[:, 1].astype(float))
    return np.searchsorted([20.0, 40.0], distance, side="right")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    per_frame, totals = [], defaultdict(Counter)
    with (args.geometry / "input_manifest.csv").open(encoding="utf8", newline="") as stream:
        manifest = list(csv.DictReader(stream))
    for row in manifest:
        clean = np.fromfile(row["path"], dtype="<f4").reshape(-1, 4)[:, :3]
        clean_tree = cKDTree(clean)
        for condition in ("random_dropout", "sector_dropout", "beam_missing", "incomplete_echo"):
            folder = args.geometry / f"{row['sequence']}_{int(row['frame']):06d}" / condition
            with np.load(folder / "observation.npz") as obs, np.load(folder / "range_fill.npz") as rec:
                deleted = clean[obs["deleted_indices"]]
                generated = rec["generated_points"][:, :3]
                unsupported = cKDTree(obs["points"][:, :3]).query(deleted)[0] > 0.20
            acquired = cKDTree(generated).query(deleted)[0] <= 0.20
            plausible = clean_tree.query(generated)[0] <= 0.20
            deleted_bin, generated_bin = range_bins(deleted), range_bins(generated)
            for i, label in enumerate(("[0,20)", "[20,40)", "[40,inf)")):
                holes = unsupported & (deleted_bin == i)
                own_bin = generated_bin == i
                measures = dict(deleted=int((deleted_bin == i).sum()),
                                unsupported=int(holes.sum()), newly_supported=int((holes & acquired).sum()),
                                generated=int(own_bin.sum()), generated_near_reference=int((own_bin & plausible).sum()))
                totals[condition, label].update(measures)
                per_frame.append(dict(sequence=row["sequence"], frame=row["frame"], condition=condition,
                                      horizontal_range_m=label, **measures))
    save_csv(args.output / "frames.csv", per_frame)
    pooled = []
    for (condition, label), counts in totals.items():
        pooled.append(dict(condition=condition, horizontal_range_m=label, **counts,
                           new_coverage=counts["newly_supported"] / counts["unsupported"] if counts["unsupported"] else None,
                           generated_precision=counts["generated_near_reference"] / counts["generated"] if counts["generated"] else None))
    save_csv(args.output / "pooled.csv", pooled)
    print(f"{len(manifest)} scans, {len(per_frame)} frame/condition/range rows, {len(pooled)} pooled cells")


if __name__ == "__main__":
    main()
