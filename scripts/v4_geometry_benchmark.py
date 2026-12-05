"""Evaluate simulated corruptions on paired KITTI scans. Always write to a new directory."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import platform
import shutil
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.spatial import cKDTree

from perception_lab.pointcloud.kitti import load_kitti_bin
from perception_lab.robustness.v4_pairs import corrupt_scan
from perception_lab.robustness.v4_recovery import geometry_metrics, recover_scan

ROOT = Path(__file__).resolve().parents[1]


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def save_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ratio(a, b):
    return a / b if b else None


def score_provenance(clean, pair, recovered, tol):
    """Use source bookkeeping only AFTER recovery. Fractions condition on actual counts."""
    input_id = recovered.input_index
    kept = input_id[input_id >= 0]
    genuine_observations = pair.source_index >= 0
    kept_genuine = int(np.sum(genuine_observations[kept]))
    injected_kept = len(kept) - kept_genuine
    new_points = recovered.points[input_id < 0, :3]
    hole_rows = pair.deleted_indices
    fill_hits = 0
    if len(hole_rows) and len(new_points):
        distances, _ = cKDTree(new_points).query(clean[hole_rows, :3], k=1)
        fill_hits = int(np.count_nonzero(distances <= tol))
    rejected_changed = len(np.setdiff1d(pair.changed_indices, kept))
    return dict(original_rows_retained=kept_genuine, injected_kept=injected_kept,
                point_retention=ratio(len(kept),len(pair.source_index)),
                generated_by_method=len(new_points), removed_reference_rows=len(hole_rows),
                removed_rows_near_generated=fill_hits,
                removed_row_fill_recall=ratio(fill_hits, len(hole_rows)),
                original_observed_retention=ratio(kept_genuine, int(genuine_observations.sum())),
                injected_rejection=ratio(len(pair.added_indices)-injected_kept, len(pair.added_indices)),
                changed_row_rejection=ratio(rejected_changed, len(pair.changed_indices)))


def run_frame(job):
    row, out, config = job
    raw_path = Path(row["path"])
    if fingerprint(raw_path) != row["sha256"]:
        raise ValueError(f"Changed scan {raw_path}")
    clean = load_kitti_bin(raw_path)
    stem = f"{row['sequence']}_{row['frame']:06d}"
    folder = out / stem
    folder.mkdir()
    counts, scores = [], []
    for condition in config["conditions"]:
        trial = folder / condition
        trial.mkdir()
        start = perf_counter()
        pair = corrupt_scan(clean, condition, seed=row["seed"])
        obs_ms = 1000 * (perf_counter() - start)
        original = pair.source_index[pair.source_index >= 0]
        if not np.array_equal(np.sort(np.r_[original, pair.deleted_indices]), np.arange(len(clean))):
            raise ValueError(f"Original indices do not partition {stem}/{condition}")
        if not np.array_equal(np.flatnonzero(pair.is_generated), pair.added_indices):
            raise ValueError(f"Synthetic row indices disagree for {stem}/{condition}")
        np.savez_compressed(trial/"observation.npz",points=pair.points, source_index=pair.source_index,
                            deleted_indices=pair.deleted_indices, added_indices=pair.added_indices,
                            changed_indices=pair.changed_indices, is_generated=pair.is_generated)
        save_json(trial/"metadata.json", pair.metadata)
        key = dict(sequence=row["sequence"],frame=row["frame"],condition=condition,seed=row["seed"])
        counts.append(dict(**key,original=len(clean),observed=len(pair.points),deleted=len(pair.deleted_indices),
                           added=len(pair.added_indices),changed=len(pair.changed_indices),corrupt_ms=obs_ms))
        for method in config["methods"]:
            start = perf_counter()
            result = recover_scan(pair.points, method)
            method_ms = (perf_counter()-start)*1000
            generated = result.input_index < 0
            keep = ~generated
            if not np.array_equal(result.points[keep], pair.points[result.input_index[keep]]):
                raise ValueError(f"Reconstruction ledger would omit modified measurements: {method}")
            np.savez_compressed(trial/f"{method}.npz",input_index=result.input_index,
                                generated_points=result.points[generated])
            geometry = geometry_metrics(clean, result.points, tolerance=config["metric_tolerance_m"],
                                        bev_cell=config["bev_cell_m"])
            provenance = score_provenance(clean, pair, result, config["metric_tolerance_m"])
            scores.append(dict(**key,method=method,observed_points=len(pair.points),output_points=len(result.points),
                               method_ms=method_ms,**geometry,**provenance))
    save_csv(folder/"observations.csv", counts)
    save_csv(folder/"scores.csv", scores)
    return counts, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Odometry root containing sequences/")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=ROOT/"configs/v4_geometry_benchmark.json")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf8"))
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    for sequence, frames in config["frames"].items():
        for frame in frames:
            path = args.data / "sequences" / sequence / "velodyne" / f"{frame:06d}.bin"
            records.append(dict(sequence=sequence, frame=frame, path=path.as_posix(), sha256=fingerprint(path),
                                seed=config["seed_base"]+int(sequence)*100000+frame))
    save_csv(args.output/"input_manifest.csv",records)
    sources = [Path(__file__), args.config, ROOT/"configs/v4_conditions.json",ROOT/"configs/v4_recovery.json",
               ROOT/"src/perception_lab/robustness/v4_pairs.py",ROOT/"src/perception_lab/robustness/v4_recovery.py"]
    frozen = args.output / "parameters_and_source"
    frozen.mkdir()
    for source in sources:
        shutil.copyfile(source, frozen/source.name)
    save_json(args.output/"protocol.json",dict(config=config, argv=sys.argv, workers=args.workers, python=sys.version,
              platform=platform.platform(), numpy=np.__version__, scipy=scipy.__version__,
              input_manifest_sha256=fingerprint(args.output/"input_manifest.csv"),
              sources={p.name:fingerprint(p) for p in sources},paired_reference="same original observed scan",
              identity_rule="measurement -> corrupted row -> original row; -1 in recovery map only means newly synthesized by recovery"))
    jobs = [(row,args.output,config) for row in records]
    all_counts, all_scores = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, (counts,scores) in enumerate(pool.map(run_frame,jobs)):
            all_counts.extend(counts)
            all_scores.extend(scores)
            print(f"{index+1}/{len(jobs)} | {scores[0]['sequence']}/{scores[0]['frame']:06d} | {len(scores)} method results",flush=True)
    save_csv(args.output/"observations.csv",all_counts)
    save_csv(args.output/"scores.csv",all_scores)
    save_json(args.output/"completed.json",dict(frames=len(records),observations=len(all_counts),method_results=len(all_scores),
                                                observations_sha256=fingerprint(args.output/"observations.csv"),
                                                scores_sha256=fingerprint(args.output/"scores.csv")))


if __name__ == "__main__":
    main()
