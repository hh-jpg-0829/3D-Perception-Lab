"""Read-only R1 replay of two preregistered development frames; write a new audit folder.

Does not import the official scoring or recovery functions. The author of this
check contributed R0, so the observed-to-original consistency checks here do
not constitute an independent sign-off of the corruption generators.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import KDTree


FRAMES = (("04", 0), ("07", 359))
METRIC_CASES = ("clean", "beam_missing", "outlier_injection")
CONDITIONS = (*METRIC_CASES, "random_dropout", "sector_dropout", "gaussian_noise",
              "cross_talk", "incomplete_echo")
METHODS = ("no_processing", "sor", "ror", "voxel_representative", "range_fill")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read_rows(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def occupancy(points, cell):
    grid = np.floor(points[:, :2].astype(np.float64) / cell).astype(np.int64)
    # Integer (x,y) tuples use Python set operations, independently of production's
    # packed int32/uint64 representation.
    return set(map(tuple, grid.tolist()))


def verify_pair(tag, ref, source, removed, added, changed, marked, obs):
    require(obs.dtype == np.float32 and obs.shape == (len(source), 4), tag+" invalid XYZI")
    require(np.isfinite(obs).all(), tag+" nonfinite observation")
    for arr in (source, removed, added, changed):
        require(arr.dtype == np.int64 and arr.ndim == 1, tag+" index dtype/shape")
    require((source >= -1).all(), tag+" invalid source sentinel")
    require(np.array_equal(added, np.flatnonzero(source < 0)), tag+" added identities")
    require(marked.dtype == bool and np.array_equal(marked, source < 0), tag+" added flag")
    retained = source[source >= 0]
    require(np.array_equal(np.sort(np.r_[retained, removed]), np.arange(len(ref))),
            tag+" source/removed not a partition")
    require(np.all((0 <= changed) & (changed < len(obs)))
            and np.array_equal(np.unique(changed), changed), tag+" invalid changed rows")
    require(np.all(source[changed] >= 0), tag+" synthetic row labelled modified original")
    unchanged = source >= 0
    unchanged[changed] = False
    require(np.array_equal(ref[source[unchanged]], obs[unchanged]), tag+" untouched XYZI disagreement")


def restore_ledger(tag, obs, indices, generated):
    require(indices.dtype == np.int64 and indices.ndim == 1, tag+" method index format")
    require((indices >= -1).all(), tag+" method sentinel")
    retained = indices[indices >= 0]
    require((retained < len(obs)).all() and len(np.unique(retained)) == len(retained),
            tag+" invalid retained rows")
    require(generated.dtype == np.float32 and generated.shape == (int((indices < 0).sum()), 4)
            and np.isfinite(generated).all(), tag+" invalid synthesized points")
    recovered = np.empty((len(indices), 4), dtype=np.float32)
    recovered[indices >= 0] = obs[retained]
    recovered[indices < 0] = generated
    return recovered, retained


def audit_frame(scan_row, archive, tolerance, cell):
    sequence, frame = scan_row["sequence"], int(scan_row["frame"])
    path = Path(scan_row["path"])
    require(digest(path) == scan_row["sha256"], f"{path}: changed original")
    ref = np.fromfile(path, "<f4").reshape(-1, 4)
    ref_xyz = ref[:, :3].astype(np.float64)
    target = KDTree(ref_xyz)
    ref_cells = occupancy(ref, cell)
    folder = archive / f"{sequence}_{frame:06d}"
    measured = {(r["condition"], r["method"]): r for r in read_rows(folder/"scores.csv")}
    require(set(measured) == {(c, m) for c in CONDITIONS for m in METHODS}, "incomplete score ledger")
    checks = []
    for condition in CONDITIONS:
        trial = folder / condition
        with np.load(trial/"observation.npz", allow_pickle=False) as pair:
            obs, source, removed, added, changed, marked = (pair[k] for k in (
                "points", "source_index", "deleted_indices", "added_indices", "changed_indices", "is_generated"))
        tag = f"{sequence}/{frame:06d}/{condition}"
        verify_pair(tag, ref, source, removed, added, changed, marked, obs)
        for method in METHODS:
            row = measured[condition, method]
            with np.load(trial/(method+".npz"), allow_pickle=False) as ledger:
                recovered, retained = restore_ledger(tag+"/"+method, obs, ledger["input_index"], ledger["generated_points"])
            surviving = source[retained]
            generated = len(recovered) - len(retained)
            require(int(row["output_points"]) == len(recovered)
                    and int(row["generated_by_method"]) == generated
                    and int(row["injected_kept"]) == (surviving < 0).sum()
                    and int(row["original_rows_retained"]) == (surviving >= 0).sum(),
                    tag+"/"+method+" identity count mismatch")
            if method != "range_fill":
                require(generated == 0, tag+"/"+method+" generated unexpected points")
            if method in ("range_fill", "no_processing"):
                require(np.array_equal(retained, np.arange(len(obs))), tag+"/"+method+" missing observed row")
            calc = dict()
            if condition in METRIC_CASES:
                xyz = recovered[:, :3].astype(np.float64)
                reconstructed = KDTree(xyz)
                # Closed-radius ball occupancy gives independent P/R, avoiding
                # production's thresholding a single nearest-neighbour result.
                p = float(np.mean(target.query_ball_point(xyz, tolerance, return_length=True) > 0))
                r = float(np.mean(reconstructed.query_ball_point(ref_xyz, tolerance, return_length=True) > 0))
                cells = occupancy(recovered, cell)
                calc = dict(precision=p, recall=r, f_score=2*p*r/(p+r) if p+r else 0.,
                            bev_iou=len(ref_cells & cells) / len(ref_cells | cells),
                            chamfer_m=(np.mean(target.query(xyz)[0]) + np.mean(reconstructed.query(ref_xyz)[0]))/2)
            errors = {k: abs(v-float(row[k])) for k,v in calc.items()}
            require(all(e < 1e-12 for e in errors.values()), tag+"/"+method+" metric disagreement")
            checks.append(dict(sequence=sequence, frame=frame, condition=condition, method=method,
                               input_points=len(ref), observed=len(obs), output_points=len(recovered),
                               retained_original=int((surviving >= 0).sum()), retained_injected=int((surviving < 0).sum()),
                               generated=generated, geometry_scored=bool(calc),
                               max_abs_metric_delta=max(errors.values(), default=0.0),
                               **{k:calc.get(k) for k in ("precision","recall","f_score","bev_iou","chamfer_m")}))
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = json.loads((args.geometry/"protocol.json").read_text(encoding="utf8"))
    rows = {(r["sequence"], int(r["frame"])): r for r in read_rows(args.geometry/"input_manifest.csv")}
    records = []
    for key in FRAMES:
        records.extend(audit_frame(rows[key], args.geometry, protocol["config"]["metric_tolerance_m"],
                                   protocol["config"]["bev_cell_m"]))
        print("replayed", key, flush=True)
    with (args.output/"geometry_checks.csv").open("x", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    scored = sum(r["geometry_scored"] for r in records)
    summary = dict(frames=FRAMES, observations=2*len(CONDITIONS), ledgers=len(records),
                   geometry_comparisons=scored, scalar_results=scored*5,
                   max_abs_metric_delta=max(r["max_abs_metric_delta"] for r in records),
                   scorer_sha256=digest(Path(__file__)), protocol_sha256=digest(args.geometry/"protocol.json"),
                   argv=sys.argv, scope="R1 lineage and three-condition subset of geometric scores only; "
                   "reviewer contributed R0; no R0, R2 or overall independent sign-off.")
    (args.output/"receipt.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
