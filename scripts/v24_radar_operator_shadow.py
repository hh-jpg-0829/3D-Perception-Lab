"""Read-only shadow benchmark of exact planar radar matching on causal training windows."""
import argparse
import json
import platform
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts import v23_full_perf_radar as base

_REFERENCE_NEAREST = base.v5.nearest


def nearest_indexed(xy, radar_xy, valid, row_ids):
    """Use an exact spatial index then recompute the frozen closed-radius test and resolve ties."""
    rows = np.flatnonzero(valid)
    result = np.full(len(xy), -1, dtype=np.int64)
    if not len(rows) or not len(xy):
        return result
    points = radar_xy[rows]
    # The formal association uses FP64 for radar_xy. Preserve the reference's native
    # arithmetic for other dtypes and its behaviour for nonfinite coordinates.
    if (np.result_type(xy, points) != np.float64 or not np.isfinite(xy).all()
            or not np.isfinite(points).all()):
        return _REFERENCE_NEAREST(xy, radar_xy, valid, row_ids)
    if len(rows) == 1:
        squared = ((xy - points[0]) ** 2).sum(axis=1)
        result[squared <= 2.25] = rows[0]
        return result
    # query uses FP64 Euclidean distance. Recheck near-equal first/second distances
    # with the original NumPy squared distances and original-row tie break.
    dist, local = cKDTree(points).query(xy, k=2, workers=1)
    if not np.isfinite(dist).all():
        return _REFERENCE_NEAREST(xy, radar_xy, valid, row_ids)
    nearest = rows[local[:, 0]]
    squared = ((xy - radar_xy[nearest]) ** 2).sum(axis=1)
    inside = squared <= 2.25
    result[inside] = nearest[inside]
    tied = ((dist[:, 1] - dist[:, 0]) <= 8 * np.spacing(dist[:, 1])) & (dist[:, 0] <= 1.50000000000001)
    if tied.any():
        result[tied] = _REFERENCE_NEAREST(xy[tied], radar_xy, valid, row_ids)
    return result


def run(args):
    if args.repeats < 3 or args.windows < 1:
        raise ValueError("Use at least three repeats and a positive number of windows")
    manifest = json.loads((args.manifest / "audit.json").read_bytes())
    split = {"v1.0-mini": "mini_smoke", "v1.0-trainval": "train"}[manifest["dataset"]]
    data = base.FullDataset(args.root, args.manifest, split, None, "M7", 0)
    windows = base.choose_windows(data, args.windows)
    if len(windows) != args.windows:
        raise ValueError("Insufficient causal training windows")
    args.output.mkdir(parents=True, exist_ok=False)
    methods = ("frozen_both_controls", "indexed_both_controls", "gated_only", "indexed_gated_only")
    roster = [dict(scene=w["scene"], anchor=w["anchor"]) for w in windows]
    protocol = dict(dataset=manifest["dataset"], roster=roster, repeats=args.repeats,
                    runtime=platform.platform(), numpy=np.__version__, scipy=__import__("scipy").__version__,
                    source_sha256={p.name: base.sha(p) for p in [Path(__file__), Path(base.__file__),
                        Path(base.v5.__file__)]}, audit_sha256=base.sha(args.manifest / "audit.json"),
                    clock="wall time from historical file reads through T3 motion input; warm OS cache")
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf8")
    rows = []
    prior = base.MotionPriorInterface()
    for i, w in enumerate(windows):
        # In addition to the T3-consumed fields, check the ungated control on every
        # actual nearest-neighbour call before timing; timing never includes this double work.
        def checked_nearest(*args):
            expected = _REFERENCE_NEAREST(*args)
            base.assert_exact(expected, nearest_indexed(*args))
            return expected

        def compute(name, nearest_override=None):
            assoc = base.v5.associations if name.endswith("both_controls") else base.gated_associations
            nearest = nearest_override or (nearest_indexed if name.startswith("indexed") else _REFERENCE_NEAREST)
            with patch.object(base.v5, "nearest", nearest):
                sweeps = base.build_probe_history(data, w, assoc)
            return sweeps, prior(sweeps, w["anchor_us"]).for_transformer()

        reference = compute(methods[0], checked_nearest)
        for name in methods:
            base.assert_exact(reference, compute(name))
        for repeat in range(args.repeats):
            start = (i + repeat) % len(methods)
            for name in (methods[start:] + methods[:start]):
                t0 = perf_counter_ns()
                value = compute(name)
                elapsed = (perf_counter_ns() - t0) / 1e6
                del value
                rows.append(dict(**roster[i], repeat=repeat, method=name, milliseconds=elapsed))
    base.write_csv(args.output / "timing.csv", rows)
    summary = {}
    for name in methods:
        values = [r["milliseconds"] for r in rows if r["method"] == name]
        summary[name] = dict(p50_ms=float(np.median(values)), p95_ms=float(np.percentile(values, 95)),
                             windows_per_s=1000 / float(np.mean(values)))
    result = dict(exact_windows=len(windows), timed_calls=len(rows), methods=summary)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "manifest", "output"):
        cli.add_argument("--" + flag, type=Path, required=True)
    cli.add_argument("--windows", type=int, default=15)
    cli.add_argument("--repeats", type=int, default=4)
    run(cli.parse_args())
