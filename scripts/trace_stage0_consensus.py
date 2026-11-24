"""重放 Stage 0 的固定 RANSAC 协议，解释每次刷新采样纪录后的 SVD 决策。"""

import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

from perception_lab.pointcloud import crop_roi, load_kitti_bin
from perception_lab.pointcloud import plane as model


DEFAULT_SCAN = Path(__file__).resolve().parents[1] / "data/kitti_odometry/sequences/04/velodyne/000000.bin"
MIN_BOUND = (-10, -12, -2.5)
MAX_BOUND = (35, 12, 2)
THRESHOLD_M = 0.10
ITERATIONS = 100


def trace_seed(xyz: np.ndarray, seed: int) -> list[dict]:
    """用正式的数值内核重放控制流，最后与公共接口逐点、逐系数核对。"""
    rng = np.random.default_rng(seed)
    raw_best = best_score = (0, -np.inf)
    best_mask = best_plane = None
    winning_draw = None
    rows = []

    def record(draw, local_round, event, previous, proposed, accepted, reason):
        rows.append(dict(seed=seed, draw=draw, local_round=local_round, event=event,
                         current_count=previous[0], current_rmse_m=-previous[1],
                         candidate_count=None if proposed is None else proposed[0],
                         candidate_rmse_m=None if proposed is None else -proposed[1],
                         accepted=accepted, reason=reason))

    for draw in range(1, ITERATIONS + 1):
        sample = xyz[rng.choice(len(xyz), size=3, replace=False)]
        plane = model._sample_plane(sample)
        if plane is None:
            continue
        score, mask = model._consensus(xyz, plane, THRESHOLD_M)
        if score[0] < 3 or score <= raw_best:
            continue
        record(draw, 0, "raw_best", raw_best, score, True, "new_raw_record")
        raw_best = score

        for local_round in range(1, model._MAX_LOCAL_ROUNDS + 1):
            refined = model._least_squares_plane(xyz[mask])
            if refined is None:
                record(draw, local_round, "svd", score, None, False, "no_stable_plane")
                break
            proposed, proposed_mask = model._consensus(xyz, refined, THRESHOLD_M)
            if proposed <= score:
                reason = "fewer_inliers" if proposed[0] < score[0] else "tied_count_no_rmse_gain"
                record(draw, local_round, "svd", score, proposed, False, reason)
                break
            unchanged = np.array_equal(mask, proposed_mask)
            reason = "unchanged_support" if unchanged else "strict_improvement"
            record(draw, local_round, "svd", score, proposed, True, reason)
            plane, mask, score = refined, proposed_mask, proposed
            if unchanged:
                break

        improved = score > best_score
        record(draw, None, "global", best_score, score, improved,
               "new_global_record" if improved else "no_global_improvement")
        if improved:
            best_score, best_mask, best_plane, winning_draw = score, mask, plane, draw

    api_plane, api_mask = model.fit_plane_ransac(
        xyz, distance_threshold=THRESHOLD_M, max_iterations=ITERATIONS, seed=seed
    )
    if best_plane is None:
        raise AssertionError("Replay found no model although the public API succeeded.")
    if best_plane[np.argmax(np.abs(best_plane[:3]))] < 0:
        best_plane = -best_plane
    np.testing.assert_array_equal(best_mask, api_mask)
    np.testing.assert_array_equal(best_plane, api_plane)
    record(winning_draw, None, "api_check", best_score, best_score, True, "identical_mask_and_plane")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan", type=Path, default=DEFAULT_SCAN)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=range(20))
    args = parser.parse_args()
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be distinct nonnegative integers.")
    output = args.output_dir / "trace.csv"
    if output.exists():
        parser.error(f"Trace already exists: {output}")
    scan = args.scan.resolve(strict=True)
    raw = load_kitti_bin(scan)
    roi = crop_roi(raw, MIN_BOUND, MAX_BOUND)
    xyz = np.ascontiguousarray(roi[:, :3], dtype=np.float64)
    metadata = dict(scan=str(scan), scan_sha256=sha256(scan.read_bytes()).hexdigest(),
                    model_sha256=sha256(Path(model.__file__).read_bytes()).hexdigest(),
                    raw_points=len(raw), roi_points=len(xyz), roi_min=MIN_BOUND, roi_max=MAX_BOUND,
                    threshold_m=THRESHOLD_M, iterations=ITERATIONS)
    rows = []
    for seed in args.seeds:
        events = trace_seed(xyz, seed)
        rows.extend(row | metadata for row in events)
        print(f"seed={seed} verified; inliers={events[-1]['current_count']} "
              f"winning_draw={events[-1]['draw']}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} events to {output}")


if __name__ == "__main__":
    main()
