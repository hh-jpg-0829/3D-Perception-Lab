"""Freeze one 150-frame window per drive from official KITTI camera poses only."""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import file_digest, sha256
from itertools import permutations
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from audit_kitti07_window import WINDOW, analyze
from fetch_kitti_subset import SMALL_SHA256


PROJECT = Path(__file__).resolve().parents[1]
SEQUENCES = ("05", "08", "09")
# Desired signatures (travel m, absolute net heading deg, cumulative heading deg).
# Assign signatures jointly rather than assuming a sequence has a particular road type.
TARGETS = {"low_turn": (175, 0, 5), "one_turn": (120, 90, 100),
           "opposing_turns": (110, 0, 150)}
SCALES = np.array([40., 25., 35.])


def choose(windows):
    choices = {}
    for seq, (_, net, turn, distance) in windows.items():
        features = np.column_stack((distance, np.abs(net), turn))
        for profile, target in TARGETS.items():
            score = np.sum(((features - target) / SCALES) ** 2, axis=1)
            i = int(np.argmin(score))
            choices[seq, profile] = (i, float(score[i]))
    seqs = sorted(windows)
    assignment = min(permutations(TARGETS),
                     key=lambda order: sum(choices[s, p][1] for s, p in zip(seqs, order)))
    return {s: (p, *choices[s, p]) for s, p in zip(seqs, assignment)}


def write_once(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Frozen file differs: {path}")
        return
    with path.open("xb") as stream:
        stream.write(data)


def freeze(poses_zip, scope_path, out):
    out.mkdir(parents=True, exist_ok=True)
    with poses_zip.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != SMALL_SHA256["poses"]:
            raise ValueError("Pose archive differs from pinned official download")
    windows, provenance = {}, {}
    with ZipFile(poses_zip) as z:
        for seq in SEQUENCES:
            raw = z.read(f"dataset/poses/{seq}.txt")
            poses = np.loadtxt(raw.splitlines()).reshape(-1, 3, 4)
            rot = poses[:, :, :3]
            if (not np.isfinite(poses).all() or len(poses) < WINDOW or
                    not np.allclose(rot.transpose(0, 2, 1) @ rot, np.eye(3), rtol=0, atol=1e-5)
                    or not np.allclose(np.linalg.det(rot), 1, rtol=0, atol=1e-5)):
                raise ValueError(f"Invalid official poses for {seq}")
            windows[seq] = analyze(poses)
            provenance[seq] = {"poses": len(poses), "sha256": sha256(raw).hexdigest()}
    assignments = choose(windows)
    layout = json.loads((PROJECT / "configs/v2_dataset_scope.json").read_bytes())["dataset_layout"]
    scope = {"frame_ranges": "inclusive", "window_frames": WINDOW, "dataset_layout": layout,
             "sequences": {}, "development": {"04": [0, 270], "07": [327, 476]},
             "selection": {"method": "Minimum total standardized squared distance across all six "
                            "drive/profile permutations. Earliest window and first profile ordering break ties.",
                           "features": ["travel_m", "abs_net_turn_deg", "abs_turn_sum_deg"],
                           "targets": TARGETS, "scales": SCALES.tolist(),
                           "selected_using": "official KITTI poses only", "poses": provenance,
                           "pose_archive_sha256": SMALL_SHA256["poses"]}}
    for seq, (profile, i, score) in assignments.items():
        _, net, turn, distance = windows[seq]
        scope["sequences"][seq] = {"scans": [i, i+WINDOW-1], "trajectory_profile": profile,
                                   "net_turn_deg": float(net[i]), "abs_turn_sum_deg": float(turn[i]),
                                   "travel_m": float(distance[i]), "target_score": score}
    data = (json.dumps(scope, indent=2) + "\n").encode()
    write_once(scope_path, data)
    write_once(out/"frozen_scope.json", data)
    if not (out/"freeze_receipt.json").exists():
        receipt = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "scope_sha256": sha256(data).hexdigest(),
                   "selector_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                   "poses_source": "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_poses.zip",
                   "algorithm_results_examined": False}
        write_once(out/"freeze_receipt.json", json.dumps(receipt, indent=2).encode())
    if not (out/"all_pose_windows.csv").exists():
        with (out/"all_pose_windows.csv").open("x", newline="") as f:
            w = csv.writer(f)
            w.writerow(("sequence", "first", "last", "net_turn_deg", "abs_turn_sum_deg", "travel_m"))
            for seq, (starts, net, turn, distance) in windows.items():
                w.writerows((seq, i, i+WINDOW-1, net[i], turn[i], distance[i]) for i in starts)
    print(json.dumps(scope["sequences"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poses-zip", type=Path, required=True)
    parser.add_argument("--scope", type=Path, default=PROJECT/"configs/v33_data_scope.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    freeze(args.poses_zip, args.scope, args.output)
