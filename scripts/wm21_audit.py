"""Audit unsealed KITTI sources, moving-instance coverage and model window identity."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from wm_prepare import check_config, csv_output, json_output
from wm_v2_distribution import summarize_group, validate_cache


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def runs(ids):
    groups = []
    for value in sorted(ids):
        if groups and groups[-1][1] == value - 1:
            groups[-1][1] = value
        else:
            groups.append([value, value])
    return groups


def inspect_candidates(roots):
    """Only stat whitelisted sequence paths; never recurse into sealed holdings."""
    result = []
    for seq in ("02", "03", "06", "10"):
        for root in roots:
            seqdir = root / "sequences" / seq
            scans = {int(p.stem) for p in (seqdir / "velodyne").glob("*.bin") if p.stem.isdecimal()}
            labels = {int(p.stem) for p in (seqdir / "labels").glob("*.label") if p.stem.isdecimal()}
            poses = root / "poses" / f"{seq}.txt"
            calib = seqdir / "calib.txt"
            pairs = runs(scans & labels)
            result.append(dict(sequence=seq, root=str(root), scans=len(scans), labels=len(labels),
                               paired_contiguous_ranges=json.dumps(pairs), poses=poses.is_file(),
                               calibration=calib.is_file(),
                               candidate_windows=sum(max(0, b-a+1-8) for a,b in pairs)
                               if poses.is_file() and calib.is_file() else 0))
    return result


def audit(v1, archive, out):
    config = json.loads((v1 / "data/protocol.json").read_bytes())
    grid = check_config(config)
    report = json.loads((v1 / "data/report.json").read_bytes())
    frozen = json.loads((v1 / "train/fit/frozen.json").read_bytes())
    if digest(v1 / "data/report.json") != frozen["data_audit_sha256"]:
        raise ValueError("Frozen cache report mismatch")
    out.mkdir(parents=True, exist_ok=False)
    records = list(csv.DictReader((v1 / "data/inputs.csv").read_text(encoding="utf8").splitlines()))
    if digest(v1 / "data/inputs.csv") != report["evidence_sha256"]["inputs.csv"]:
        raise ValueError("Raw index differs from freeze")
    expected = {row["path"]: row["sha256"] for row in records}
    roots = [archive / "data/kitti_odometry", archive / "data/v34_holdout/replication",
             Path(__file__).resolve().parents[1] / "data/kitti_odometry"]
    candidates = inspect_candidates(roots)
    csv_output(out / "candidate_inventory.csv", candidates)
    counts, windows, frames = [], [], []
    class_rows = []
    checked = 0
    for split, routes in config["splits"].items():
        file = v1 / "data" / f"{split}.npz"
        if digest(file) != report["evidence_sha256"][file.name]:
            raise ValueError(f"Unexpected original cache: {file}")
        with np.load(file, allow_pickle=False) as raw:
            cache = dict(raw)
        validate_cache(cache, split, report)
        for seq, (start, stop) in routes.items():
            root = roots[int(seq == "01")]
            folder = root / "sequences" / seq
            for path in (root / "poses" / f"{seq}.txt", folder / "calib.txt"):
                if digest(path) != expected[path.as_posix()]:
                    raise ValueError(f"Metadata mismatch: {path}")
                checked += 1
            group, _ = summarize_group(cache, split, seq)
            windows.extend(group)
            sums = Counter()
            for frame in range(start, stop + 1):
                scanfile = folder / "velodyne" / f"{frame:06d}.bin"
                labelfile = folder / "labels" / f"{frame:06d}.label"
                rawscan, rawlabel = scanfile.read_bytes(), labelfile.read_bytes()
                for raw, path in ((rawscan, scanfile), (rawlabel, labelfile)):
                    if hashlib.sha256(raw).hexdigest() != expected[path.as_posix()]:
                        raise ValueError(f"Raw bytes mismatch {path}")
                checked += 2
                xyzi = np.frombuffer(rawscan, "<f4").reshape(-1, 4)
                labels = np.frombuffer(rawlabel, "<u4")
                if len(xyzi) != len(labels) or not np.isfinite(xyzi).all():
                    raise ValueError(f"Bad scan/label rows {seq}/{frame}")
                sem = labels & 65535
                is_moving = (sem >= 252) & (sem <= 259)
                pts, tags = xyzi[is_moving, :3], labels[is_moving]
                roi = np.all((pts >= [grid.x[0], grid.y[0], grid.z[0]]) &
                             (pts < [grid.x[1], grid.y[1], grid.z[1]]), axis=1)
                instance = tags >> 16
                ids = np.unique(instance[instance != 0])
                roi_ids = np.unique(instance[roi & (instance != 0)])
                values = dict(raw_moving_points=len(pts), roi_moving_points=int(roi.sum()),
                              raw_identified_moving_instances=len(ids), roi_identified_moving_instances=len(roi_ids),
                              moving_points_without_instance=int((instance == 0).sum()))
                for scope, selected in (("scan", tags), ("roi", tags[roi])):
                    classes, n = np.unique(selected & 65535, return_counts=True)
                    for label, num in zip(classes, n):
                        class_rows.append(dict(sequence=seq, frame=frame, scope=scope,
                                               semantic_id=int(label), moving_points=int(num)))
                frames.append(dict(split=split, sequence=seq, frame=frame, **values))
                sums.update(values)
                sums["frames_with_raw_moving_points"] += bool(len(pts))
                sums["frames_with_roi_moving_points"] += bool(roi.any())
            counts.append(dict(split=split, sequence=seq, raw_frames=stop-start+1, **sums))
            print(f"Audit {split}/{seq} {start}..{stop}", flush=True)
    csv_output(out / "moving_instances_by_frame.csv", frames)
    csv_output(out / "moving_classes_by_frame.csv", class_rows)
    csv_output(out / "moving_source_by_sequence.csv", counts)
    csv_output(out / "dynamic_windows.csv", windows)
    json_output(out / "receipt.json", dict(raw_files_checked=checked, raw_windows=sum(row["windows"]
                for row in windows if row["horizon"]==1), raw_frames=len(frames),
                data_report_sha256=digest(v1/"data/report.json"), source_sha256=digest(Path(__file__)),
                candidates_searched=[str(root) for root in roots],
                resolved_counts="Per-frame distinct nonzero upper-16 instance IDs among moving-class returns",
                flow="Instance identity alone does not provide pointwise displacement, occlusion or voxel flow.",
                tables={p.name:digest(p) for p in out.glob("*.csv")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("v1", "archive", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    a = parser.parse_args()
    audit(a.v1, a.archive, a.out)
