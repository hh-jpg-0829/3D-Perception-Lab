"""Audit and rasterize the frozen LiDAR-WM-Lite KITTI continuous windows."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict
from functools import partial
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from perception_lab.evaluation.odometry import lidar_reference
from perception_lab.fusion.projection import read_odometry_calibration
from perception_lab.world_model.data import BEVGrid, anchor_frames, build_sample

SPLITS = ("train", "validation", "test")
AUTHORIZED = {"01", "04", "05", "07", "08", "09"}
GRID_KEYS = ("history", "future", "dynamic", "history_dynamic")


def json_output(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")


def csv_output(path, rows):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def check_config(config):
    if set(config["splits"]) != set(SPLITS):
        raise ValueError("Expected train, validation and test splits.")
    seen = set()
    for split in SPLITS:
        if not config["splits"][split]:
            raise ValueError(f"No sequences in {split}.")
        for seq, (start, end) in config["splits"][split].items():
            if seq not in AUTHORIZED or seq in seen:
                raise ValueError(f"Sealed, unknown or shared sequence: {seq}.")
            if type(start) is not int or type(end) is not int or not 0 <= start <= end:
                raise ValueError(f"Invalid raw range for {seq}.")
            seen.add(seq)
    anchor_frames([], config["history_offsets"], config["horizons"])
    return BEVGrid(**config["grid"])


def historical_manifest(path, allowed):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        records = {row["path"]: row["sha256"] for row in csv.DictReader(handle)
                   if row["sequence"] in allowed and row["sha256"]}
    return records


def audited_file(source, relative, expected, records, *, split, seq, kind, frame=None):
    """Check original bytes against the prior ingestion receipt and record evidence."""
    path = source / relative
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != expected.get(relative):
        raise ValueError(f"Historical SHA-256 missing or mismatch: {path}")
    records.append(dict(split=split, sequence=seq, kind=kind, frame=frame, path=path.as_posix(),
                        relative=relative, bytes=len(raw), sha256=digest))
    return raw


def _strict_ids(folder, suffix, expected, name):
    paths = list(folder.glob(f"*{suffix}"))
    if any(len(p.stem) != 6 or not p.stem.isascii() or not p.stem.isdecimal() for p in paths):
        raise ValueError(f"Malformed {name} filename: {folder}")
    available = {int(p.stem) for p in paths}
    if not expected <= available:
        raise ValueError(f"Missing {name} frames: {folder}: {sorted(expected - available)}")
    return available


def _audit_sequence(archive, seq, first, last, split, expected, records, stats, moving_ids):
    source = archive / ("data/v34_holdout/replication" if seq == "01" else "data/kitti_odometry")
    folder = f"sequences/{seq}"
    raw_ids = set(range(first, last + 1))
    scan_files = _strict_ids(source / folder / "velodyne", ".bin", raw_ids, "scan")
    label_files = _strict_ids(source / folder / "labels", ".label", raw_ids, "label")
    frame_key = partial(audited_file, source, expected=expected, records=records, split=split, seq=seq)
    pose_raw = frame_key(f"poses/{seq}.txt", kind="poses")
    frame_key(f"{folder}/calib.txt", kind="calib")
    camera = np.loadtxt(BytesIO(pose_raw), ndmin=2)
    calibration = read_odometry_calibration(source / folder / "calib.txt")
    if len(camera) <= last:
        raise ValueError(f"Sequence {seq} has only {len(camera)} camera poses for frame {last}.")
    poses = lidar_reference(camera, calibration.tr)
    camera_poses = dict(zip(range(first, last + 1), poses[first:last + 1], strict=True))
    scans, masks = {}, {}
    for frame in range(first, last + 1):
        scan = frame_key(f"{folder}/velodyne/{frame:06d}.bin", kind="scan", frame=frame)
        raw_label = frame_key(f"{folder}/labels/{frame:06d}.label", kind="labels", frame=frame)
        if not scan or len(scan) % 16 or len(raw_label) * 4 != len(scan):
            raise ValueError(f"Invalid XYZI or label length for {seq}/{frame:06d}.")
        points = np.frombuffer(scan, dtype="<f4").reshape(-1, 4)
        if not np.isfinite(points).all():
            raise ValueError(f"Nonfinite XYZI in {seq}/{frame:06d}.")
        semantics = np.frombuffer(raw_label, dtype="<u4") & np.uint32(0xFFFF)
        masks[frame] = np.isin(semantics, moving_ids)
        scans[frame] = points
        stats.append(dict(split=split, sequence=seq, frame=frame, points=len(points),
                          moving_points=int(masks[frame].sum())))
    errors = poses[:, :3, :3].transpose(0, 2, 1) @ poses[:, :3, :3] - np.eye(3)
    translation = np.linalg.norm(np.diff(poses[first:last + 1, :3, 3], axis=0), axis=1)
    timestamps = (source / folder / "times.txt").is_file()
    audit = dict(split=split, sequence=seq, first=first, last=last, frames=len(raw_ids),
                 scan_file_count=len(scan_files), label_file_count=len(label_files),
                 available_scan_range=[min(scan_files), max(scan_files)],
                 available_label_range=[min(label_files), max(label_files)],
                 pose_rows=len(poses), max_pose_rotation_orthogonality_error=float(np.max(np.abs(errors))),
                 translation_per_frame_m={"median": float(np.median(translation)),
                                          "max": float(np.max(translation))} if len(translation) else None,
                 times_file_exists=timestamps)
    return scans, camera_poses, masks, audit


def prepare(config_path, archive, output, workers):
    begin = perf_counter()
    raw_config = config_path.read_bytes()
    config = json.loads(raw_config)
    grid = check_config(config)
    offsets, horizons = config["history_offsets"], config["horizons"]
    moving_ids = np.array(config["dynamic_semantic_ids"], dtype=np.uint32)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "protocol.json").open("xb") as handle:
        handle.write(raw_config)
    manifest_paths = {
        "main": archive / "outputs/v33_20261129_124751/data/five_sequence_manifest.csv",
        "01": archive / "outputs/v34_round_20261129_b/ingest/verified.csv",
    }
    expected = {"main": historical_manifest(manifest_paths["main"], AUTHORIZED - {"01"}),
                "01": historical_manifest(manifest_paths["01"], {"01"})}
    source_rows, frame_rows, window_rows, audits = [], [], [], []
    split_report = {}
    for split in SPLITS:
        arrays = {k: [] for k in (*GRID_KEYS, "sequence", "frame")}
        for seq, (first, last) in config["splits"][split].items():
            scans, poses, masks, audit = _audit_sequence(
                archive, seq, first, last, split, expected["01" if seq == "01" else "main"],
                source_rows, frame_rows, moving_ids,
            )
            anchors = anchor_frames(list(scans), offsets, horizons)
            if not anchors:
                raise ValueError(f"No continuous windows for {split}/{seq}.")
            audit["windows"] = len(anchors)
            audit["anchor_range"] = [anchors[0], anchors[-1]]
            sample = partial(build_sample, scans=scans, poses=poses, moving_masks=masks, grid=grid,
                             history_offsets=offsets, horizons=horizons)
            num = len(anchors)
            result = {k: np.empty((num, len(offsets) if k.startswith("history") else len(horizons), *grid.shape),
                                  dtype=bool) for k in GRID_KEYS}
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for i, item in enumerate(pool.map(sample, anchors)):
                    anchor = anchors[i]
                    for key in GRID_KEYS:
                        result[key][i] = item[key]
                    window_rows.append(dict(
                        split=split, sequence=seq, anchor=anchor,
                        history_frames=" ".join(str(anchor + off) for off in offsets),
                        future_frames=" ".join(str(anchor + h) for h in horizons),
                    ))
            for key, values in result.items():
                arrays[key].append(values)
            arrays["sequence"].append(np.full(num, seq, dtype="U2"))
            arrays["frame"].append(np.asarray(anchors, dtype=np.int32))
            audit["moving_observed_frames"] = sum(int(mask.any()) for mask in masks.values())
            audit["moving_observed_points"] = sum(int(mask.sum()) for mask in masks.values())
            audits.append(audit)
            print(f"{split}/{seq}: {len(scans)} frames, {num} windows, {audit['moving_observed_frames']} moving frames", flush=True)
            del scans, poses, masks, sample
        merged = {key: np.concatenate(value) for key, value in arrays.items()}
        with (output / f"{split}.npz").open("xb") as handle:
            np.savez_compressed(handle, **merged, horizons=horizons, history_offsets=offsets)
        split_report[split] = dict(
            sequences=list(config["splits"][split]), windows=len(merged["frame"]),
            future_occupied_cells_by_horizon=merged["future"].sum(axis=(0, 2, 3)).tolist(),
            future_dynamic_cells_by_horizon=merged["dynamic"].sum(axis=(0, 2, 3)).tolist(),
            file=f"{split}.npz",
        )
    csv_output(output / "inputs.csv", source_rows)
    csv_output(output / "frames.csv", frame_rows)
    csv_output(output / "windows.csv", window_rows)
    report = dict(
        prepared_seconds=perf_counter() - begin, sources_count=len(source_rows), unique_scans=len(frame_rows),
        samples_count=len(window_rows), sequence_audit=audits, splits=split_report, grid=asdict(grid),
        resolution_shape=grid.shape, history_offsets=offsets, horizons=horizons,
        target_semantics="future observed returns in anchor LiDAR XYZ z band; no hit is not a free-space claim",
        clock="No timestamps used; offsets are raw frame steps and seconds at nominal rate are approximate",
        dynamic_semantic_ids=moving_ids.tolist(), sealed_sequence_raw_reads=0, protocol_sha256=sha256(raw_config).hexdigest(),
        prior_manifests={k: {"path": path.as_posix(), "sha256": sha256(path.read_bytes()).hexdigest()}
                         for k, path in manifest_paths.items()},
        python=sys.version, numpy=np.__version__, platform=platform.platform(), workers=workers, command=sys.argv,
    )
    report["evidence_sha256"] = {path.name: sha256(path.read_bytes()).hexdigest()
                                  for path in output.iterdir() if path.is_file()}
    json_output(output / "report.json", report)
    print(f"Completed {len(window_rows)} audited samples from {len(frame_rows)} unique scans.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Root of the existing data and experiment archive.")
    parser.add_argument("--config", type=Path, default=REPO / "configs/lidar_wm_data.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("--workers must be positive")
    prepare(args.config.resolve(), args.archive.resolve(), args.output.resolve(), args.workers)
