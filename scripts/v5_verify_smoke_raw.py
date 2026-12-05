"""Verify frozen nuScenes smoke inputs on disk. No detector, predictions or labels."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import hashlib
import json
from math import hypot
from pathlib import Path

import numpy as np

if __package__:
    from .v5_smoke_manifest import SWEEPS, by_token, filename, table
else:
    from v5_smoke_manifest import SWEEPS, by_token, filename, table


RADAR_FIELDS = ("x y z dyn_prop id rcs vx vy vx_comp vy_comp is_quality_valid ambig_state "
                "x_rms y_rms invalid_state pdh0 vx_rms vy_rms").split()
RADAR_FLOATS = {"x", "y", "z", "vx", "vy", "rcs", "vx_comp", "vy_comp"}
ERRORS = (ValueError, KeyError, OSError, TypeError, OverflowError, IndexError)


def inspect_radar(path):
    with path.open("rb") as stream:
        header = {}
        for _ in range(40):
            tokens = stream.readline(2048).decode("ascii").strip().split()
            if tokens and not tokens[0].startswith("#"):
                key = tokens[0]
                if key in header:
                    raise ValueError(f"Duplicate PCD header field {key}")
                header[key] = tokens[1:]
                if key == "DATA":
                    break
        header_size = stream.tell()
        payload = stream.read()
    if (header.get("DATA") != ["binary"] or header["FIELDS"] != RADAR_FIELDS
            or header["COUNT"] != ["1"] * 18 or header["HEIGHT"] != ["1"]):
        raise ValueError("Expected nuScenes binary radar PCD with 18 scalar fields")
    dtype = []
    for name, size, kind in zip(RADAR_FIELDS, header["SIZE"], header["TYPE"], strict=True):
        valid = ((kind == "F" and size == "4") if name in RADAR_FLOATS
                 else (kind in ("I", "U") and size == ("2" if name == "id" else "1")))
        if not valid:
            raise ValueError(f"Unexpected PCD layout for {name}")
        dtype.append((name, "<" + kind.lower() + size))
    dtype = np.dtype(dtype)
    count = int(header["POINTS"][0])
    if count < 1 or int(header["WIDTH"][0]) != count:
        raise ValueError("Inconsistent nuScenes PCD width/point count")
    nbytes = count * dtype.itemsize
    tail = payload[nbytes:]
    if len(payload) < nbytes or (tail not in (b"", b"\n", b"\r\n") and
                                 not (len(tail) == 4096 - header_size and not any(tail))):
        raise ValueError("Truncated PCD or invalid trailing bytes")
    rows = np.frombuffer(payload, dtype=dtype, count=count)
    # Devkit treats NaN in the first point as its empty marker. Do not hide
    # additional records behind such a marker if a malformed file contains them.
    if count == 1 and any(np.isnan(rows[k][0]) for k in RADAR_FLOATS):
        return 0, True
    if any(not np.isfinite(rows[k]).all() for k in RADAR_FLOATS):
        raise ValueError("Nonfinite radar fields outside a singleton empty scan")
    return count, False


def check_transform(record):
    q = np.asarray(record["rotation"], dtype=np.float64)
    t = np.asarray(record["translation"], dtype=np.float64)
    if (q.shape != (4,) or t.shape != (3,) or not np.isfinite(q).all()
            or not np.isfinite(t).all() or abs(hypot(*q) - 1.0) > 1e-4):
        raise ValueError("Expected finite translation and unit wxyz quaternion")


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def emit(path, rows, columns):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def inspect(root, meta, anchors, members, out, expected_count):
    summary = {"expected_anchor_count": expected_count, "frozen_anchor_count": len(anchors),
               "scope": "Raw LiDAR/RADAR records and metadata only. Detector inference untested."}
    errors = []
    frozen = [m["relative_filename"] for m in members]
    if len(anchors) != expected_count or len({a["sample_token"] for a in anchors}) != len(anchors):
        errors.append("Anchor count mismatch or duplicate frozen sample tokens")
    if len(frozen) != len(set(frozen)):
        errors.append("Duplicate frozen member filenames")
    samples = by_token(table(meta, "sample"))
    scenes = by_token(table(meta, "scene"))
    calibrations = by_token(table(meta, "calibrated_sensor"))
    sensors = by_token(table(meta, "sensor"))
    wanted = {samples[a["sample_token"]]["scene_token"] for a in anchors}
    lidars, keys, radars = {}, {}, defaultdict(list)
    for row in table(meta, "sample_data"):
        scene = samples[row["sample_token"]]["scene_token"]
        if scene not in wanted:
            continue
        calib = calibrations[row["calibrated_sensor_token"]]
        channel = sensors[calib["sensor_token"]]["channel"]
        if channel == "LIDAR_TOP":
            if row["token"] in lidars:
                raise ValueError("Duplicate LiDAR token")
            lidars[row["token"]] = row
            if row["is_key_frame"]:
                if row["sample_token"] in keys:
                    raise ValueError("Duplicate LiDAR keyframe for sample")
                keys[row["sample_token"]] = row
        elif channel == "RADAR_FRONT":
            radars[scene].append(row)
    times = {}
    for scene, rows in radars.items():
        rows.sort(key=lambda r: r["timestamp"])
        times[scene] = [r["timestamp"] for r in rows]
        if len(set(times[scene])) != len(rows):
            raise ValueError(f"Ambiguous RADAR_FRONT timestamps in {scene}")

    records, refs, histories, anchor_rows = {}, Counter(), [], []
    for a in anchors:
        token = a["sample_token"]
        history, anchor_error = [], ""
        try:
            sample = samples[token]
            scene = sample["scene_token"]
            if scenes[scene]["name"] != a["scene_name"] or sample["timestamp"] != int(a["sample_timestamp_us"]):
                raise ValueError("Frozen scene name or sample timestamp mismatch")
            row = keys[token]
            for index in range(SWEEPS):
                pos = bisect_right(times.get(scene, ()), row["timestamp"]) - 1
                radar = radars[scene][pos] if pos >= 0 else None
                entry = dict(sample_token=token, index=index, lidar="", lidar_us=row["timestamp"],
                             radar="", radar_us="")
                for key, channel, item in (("lidar", "LIDAR_TOP", row), ("radar", "RADAR_FRONT", radar)):
                    if item is None:
                        continue
                    rel = filename(item, channel)
                    if rel in records and records[rel]["token"] != item["token"]:
                        raise ValueError(f"Conflicting sensor records for {rel}")
                    records[rel] = item
                    refs[rel] += 1
                    entry[key] = rel
                    entry[key+"_us"] = item["timestamp"]
                history.append(entry)
                if not row["prev"] or index+1 == SWEEPS:
                    break
                prev = lidars.get(row["prev"])
                if (prev is None or prev["timestamp"] >= row["timestamp"]
                        or prev["next"] != row["token"] or samples[prev["sample_token"]]["scene_token"] != scene):
                    raise ValueError("Broken LiDAR history or scene boundary")
                row = prev
        except ERRORS as e:
            anchor_error = str(e)
            errors.append(f"{token}: {e}")
        histories.extend(history)
        anchor_rows.append(dict(sample_token=token, scene_name=a["scene_name"],
                                current_lidar=history[0]["lidar"] if history else "",
                                measured_scans=len(history), error=anchor_error))
    missing = sorted(set(refs) - set(frozen))
    extra = sorted(set(frozen) - set(refs))
    if missing or extra:
        errors.append(f"Frozen member set mismatch: missing={missing}, extra={extra}")
    for m in members:
        if m.get("window_references") and int(m["window_references"]) != refs[m["relative_filename"]]:
            errors.append("Frozen reference count mismatch: "+m["relative_filename"])

    needed = {r["ego_pose_token"] for r in records.values()}
    poses = by_token([r for r in table(meta, "ego_pose") if r["token"] in needed])
    root = root.resolve()
    file_rows, bad = [], set()
    totals = dict(lidar_files_ok=0, radar_files_ok=0, lidar_points=0,
                  radar_records_without_state_filter=0, radar_empty_sentinel_files=0)
    for rel, r in sorted(records.items()):
        err, points, sentinel, size = "", 0, False, 0
        lidar = rel.endswith(".pcd.bin")
        try:
            check_transform(calibrations[r["calibrated_sensor_token"]])
            check_transform(poses[r["ego_pose_token"]])
            path = (root / rel).resolve()
            if not path.is_relative_to(root):
                raise ValueError("Sensor path escaped input root")
            size = path.stat().st_size
            if lidar:
                if size < 20 or size % 20:
                    raise ValueError(f"Invalid N x 5 float32 length: {size}")
                values = np.fromfile(path, dtype="<f4").reshape(-1, 5)
                if len(values) * 20 != size or not np.isfinite(values).all():
                    raise ValueError("Incomplete or nonfinite LiDAR")
                points = len(values)
            else:
                points, sentinel = inspect_radar(path)
            totals["lidar_points" if lidar else "radar_records_without_state_filter"] += points
            totals["lidar_files_ok" if lidar else "radar_files_ok"] += 1
            totals["radar_empty_sentinel_files"] += int(sentinel)
        except ERRORS as e:
            err = str(e)
            bad.add(rel)
            errors.append(f"{rel}: {e}")
        file_rows.append(dict(relative_filename=rel, bytes=size, points=points, empty_sentinel=sentinel, error=err))
    affected = {r["sample_token"] for r in histories if r["lidar"] in bad or r["radar"] in bad}
    for a in anchor_rows:
        if a["sample_token"] in affected and not a["error"]:
            a["error"] = "Invalid sensor file or transform; see raw_files.csv"
    emit(out/"raw_files.csv", file_rows, ["relative_filename", "bytes", "points", "empty_sentinel", "error"])
    emit(out/"anchor_checks.csv", anchor_rows, ["sample_token", "scene_name", "current_lidar", "measured_scans", "error"])
    emit(out/"sweep_checks.csv", histories, ["sample_token", "index", "lidar", "lidar_us", "radar", "radar_us"])
    return dict(summary, **totals, errors=errors, passed=not errors, frozen_members=len(frozen),
                checked_members=len(file_rows), failed_members=len(bad),
                anchors_with_valid_raw_history=sum(not x["error"] for x in anchor_rows),
                short_histories=sum(a["measured_scans"] < SWEEPS for a in anchor_rows),
                sweeps_without_past_radar=sum(not h["radar"] for h in histories))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, help="Default: ROOT/v1.0-trainval")
    parser.add_argument("--anchors", type=Path, required=True)
    parser.add_argument("--members", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New dedicated report directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        result = inspect(args.root, args.metadata or args.root/"v1.0-trainval", csv_rows(args.anchors),
                         csv_rows(args.members), args.output, expected_count=100)
        for name in ("anchors", "members"):
            result[name+"_sha256"] = hashlib.sha256(getattr(args, name).read_bytes()).hexdigest()
    except ERRORS as e:
        result = {"passed": False, "errors": [f"{type(e).__name__}: {e}"]}
    (args.output/"summary.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
