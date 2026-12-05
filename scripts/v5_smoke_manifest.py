"""Freeze a label-free, 100-keyframe nuScenes full-val smoke input manifest.

This standalone admission utility only reads the five metadata tables below.
It inventories measured sweeps without replicating a detector's padding or
confirming that particular framework actually loaded them.
"""
import argparse
import ast
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath


SMOKE_FRAMES = 100
SWEEPS = 10
# SHA256 of ASCII scene names sorted and joined with LF (no final LF),
# from nuscenes-devkit 1.2.0, nuscenes/utils/splits.py, literal 'val'.
OFFICIAL_VAL_SHA256 = "9c6d87239035bbd37818497915c95f6df980f62ffdb7dbcf1e527b997b74dc65"


def load_split(path):
    raw = path.read_text(encoding="utf-8")
    if path.suffix == ".py":
        # Parse the official devkit without importing code or scientific packages.
        assignments = [n.value for n in ast.parse(raw).body if isinstance(n, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == "val" for t in n.targets)]
        if len(assignments) != 1:
            raise ValueError("Expected exactly one official val literal")
        names = ast.literal_eval(assignments[0])
    elif path.suffix == ".json":
        names = json.loads(raw)
    else:
        names = [line.strip() for line in raw.splitlines() if line.strip()]
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError("Expected a list of scene names")
    digest = hashlib.sha256("\n".join(sorted(names)).encode("ascii")).hexdigest()
    if digest != OFFICIAL_VAL_SHA256:
        raise ValueError("Scene names do not match the official 150-scene val split")
    return names


def table(directory, name):
    return json.loads((directory / (name + ".json")).read_bytes())


def by_token(rows):
    result = {row["token"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate metadata token")
    return result


def filename(row, channel):
    path = row["filename"]
    parts = PurePosixPath(path).parts
    folder = "samples" if row["is_key_frame"] else "sweeps"
    suffix = ".pcd.bin" if channel == "LIDAR_TOP" else ".pcd"
    if (len(parts) != 3 or parts[:2] != (folder, channel) or not path.endswith(suffix)
            or "\\" in path or "/".join(parts) != path):
        raise ValueError(f"Invalid {channel} sensor file: {path}")
    return path


def plan(directory, val_names, count=SMOKE_FRAMES):
    scenes = by_token(table(directory, "scene"))
    name_by_scene = {s: r["name"] for s, r in scenes.items() if r["name"] in val_names}
    if sorted(name_by_scene.values()) != sorted(val_names):
        raise ValueError("Missing or duplicate val scenes")
    samples = by_token(table(directory, "sample"))
    candidates = sorted((name_by_scene[r["scene_token"]], r["timestamp"], r["token"])
                        for r in samples.values() if r["scene_token"] in name_by_scene)
    n_val = len(candidates)
    if count < 1 or n_val < count:
        raise ValueError(f"Requested {count} anchors but only {n_val} are available")
    anchors = candidates[:count]
    selected_scenes = {samples[token]["scene_token"] for _, _, token in anchors}

    sensors = by_token(table(directory, "sensor"))
    channels = {k: sensors[c["sensor_token"]]["channel"]
                for k, c in by_token(table(directory, "calibrated_sensor")).items()}
    lidars, keys = {}, {}
    radar = defaultdict(list)
    for r in table(directory, "sample_data"):
        scene = samples[r["sample_token"]]["scene_token"]
        if scene not in selected_scenes:
            continue
        channel = channels[r["calibrated_sensor_token"]]
        if channel == "LIDAR_TOP":
            if r["token"] in lidars:
                raise ValueError(f"Duplicate LiDAR record: {r['token']}")
            lidars[r["token"]] = r
            if r["is_key_frame"]:
                if r["sample_token"] in keys:
                    raise ValueError(f"Duplicate LiDAR keyframe for {r['sample_token']}")
                keys[r["sample_token"]] = r
        elif channel == "RADAR_FRONT":
            radar[scene].append(r)
    radar_times = {}
    for scene, rows in radar.items():
        rows.sort(key=lambda r: r["timestamp"])
        times = [r["timestamp"] for r in rows]
        if len(set(times)) != len(times):
            raise ValueError(f"Ambiguous RADAR_FRONT timestamps in {scene}")
        radar_times[scene] = times

    windows, sweeps, refs = [], [], Counter()
    for name, timestamp, sample in anchors:
        scene = samples[sample]["scene_token"]
        row = keys.get(sample)
        if row is None:
            raise ValueError(f"Missing LiDAR keyframe for {sample}")
        start = row["timestamp"]
        history, missing_radar = 0, 0
        for index in range(SWEEPS):
            stamp = row["timestamp"]
            j = bisect_right(radar_times.get(scene, ()), stamp) - 1
            match = radar[scene][j] if j >= 0 else None
            lidar_path = filename(row, "LIDAR_TOP")
            radar_path = filename(match, "RADAR_FRONT") if match is not None else ""
            refs[lidar_path] += 1
            if match is None:
                missing_radar += 1
            else:
                refs[radar_path] += 1
            sweeps.append(dict(scene_name=name, sample_token=sample, sweep_index=index,
                               lidar_token=row["token"], lidar_filename=lidar_path,
                               lidar_timestamp_us=stamp, lidar_age_us=start-stamp,
                               radar_token=match["token"] if match is not None else "",
                               radar_filename=radar_path,
                               radar_timestamp_us=match["timestamp"] if match is not None else ""))
            history += 1
            if not row["prev"] or history == SWEEPS:
                break
            previous = lidars.get(row["prev"])
            if (previous is None or samples[previous["sample_token"]]["scene_token"] != scene
                    or previous["timestamp"] >= stamp or previous["next"] != row["token"]):
                raise ValueError(f"Broken or cross-scene LiDAR prev link at {row['token']}")
            row = previous
        windows.append(dict(scene_name=name, sample_token=sample, sample_timestamp_us=timestamp,
                            lidar_timestamp_us=start, measured_lidar_sweeps=history,
                            missing_causal_radar=missing_radar))
    members = [dict(relative_filename=p, window_references=refs[p]) for p in sorted(refs)]
    return windows, sweeps, members, n_val


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", required=True, type=Path, help="v1.0-trainval table directory")
    parser.add_argument("--val-scenes", required=True, type=Path,
                        help="Official splits.py, JSON string array or one scene name per line")
    parser.add_argument("--output", required=True, type=Path, help="New dedicated output directory")
    args = parser.parse_args()
    windows, sweeps, members, n_val = plan(args.metadata, load_split(args.val_scenes))
    if n_val != 6019:
        raise ValueError(f"Expected 6019 official val samples, got {n_val}")
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "smoke_anchors.csv", windows)
    write_csv(args.output / "smoke_sweeps.csv", sweeps)
    write_csv(args.output / "smoke_members.csv", members)
    summary = dict(scope="100-keyframe smoke, not an official full-val score", official_val_samples=n_val,
                   official_split_sha256=OFFICIAL_VAL_SHA256, selection_order=["scene_name",
                   "sample_timestamp_us", "sample_token"], anchors=len(windows), unique_members=len(members),
                   anchors_by_scene=dict(Counter(x["scene_name"] for x in windows)),
                   windows_with_short_history=sum(w["measured_lidar_sweeps"] < SWEEPS for w in windows),
                   sweep_references_without_causal_radar=sum(w["missing_causal_radar"] for w in windows),
                   history="Current scan and up to nine distinct measured predecessors; no padding.",
                   radar="Last same-scene RADAR_FRONT timestamp <= each measured LiDAR sweep timestamp.",
                   verification="Metadata only. Raw files and actual detector reader need independent checks.")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
