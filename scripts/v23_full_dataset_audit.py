"""Freeze the official scene partition or inventory actual nuScenes files and emit paired manifests."""
import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
from pathlib import Path, PurePosixPath
from shutil import disk_usage
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from perception_lab.world_model.full_windows import index_scene, keyframe_windows, split_trainval
from perception_lab.world_model.mini_data import CHANNELS
from perception_lab.world_model.mini_geometry import rigid


def write_json(path, data):
    with path.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def official_split():
    from nuscenes.utils.splits import create_splits_scenes
    official = create_splits_scenes()
    return split_trainval(official["train"], official["val"])


def frozen_split():
    path = Path(__file__).resolve().parents[1] / "configs/v23_full_scene_split.json"
    split = json.loads(path.read_bytes())
    canonical = json.dumps(split, sort_keys=True, separators=(",", ":")).encode()
    if sha256(canonical).hexdigest() != "e869195127175765b59c18f887cc2226ac60d09fa74118d11ad13c693d04cf96":
        raise ValueError("Frozen scene membership mismatch")
    return split


def alias_quarantine(aliases, scene_for_sample, owners):
    """Keep each token's own pose and calibration. Quarantine physical files across splits."""
    blocked, records = set(), []
    for path, rows in sorted(aliases.items()):
        entries = [{"token": r["token"], "scene": scene_for_sample[r["sample_token"]],
                    "timestamp": r["timestamp"], "ego_pose_token": r["ego_pose_token"],
                    "calibrated_sensor_token": r["calibrated_sensor_token"]} for r in rows]
        if (len({e["timestamp"] for e in entries}) != 1
                or len({e["scene"] for e in entries}) != len(entries)):
            raise ValueError(f"Inconsistent physical-file alias: {path}")
        for entry in entries:
            entry["split"] = owners[entry["scene"]]
        cross = len({e["split"] for e in entries}) > 1
        if cross:
            blocked.update(e["token"] for e in entries)
        records.append({"filename": path, "cross_split": cross, "records": entries})
    return blocked, records


def touches_quarantined_file(inputs, targets, blocked):
    return any(row[ch] in blocked for row in inputs["history"] for ch in ("lidar","cam","radar")) or any(
        row["lidar"] in blocked for row in targets["targets"])


def audit(root, version, out, metadata_only=False):
    meta = root / version
    if version not in ("v1.0-trainval", "v1.0-mini"):
        raise ValueError("Only labeled trainval and explicit mini smoke are supported")
    if not meta.is_dir():
        raise FileNotFoundError(meta)
    metadata = {}

    def table(name):
        path = meta / (name + ".json")
        metadata[name] = {"bytes": path.stat().st_size, "sha256": sha(path)}
        return json.loads(path.read_bytes())

    scenes = {r["token"]: r for r in table("scene")}
    names = [r["name"] for r in scenes.values()]
    split = frozen_split() if version == "v1.0-trainval" else {"mini_smoke": sorted(names)}
    owners = {name: phase for phase, scenes_in_split in split.items() for name in scenes_in_split}
    if len(scenes) != len(owners) or set(names) != owners.keys():
        raise ValueError("On-disk scenes disagree with the frozen split")
    write_json(out / "split.json", split)
    samples = {row["token"]: row["scene_token"] for row in table("sample")}
    if not set(samples.values()) <= scenes.keys():
        raise ValueError("Sample references unknown scene")
    for ann in table("sample_annotation"):
        if ann["sample_token"] not in samples:
            raise ValueError("Annotation references unknown sample")
    sensors = {r["token"]: r["channel"] for r in table("sensor")}
    channels = {}
    for calib in table("calibrated_sensor"):
        rigid(calib)
        channels[calib["token"]] = sensors[calib["sensor_token"]]
        if channels[calib["token"]] == "CAM_FRONT":
            k = np.asarray(calib["camera_intrinsic"])
            if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
                raise ValueError("Invalid camera intrinsics")
    poses = {r["token"] for r in table("ego_pose")}
    by_scene = defaultdict(list)
    byte_counts = Counter()
    paths = {}
    aliases = {}
    file_counts = Counter()
    tokens = set()
    with (out / "sensors.jsonl").open("x", encoding="utf8", newline="\n") as stream:
        for row in table("sample_data"):
            ch = channels[row["calibrated_sensor_token"]]
            if ch not in CHANNELS:
                continue
            scene_token = samples[row["sample_token"]]
            if row["ego_pose_token"] not in poses:
                raise ValueError("Missing ego pose")
            rel = PurePosixPath(row["filename"])
            if (len(rel.parts) < 3 or rel.parts[0] not in ("samples", "sweeps")
                    or rel.parts[1] != ch or ".." in rel.parts or "\\" in str(rel)):
                raise ValueError(f"Invalid sensor path: {rel}")
            if row["token"] in tokens:
                raise ValueError("Duplicate selected sweep token")
            tokens.add(row["token"])
            filename = row["filename"]
            first = filename not in paths
            if first:
                paths[filename] = row
                file_counts[ch] += 1
            else:
                aliases.setdefault(filename, [paths[filename]]).append(row)
            size = None
            if not metadata_only:
                size = (root / rel).stat().st_size
                if size <= 0 or (ch == "LIDAR_TOP" and size % 20):
                    raise ValueError(f"Empty or truncated payload: {rel}")
                if first:
                    byte_counts[ch] += size
            by_scene[scene_token, ch].append(row)
            stream.write(json.dumps({"channel": ch, "scene": scenes[scene_token]["name"],
                                     **{k: row[k] for k in ("token", "timestamp", "filename",
                                        "calibrated_sensor_token", "ego_pose_token", "width",
                                        "height", "sample_token", "is_key_frame")}, "bytes": size}) + "\n")
    blocked, alias_records = alias_quarantine(aliases, {k:scenes[v]["name"] for k,v in samples.items()}, owners)
    write_json(out / "physical_aliases.json", alias_records)
    counts = defaultdict(Counter)
    horizons = defaultdict(list)
    tagged = Counter()
    with ((out / "inputs.jsonl").open("x", encoding="utf8", newline="\n") as inp,
          (out / "targets.jsonl").open("x", encoding="utf8", newline="\n") as tgt):
        for scene_token, scene in sorted(scenes.items(), key=lambda item: item[1]["name"]):
            phase = owners[scene["name"]]
            channels_data = [by_scene[scene_token, c] for c in CHANNELS]
            stream = index_scene(scene, *channels_data)
            windows, stats = keyframe_windows(stream, phase)
            if stats["anchors"] != scene["nbr_samples"]:
                raise ValueError(f"Keyframe count mismatch in {scene['name']}")
            counts[phase].update(stats)
            for x, y in windows:
                if touches_quarantined_file(x, y, blocked):
                    counts[phase]["quarantined_cross_split_alias"] += 1
                    counts[phase]["windows"] -= 1
                    continue
                inp.write(json.dumps(x) + "\n")
                tgt.write(json.dumps(y) + "\n")
                for item in y["targets"]:
                    horizons[item["offset"]].append(item["delta_us"])
                    tagged[item["offset"]] += int(item["annotation_sample"] is not None)
    used = disk_usage(root)
    metadata_total_bytes = sum(p.stat().st_size for p in meta.glob("*.json"))
    artifacts = {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)}
                 for p in out.iterdir() if p.is_file()}
    summary = dict(dataset=version, scenes=len(scenes), samples=len(samples), windows_by_split=counts,
                   sensor_records=len(tokens), unique_payloads=len(paths), unique_by_channel=file_counts,
                   aliased_paths=len(aliases), cross_split_alias_paths=sum(r["cross_split"] for r in alias_records),
                   quarantined_tokens=len(blocked),
                   selected_payload_bytes=None if metadata_only else byte_counts, metadata_tables=metadata,
                   payload_size_verified=not metadata_only,
                   dataset_volume_total_bytes=used.total, dataset_volume_free_bytes=used.free,
                   metadata_total_bytes=metadata_total_bytes, feature_cache_bytes_created=0,
                   target_delta_us_min_median_max={str(k):[min(v),float(np.median(v)),max(v)]
                                                    for k,v in horizons.items()},
                   keyframe_eligible_targets=tagged, artifacts=artifacts)
    write_json(out / "audit.json", summary)
    print(json.dumps({k:summary[k] for k in ("dataset","scenes","samples","windows_by_split","unique_payloads")}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New directory")
    parser.add_argument("--version", choices=["v1.0-trainval","v1.0-mini"], default="v1.0-trainval")
    parser.add_argument("--split-only", action="store_true", help="Freeze Full names without opening data")
    parser.add_argument("--metadata-only", action="store_true", help="Index metadata without claiming sensor files exist")
    args = parser.parse_args()
    if not args.split_only and args.root is None:
        parser.error("--root is required for a file audit")
    parent = args.output.resolve().parent
    parent.mkdir(exist_ok=True, parents=True)
    volume = disk_usage(parent)
    if volume.used / volume.total >= .92:
        raise RuntimeError("Output volume at or above 92% use")
    args.output.mkdir(exist_ok=False)
    if args.split_only:
        if args.version != "v1.0-trainval":
            parser.error("--split-only freezes trainval names only")
        split = official_split()
        write_json(args.output / "split.json", split)
        print({key: len(names) for key, names in split.items()})
    else:
        audit(args.root, args.version, args.output, metadata_only=args.metadata_only)


if __name__ == "__main__":
    main()
