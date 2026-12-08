"""Measure a private disk cache of the frozen CameraBEV uint8 input."""

import argparse
from contextlib import contextmanager
from copy import copy
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import random
import re
import shutil
import statistics
from time import perf_counter

import numpy as np
from PIL import Image, __version__ as pillow_version, features

from v23_full_perf_cache import Measurements, dataset_type, file_hash, sample_hash


MIB = 1024 ** 2
MEMBERS = ("audit.json", "inputs.jsonl", "targets.jsonl", "sensors.jsonl", "split.json")
TOKEN = re.compile(r"[0-9a-f]{32}")


def write_json(path, content):
    with path.open("x", encoding="utf8") as stream:
        json.dump(content, stream, indent=2, allow_nan=False)
        stream.write("\n")


def planned_indices(data, args):
    order = list(range(len(data)))
    if args.order == "random":
        random.Random(args.seed).shuffle(order)
    indices = order[args.start:args.start + args.windows]
    if len(indices) != args.windows:
        raise ValueError("Benchmark roster exceeds the immutable train manifest")
    return indices


def hash_manifest(manifest, mini_source, release):
    result = {name: file_hash(manifest / name) for name in MEMBERS}
    audit = json.loads((manifest / "audit.json").read_bytes())
    if audit.get("dataset") not in {"v1.0-mini", "v1.0-trainval"} or audit.get("payload_size_verified") is not True:
        raise ValueError("An audited official mini or Full manifest is required")
    checked = manifest
    if mini_source is not None:
        if audit["dataset"] != "v1.0-mini":
            raise ValueError("A derived smoke fixture must come from nuScenes-mini")
        original = json.loads((mini_source / "audit.json").read_bytes())
        if any(audit[key] != original[key] for key in ("dataset", "metadata_tables", "artifacts")):
            raise ValueError("The smoke fixture conflicts with the original audited metadata")
        official = json.loads((release / "configs/v23_full_scene_split.json").read_bytes())
        split = json.loads((manifest / "split.json").read_bytes())
        if (set(split) != {"train", "dev"} or not all(split.values())
                or any(not set(split[name]).issubset(official[name]) for name in split)
                or set(split["train"]) & set(split["dev"])):
            raise ValueError("Smoke fixture scenes differ from the frozen development partition")
        scene_part = {scene: part for part, scenes in split.items() for scene in scenes}

        for name in ("inputs.jsonl", "targets.jsonl", "sensors.jsonl"):
            with (mini_source / name).open(encoding="utf8") as src, (manifest / name).open(encoding="utf8") as dst:
                truth = []
                for row in map(json.loads, src):
                    if row["scene"] in scene_part:
                        if name != "sensors.jsonl":
                            row["split"] = scene_part[row["scene"]]
                        truth.append(row)
                if list(map(json.loads, dst)) != truth:
                    raise ValueError(f"Derived smoke fixture contains altered records: {name}")
        result["source_mini_audit.json"] = file_hash(mini_source / "audit.json")
        checked = mini_source
    for name in MEMBERS:
        declared = audit.get("artifacts", {}).get(name)
        if name != "audit.json" and declared is None:
            raise ValueError(f"Missing recorded manifest identity: {name}")
        if declared is not None and (declared["sha256"] != file_hash(checked / name)
                                     or declared["bytes"] != (checked / name).stat().st_size):
            raise ValueError(f"Manifest artifact changed: {name}")
    return audit, result


def camera_path(data, token):
    record = data.sensors[token]
    name = PurePosixPath(record["filename"])
    if (TOKEN.fullmatch(token) is None or record["channel"] != "CAM_FRONT" or name.is_absolute()
            or ".." in name.parts or "\\" in record["filename"] or len(name.parts) != 3
            or name.parts[0] not in ("samples", "sweeps") or name.parts[1] != "CAM_FRONT"):
        raise ValueError(f"Invalid camera manifest identity: {token}")
    path = (data.root / name).resolve(strict=True)
    if not path.is_relative_to(data.root.resolve(strict=True)):
        raise ValueError(f"Camera path escapes the verified data root: {token}")
    return path, record


def build_cache(data, tokens, destination, image_hw, max_bytes):
    pixel_bytes = 3 * image_hw[0] * image_hw[1]
    if len(tokens) * (pixel_bytes + 1024) > max_bytes:
        raise ValueError("Camera cache would exceed the independent capacity budget")
    destination.mkdir()
    disk = shutil.disk_usage(destination)
    if (disk.used + len(tokens) * (pixel_bytes + 1024)) / disk.total >= .90:
        raise RuntimeError("Camera cache would cross the 90% disk limit")
    started = perf_counter()
    records = {}
    for token in tokens:
        raw_path, record = camera_path(data, token)
        raw = raw_path.read_bytes()
        if len(raw) != record["bytes"]:
            raise ValueError(f"Camera payload length changed: {token}")
        with Image.open(BytesIO(raw)) as image:
            if image.size != (record["width"], record["height"]):
                raise ValueError(f"Camera dimensions disagree with the manifest: {token}")
            decoded = image.convert("RGB").resize(image_hw[::-1], Image.Resampling.BILINEAR)
            chw = np.ascontiguousarray(np.asarray(decoded).transpose(2, 0, 1))
        cached = destination / (token + ".npy")
        with cached.open("xb") as stream:
            np.save(stream, chw, allow_pickle=False)
        records[token] = dict(filename=record["filename"], timestamp=record["timestamp"],
                              calibrated_sensor_token=record["calibrated_sensor_token"],
                              source_bytes=len(raw), raw_sha256=hashlib.sha256(raw).hexdigest(),
                              cache_bytes=cached.stat().st_size, cache_sha256=file_hash(cached))
    elapsed = perf_counter() - started
    for token, record in records.items():
        if file_hash(destination / (token + ".npy")) != record["cache_sha256"]:
            raise ValueError(f"Saved camera bytes changed: {token}")
    return records, elapsed


def latency_summary(durations):
    return dict(elapsed_s=sum(durations), windows_per_second=len(durations) / sum(durations),
                p50_ms=1000 * statistics.median(durations),
                p95_ms=float(1000 * np.percentile(durations, 95)))


@contextmanager
def measurements_view(test):
    try:
        yield test
    finally:
        if test.label_connection is not None:
            test.label_connection.close()


def launch(args):
    audit, manifest_hash = hash_manifest(args.manifest, args.mini_source, args.release)
    for board in ("sample_data", "ego_pose", "calibrated_sensor"):
        table = args.root / audit["dataset"] / (board + ".json")
        record = audit["metadata_tables"][board]
        if table.stat().st_size != record["bytes"] or file_hash(table) != record["sha256"]:
            raise ValueError(f"Audited metadata table changed: {board}")
    args.output.mkdir(parents=True, exist_ok=False)
    perf_args = argparse.Namespace(release=args.release, raw_mib=1, camera_mib=1)
    dataset_base, frozen_source = dataset_type(perf_args)
    from perception_lab.world_model.mini_geometry import IMAGE_HW

    class DiskCameraDataset(dataset_base):
        def decoded_camera(self, token):
            entry = self.disk_roster.get(token)
            record = self.sensors[token]
            if (entry is None or entry["filename"] != record["filename"]
                    or entry["timestamp"] != record["timestamp"]
                    or entry["calibrated_sensor_token"] != record["calibrated_sensor_token"]):
                raise ValueError(f"Missing or incompatible cache lineage: {token}")
            with self.measurements.measure("resized_camera_read"):
                image = np.load(self.disk_root / (token + ".npy"), allow_pickle=False)
            if image.dtype != np.uint8 or image.shape != (3, *IMAGE_HW) or not image.flags.c_contiguous:
                raise ValueError(f"Invalid resized camera tensor: {token}")
            return image

    source = DiskCameraDataset(args.root, args.manifest, "train", args.cache, "M4", args.seed, kernel=args.kernel)
    indices = planned_indices(source, args)
    roster = [source.rows[index] for index in indices]
    if any(row["split"] != "train" for row in roster):
        raise ValueError("Only training windows may enter this optimization benchmark")
    tokens = sorted({history["cam"] for row in roster for history in row["history"]})
    if args.prepare_warm:
        generator = copy(source)
        generator.init_arm(Measurements(), "prefill")
        prefill = generator.warm_cache(args.output / "isolated_views" / source.cache.name, indices)
        source.cache = generator.cache
        write_json(args.output / "camera_cache_view_prefill.json", prefill)

    root = args.output / "resized_camera"
    cache_records, build_seconds = build_cache(source, tokens, root, IMAGE_HW, args.capacity_mib * MIB)
    provenance = dict(
        dataset=audit["dataset"], split="train", group="M4", order=args.order, seed=args.seed,
        pillow=pillow_version, jpeg_codec=features.version_codec("jpg"),
        kernel_sha256=file_hash(args.kernel), manifest_sha256=manifest_hash,
        source_sha256={p.name: file_hash(p) for p in (
            Path(__file__), frozen_source, Path(__file__).with_name("v23_full_perf_cache.py"),
            frozen_source.with_name("mini_geometry.py"),
        )},
        image=dict(shape=(3, *IMAGE_HW), dtype="uint8", resampling="Pillow RGB bilinear"),
        windows=[r["anchor"] for r in roster], cache_records=cache_records,
        bev_cache=source.cache.name, independent_bev_prefill=args.prepare_warm,
    )
    blob = json.dumps(provenance, sort_keys=True).encode()
    write_json(args.output / "camera_cache_provenance.json",
               dict(provenance, config_sha256=hashlib.sha256(blob).hexdigest()))

    def make_view(arm):
        test = copy(source)
        test.disk_roster = cache_records
        test.disk_root = root
        test.init_arm(Measurements(), "warm_camera_lru" if arm == "disk" else "warm_reference")
        return test

    for arm in ("baseline", "disk"):
        with measurements_view(make_view(arm)) as test:
            for index in indices:
                test[index]

    fingerprints = {}
    measurements = []
    with (args.output / "camera_cache_parity.jsonl").open("x", encoding="utf8") as parity:
        for repetition in range(args.repeats):
            pair = ("baseline", "disk") if repetition % 2 == 0 else ("disk", "baseline")
            for arm in pair:
                with measurements_view(make_view(arm)) as test:
                    durations = []
                    for index, row in zip(indices, roster, strict=True):
                        started = perf_counter()
                        sample = test[index]
                        durations.append(perf_counter() - started)
                        anchor = row["anchor"]
                        digest = sample_hash(sample)
                        equal = fingerprints.setdefault(anchor, digest) == digest
                        print(json.dumps(dict(repeat=repetition + 1, arm=arm, anchor=anchor,
                                              sha256=digest, equals_baseline=equal)), file=parity, flush=True)
                        if not equal:
                            raise ValueError(f"Cached window differs from frozen reference: {anchor}")
                    measurements.append(dict(repeat=repetition + 1, arm=arm, windows=len(indices),
                                             **latency_summary(durations),
                                             cached_camera_read_s=(test.measurements.durations["resized_camera_read"]
                                                                   if arm == "disk" else None)))
    with (args.output / "camera_cache_benchmark.csv").open("x", newline="", encoding="utf8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(measurements[0]))
        writer.writeheader()
        writer.writerows(measurements)
    medians = {arm: statistics.median(r["elapsed_s"] for r in measurements if r["arm"] == arm)
               for arm in ("baseline", "disk")}
    saved = medians["baseline"] - medians["disk"]
    cache_bytes = sum(r["cache_bytes"] for r in cache_records.values())
    summary = dict(dataset=audit["dataset"], windows=len(indices), repeats=args.repeats,
                   unique_camera_tokens=len(tokens), image_references=sum(len(r["history"]) for r in roster),
                   cold_build_s=build_seconds, cache_bytes=cache_bytes, jpeg_bytes=sum(r["source_bytes"] for r in cache_records.values()),
                   payload_bytes_per_token=3 * IMAGE_HW[0] * IMAGE_HW[1],
                   max_actual_npy_bytes_per_token=max(r["cache_bytes"] for r in cache_records.values()),
                   median_complete_pass_s=medians,
                   median_windows_per_second={k: len(indices) / seconds for k, seconds in medians.items()},
                   candidate_speedup=medians["baseline"] / medians["disk"],
                   break_even_repeated_passes=build_seconds / saved if saved > 0 else None,
                   paired_window_hashes=len(indices)*args.repeats, input_and_target_exact=True)
    write_json(args.output / "camera_cache_summary.json", summary)
    print(json.dumps(summary), flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("release", "root", "manifest", "cache", "kernel", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--windows", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--order", choices=("random", "sequential"), default="random")
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--mini-source", type=Path,
                        help="Verify the derived mini train/dev smoke fixture against this audited original")
    parser.add_argument("--capacity-mib", type=int, default=128)
    parser.add_argument("--prepare-warm", action="store_true")
    cli = parser.parse_args()
    if min(cli.windows, cli.repeats, cli.capacity_mib) < 1 or cli.start < 0:
        parser.error("Expected positive window/repeat/capacity limits and a nonnegative offset")
    launch(cli)
