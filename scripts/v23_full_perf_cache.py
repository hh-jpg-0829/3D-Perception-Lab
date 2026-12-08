"""Measure reversible CPU caches on a fixed subset of the frozen nuScenes train manifest."""

import argparse
from collections import OrderedDict, defaultdict
from contextlib import contextmanager
from copy import copy
import csv
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys
from time import perf_counter


class ByteLRU:
    """Keep sensor-frame data under a per-process byte cap."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.bytes = 0
        self.peak_bytes = 0
        self.items = OrderedDict()
        self.hits = 0
        self.misses = 0

    def read(self, key, load):
        if key in self.items:
            self.hits += 1
            self.items.move_to_end(key)
            return self.items[key]
        self.misses += 1
        value = load()
        if value.nbytes <= self.capacity:
            while self.bytes + value.nbytes > self.capacity:
                _, old = self.items.popitem(last=False)
                self.bytes -= old.nbytes
            value.flags.writeable = False
            self.items[key] = value
            self.bytes += value.nbytes
            self.peak_bytes = max(self.peak_bytes, self.bytes)
        return value


class Measurements:
    def __init__(self):
        self.durations = defaultdict(float)
        self.counts = defaultdict(int)

    @contextmanager
    def measure(self, key):
        start = perf_counter()
        try:
            yield
        finally:
            self.durations[key] += perf_counter() - start
            self.counts[key] += 1


def cache_view(root, token, anchor, center):
    view = "clean" if center is None else "sector-" + float(center).hex().replace("+", "p")
    return root / token[:2] / token / (anchor + "_" + view + ".npy")


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sample_hash(sample):
    """Bind input, damaged view, labels, sector mask, metadata, dtype and shape."""
    import numpy as np

    digest = hashlib.sha256()

    def visit(item, name):
        digest.update(name.encode() + b"\0")
        if isinstance(item, dict):
            for key in sorted(item):
                visit(item[key], f"{name}.{key}")
        elif isinstance(item, (tuple, list)):
            for index, value in enumerate(item):
                visit(value, f"{name}.{index}")
        elif isinstance(item, np.ndarray):
            digest.update(json.dumps([item.dtype.str, item.shape]).encode() + b"\0")
            digest.update(np.ascontiguousarray(item).view(np.uint8))
        else:
            digest.update(json.dumps(item).encode() + b"\0")

    visit(sample, "window")
    return digest.hexdigest()


def dataset_type(args):
    """Import the chosen release and leave its original dataset class untouched."""
    release = args.release.resolve(strict=True)
    sys.path.insert(0, str(release / "src"))
    import numpy as np
    from PIL import Image
    from perception_lab.world_model import full_training_data
    from perception_lab.world_model.mini_geometry import IMAGE_HW, resized_intrinsics

    if not Path(full_training_data.__file__).resolve().is_relative_to(release):
        raise RuntimeError("Dataset resolved outside the requested release")
    frozen = full_training_data.FullDataset

    class CacheExperiment(frozen):
        def init_arm(self, timings, mode):
            self.measurements = timings
            self.raw_cache = ByteLRU(args.raw_mib * 1024**2)
            self.camera_cache = ByteLRU(args.camera_mib * 1024**2)
            self.use_raw_cache = mode == "cold_raw_lru"
            self.use_camera_cache = mode == "warm_camera_lru"
            if mode.startswith("cold_"):
                self.cache = None
            if not self.box_index.is_file():
                raise FileNotFoundError(f"Required read-only box index is missing: {self.box_index}")
            self.geometry_view = None
            if self.use_camera_cache:
                self.geometry_view = copy(self)
                self.geometry_view.group = "M1" if self.group == "M4" else "M5"

        def prepare_labels(self):
            # The frozen boxes() opens an immutable mode=ro SQLite connection.
            if not self.box_index.is_file():
                raise FileNotFoundError(self.box_index)

        def raw_points(self, token):
            def read():
                with self.measurements.measure("raw_lidar_read"):
                    return super(CacheExperiment, self).raw_points(token)

            if self.use_raw_cache:
                # Exact frozen sensor-frame array. No anchor-dependent geometry is cached here.
                return self.raw_cache.read(token, lambda: read().copy())
            return read()

        def transform(self, token, anchor):
            with self.measurements.measure("sensor_to_anchor_transform"):
                return super().transform(token, anchor)

        def lidar(self, token, anchor, center=None):
            if self.cache is None:
                with self.measurements.measure("bev_compute_total"):
                    return super().lidar(token, anchor, center)
            path = cache_view(self.cache, token, anchor, center)
            if not path.is_file():
                raise FileNotFoundError(f"Refusing to populate the frozen BEV cache: {path}")
            with self.measurements.measure("bev_cache_read_cast"):
                return np.load(path, allow_pickle=False).astype(np.float32)

        def warm_cache(self, directory, indices):
            """Produce the selected views using the frozen raster into a private directory."""
            directory.mkdir(parents=True, exist_ok=False)
            self.cache = directory
            start = perf_counter()
            for index in indices:
                row = self.rows[index]
                anchor = row["anchor"]
                for history in row["history"]:
                    frozen.lidar(self, history["lidar"], anchor)
                frozen.lidar(self, anchor, anchor, self.sector_center(anchor))
                for target in self.labels[anchor]["targets"][1:]:
                    frozen.lidar(self, target["lidar"], anchor)
            views = list(directory.rglob("*.npy"))
            return {"seconds": perf_counter() - start, "views": len(views),
                    "bytes": sum(path.stat().st_size for path in views)}

        def decoded_camera(self, token):
            record = self.sensors[token]

            def decode():
                with self.measurements.measure("camera_decode_resize"):
                    with Image.open(self.root / record["filename"]) as image:
                        if image.size != (record["width"], record["height"]):
                            raise ValueError("Camera dimensions disagree with metadata")
                        return np.asarray(image.convert("RGB").resize(
                            IMAGE_HW[::-1], Image.Resampling.BILINEAR,
                        )).transpose(2, 0, 1)

            return self.camera_cache.read(token, decode)

        def observation(self, row, *, damaged=False):
            if self.geometry_view is None:
                with self.measurements.measure("observation_total"):
                    return super().observation(row, damaged=damaged)
            with self.measurements.measure("observation_total"):
                obs = frozen.observation(self.geometry_view, row, damaged=damaged)
                images, intrinsics, poses = [], [], []
                for record in row["history"]:
                    token = record["cam"]
                    cam = self.sensors[token]
                    images.append(self.decoded_camera(token))
                    intrinsics.append(resized_intrinsics(
                        self.calib[cam["calibrated_sensor_token"]]["camera_intrinsic"],
                        cam["height"], cam["width"],
                    ))
                    poses.append(self.transform(token, row["anchor"]))
                obs.update(image=np.stack(images), intrinsics=np.stack(intrinsics),
                           anchor_from_camera=np.asarray(poses, dtype=np.float32),
                           camera_valid=np.ones(len(images), bool))
                return obs

    return CacheExperiment, Path(full_training_data.__file__)


def bench(args):
    args.output.mkdir(parents=True, exist_ok=False)
    build, release_dataset = dataset_type(args)
    data = build(args.root, args.manifest, "train", args.cache, args.group, args.seed, kernel=args.kernel)
    if args.start + args.windows > len(data):
        raise ValueError("Not enough eligible train windows in the requested range")
    sequence = list(range(len(data)))
    if args.order == "random":
        random.Random(args.seed).shuffle(sequence)
    indices = sequence[args.start:args.start + args.windows]
    anchors = [data.rows[index]["anchor"] for index in indices]
    audit = json.loads((args.manifest / "audit.json").read_bytes())
    run_config = {
        "dataset": audit["dataset"], "split": "train", "group": args.group,
        "seed": args.seed, "order": args.order, "anchors": anchors,
        "repeats": args.repeats, "raw_capacity_MiB": args.raw_mib, "camera_capacity_MiB": args.camera_mib,
        "manifest_sha256": {name: file_hash(args.manifest / name) for name in (
            "audit.json", "inputs.jsonl", "targets.jsonl", "sensors.jsonl", "split.json")},
        "source_sha256": {path.name: file_hash(path) for path in (
            Path(__file__), release_dataset, release_dataset.with_name("mini_geometry.py"),
            release_dataset.with_name("wm21_observation.py"))},
        "native_kernel_sha256": file_hash(args.kernel) if args.kernel else None,
        "frozen_view_version": data.cache.name, "read_only_box_index": str(data.box_index.resolve()),
        "warm_view_source": "private prefill" if args.prepare_warm else "provided frozen cache",
    }
    identity = json.dumps(run_config, sort_keys=True).encode()
    (args.output / "cache_provenance.json").write_text(json.dumps({
        "config_sha256": hashlib.sha256(identity).hexdigest(), **run_config,
    }, indent=2) + "\n", encoding="utf8")
    cold = ("cold_reference", "cold_raw_lru")
    warm = ("warm_reference", "warm_camera_lru")
    enabled = {"cold": [cold], "warm": [warm], "both": [cold, warm]}[args.mode]
    if args.prepare_warm:
        generator = copy(data)
        generator.init_arm(Measurements(), "prefill")
        warmup = generator.warm_cache(args.output / "isolated_views" / data.cache.name, indices)
        data.cache = generator.cache
        (args.output / "cache_prefill.json").write_text(json.dumps(warmup, indent=2) + "\n", encoding="utf8")
    records = []
    expected = {}
    with (args.output / "parity.jsonl").open("x", encoding="utf8", buffering=1) as proofs:
        for ref, changed in enabled:
            for repetition in range(args.repeats):
                pair = (ref, changed) if repetition % 2 == 0 else (changed, ref)
                for arm in pair:
                    measured = Measurements()
                    test = copy(data)
                    test.init_arm(measured, arm)
                    elapsed = 0.0
                    for index, anchor in zip(indices, anchors):
                        start = perf_counter()
                        sample = test[index]
                        elapsed += perf_counter() - start
                        fingerprint = sample_hash(sample)
                        expected_hash = expected.setdefault(anchor, fingerprint)
                        equal = expected_hash == fingerprint
                        print(json.dumps(dict(arm=arm, repetition=repetition, anchor=anchor,
                                              sha256=fingerprint, bitwise_equal=equal)), file=proofs)
                        if not equal:
                            raise ValueError(f"Changed input, damaged view, label or mask: {arm}/{anchor}")
                    if test.label_connection is not None:
                        test.label_connection.close()
                    lru = (test.raw_cache, test.camera_cache)
                    record = dict(arm=arm, repetition=repetition, windows=len(indices), elapsed_s=elapsed,
                                  windows_per_second=len(indices) / elapsed,
                                  raw_hits=lru[0].hits, raw_misses=lru[0].misses,
                                  camera_hits=lru[1].hits, camera_misses=lru[1].misses,
                                  peak_raw_bytes=lru[0].peak_bytes, peak_camera_bytes=lru[1].peak_bytes,
                                  stages=dict(measured.durations), calls=dict(measured.counts))
                    records.append(record)
                    print(json.dumps(record), flush=True)
    stage_names = sorted(set().union(*(record["stages"].keys() for record in records)))
    fixed = [key for key in records[0] if key not in ("stages", "calls")]
    with (args.output / "cache_benchmark.csv").open("x", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fixed + [f"{name}_seconds" for name in stage_names]
                                + [f"{name}_calls" for name in stage_names])
        writer.writeheader()
        for r in records:
            writer.writerow({**{k:r[k] for k in fixed},
                             **{f"{k}_seconds":v for k,v in r["stages"].items()},
                             **{f"{k}_calls":v for k,v in r["calls"].items()}})
    summary = {arm: statistics.median(r["windows_per_second"] for r in records if r["arm"] == arm)
               for arm in {r["arm"] for r in records}}
    (args.output / "summary.json").write_text(json.dumps(dict(windows=len(indices), bitwise_equal=True,
        median_windows_per_second=summary,
        speedup={changed: summary[changed] / summary[ref] for ref, changed in enabled}), indent=2) + "\n",
        encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "manifest", "root", "cache", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--kernel", type=Path)
    parser.add_argument("--group", choices=("M4", "M7"), default="M4")
    parser.add_argument("--mode", choices=("cold", "warm", "both"), default="both")
    parser.add_argument("--order", choices=("sequential", "random"), default="sequential")
    parser.add_argument("--windows", type=int, default=12)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--raw-mib", type=int, default=64)
    parser.add_argument("--camera-mib", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--prepare-warm", action="store_true",
                        help="Prefill selected views in an isolated output subdirectory before testing")
    options = parser.parse_args()
    if min(options.windows, options.repeats, options.raw_mib, options.camera_mib) < 1 or options.start < 0:
        parser.error("Require positive window count, repetitions and cache budgets")
    if options.prepare_warm and options.mode == "cold":
        parser.error("Private warm prefill requires warm or both")
    bench(options)
