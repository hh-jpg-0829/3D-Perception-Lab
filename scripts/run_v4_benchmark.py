"""Create paired R0 observations on CPU, with deterministic inputs and original row identities."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from perception_lab.pointcloud.kitti import load_kitti_bin
from perception_lab.robustness.v4_pairs import corrupt_scan
from v4_geometry_benchmark import ROOT, fingerprint, save_csv, save_json


DEFAULT = ROOT / "configs/v4_final_pipeline.json"
PROFILES = ("cpu-smoke", "kitti-smoke", "kitti-full")


def table(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def fixture(seed):
    """A synthetic spherical target with a depth step, in ring acquisition order."""
    rng = np.random.default_rng(seed)
    az, el = np.meshgrid(np.linspace(-np.pi, np.pi, 256, endpoint=False),
                         np.deg2rad(np.linspace(-23.0, 2.0, 32)))
    radius = np.where(az > 0, 9.0, 12.0)
    return np.column_stack((radius.ravel() * (np.cos(el) * np.cos(az)).ravel(),
                            radius.ravel() * (np.cos(el) * np.sin(az)).ravel(),
                            (radius * np.sin(el)).ravel(), rng.uniform(size=radius.size))).astype("<f4")


def benchmark(output, config_path, profile):
    config = json.loads(config_path.read_bytes())
    protocol_path = ROOT / config["geometry_protocol"]
    protocol = json.loads(protocol_path.read_bytes())
    output.mkdir(parents=True, exist_ok=False)
    if profile == "cpu-smoke":
        path = output / "synthetic.bin"
        fixture(config["synthetic_seed"]).tofile(path)
        inputs = [("synthetic", path, config["synthetic_seed"])]
    else:
        frames = config["smoke_odometry_frames"] if profile == "kitti-smoke" else protocol["frames"]
        inputs = []
        for seq, indexes in frames.items():
            for index in indexes:
                path = Path(config["odometry_root"]) / "sequences" / seq / "velodyne" / f"{index:06d}.bin"
                inputs.append((f"{seq}_{index:06d}", path, protocol["seed_base"] + int(seq) * 100000 + index))
    records = []
    for stem, path, seed in inputs:
        clean = load_kitti_bin(path)
        file_hash = fingerprint(path)
        for condition in protocol["conditions"]:
            pair = corrupt_scan(clean, condition, seed=seed)
            folder = output / stem / condition
            folder.mkdir(parents=True)
            np.savez_compressed(folder / "observation.npz", points=pair.points,
                                source_index=pair.source_index, added_indices=pair.added_indices,
                                deleted_indices=pair.deleted_indices, changed_indices=pair.changed_indices,
                                is_generated=pair.is_generated)
            save_json(folder / "metadata.json", pair.metadata)
            records.append(dict(frame=stem, condition=condition, seed=seed, original_count=len(clean),
                                observed_count=len(pair.points), path=str(path.resolve()), clean_sha256=file_hash,
                                pair_sha256=fingerprint(folder / "observation.npz")))
    save_csv(output / "manifest.csv", records)
    save_json(output / "receipt.json", dict(profile=profile, scans=len(inputs), pairs=len(records),
              simulated_corruptions=True, synthetic_input=profile == "cpu-smoke", protocol=protocol,
              manifest_sha256=fingerprint(output / "manifest.csv"), config=config))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--profile", choices=PROFILES, default="cpu-smoke")
    args = parser.parse_args()
    benchmark(args.output.resolve(), args.config, args.profile)
