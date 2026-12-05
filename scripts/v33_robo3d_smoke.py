"""Reproduce the two light Robo3D selections on development scans, keeping source row IDs."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import yaml


def missing_beam_rows(scan, rng):
    yaw_fraction = 0.5 * (-np.arctan2(scan[:, 1], -scan[:, 0]) / np.pi + 1)
    wraps = np.r_[False, (yaw_fraction[1:] < 0.2) & (yaw_fraction[:-1] > 0.8)]
    ring = np.minimum(np.cumsum(wraps), 63)
    draws = rng.choice(np.arange(4, 59), 16, replace=True)
    rows = np.flatnonzero(~np.isin(ring, draws))
    return rows, np.unique(ring).size, np.intersect1d(draws, ring).size


def incomplete_echo_rows(ids, mapping, rng):
    values, inverse = np.unique(ids, return_inverse=True)
    mapped = np.array([mapping[int(i)] for i in values])[inverse]
    keep = np.ones(len(ids), dtype=bool)
    for cls in (1, 2, 3, 4, 5):
        original = np.flatnonzero(mapped == cls)
        if original.size > 10:
            keep[rng.choice(original, int(0.75 * original.size), replace=False)] = False
    return np.flatnonzero(keep)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    mapping = yaml.safe_load(args.mapping.read_bytes())["learning_map"]
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    for seq, frame in (("04", 0), ("04", 113), ("07", 327), ("07", 451)):
        folder = args.data / "sequences" / seq
        scan = np.fromfile(folder / "velodyne" / f"{frame:06}.bin", "<f4").reshape(-1, 4)
        labels = np.fromfile(folder / "labels" / f"{frame:06}.label", "<u4")
        if len(labels) != len(scan) or not np.isfinite(scan).all():
            raise ValueError("Invalid source scan or labels")
        semantic = labels & 65535
        beam, nring, lost = missing_beam_rows(scan, np.random.RandomState(1205))
        echo = incomplete_echo_rows(semantic, mapping, np.random.RandomState(1205))
        for mode, indices in (("beam_missing", beam), ("incomplete_echo", echo)):
            if not np.all(indices[1:] > indices[:-1]):
                raise ValueError("Row alignment lost")
            ids = indices.astype("<i4")
            np.save(args.output / f"{seq}_{frame:06}_{mode}_source_rows.npy", ids)
            records.append(dict(sequence=seq, frame=frame, mode=mode, seed=1205,
                                input=len(scan), retained=len(ids), dropped=len(scan)-len(ids),
                                inferred_rings=nring if mode=="beam_missing" else "",
                                distinct_occupied_rings_dropped=lost if mode=="beam_missing" else "",
                                source_rows_sha256=hashlib.sha256(ids.tobytes()).hexdigest()))
    with (args.output / "coverage.csv").open("x", newline="") as file:
        w=csv.DictWriter(file, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)


if __name__ == "__main__":
    main()
