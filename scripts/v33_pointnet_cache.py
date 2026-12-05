"""Build the clean 04/07-only development feature cache; never use it for corruptions."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from perception_lab.learning.v33_pointnet import observation_features
from perception_lab.pointcloud.kitti import load_kitti_bin, load_semantickitti_label

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    config = json.loads((ROOT/"configs/v3_pointnet_ground.json").read_text())
    args.out.mkdir(parents=True, exist_ok=False)
    records = []
    for split in ("train", "validation", "test"):
        for sequence, (first,last) in config["splits"][split].items():
            if sequence not in ("04","07"):
                raise ValueError("Only development drives may enter this cache")
            base = args.data/"sequences"/sequence
            for frame in range(first,last+1):
                start = perf_counter()
                scan_path = base/"velodyne"/f"{frame:06}.bin"
                label_path = base/"labels"/f"{frame:06}.label"
                scan = load_kitti_bin(scan_path)
                ids = load_semantickitti_label(label_path,expected_points=len(scan))
                loaded = perf_counter()
                rows,features = observation_features(scan, use_plane=True)
                processed = perf_counter()
                np.savez(args.out/f"{sequence}_{frame:06}.npz",features=features,
                         ids=ids[rows].astype(np.uint16),rows=rows.astype(np.int32))
                records.append(dict(split="diagnosis" if split=="test" else split,
                     sequence=sequence,frame=frame,raw_points=len(scan),roi_points=len(rows),
                     invalid=int(np.sum(features[:,5]==0)),read_ms=1000*(loaded-start),
                     preprocess_ms=1000*(processed-loaded),write_ms=1000*(perf_counter()-processed),
                     scan_sha256=hashlib.sha256(scan_path.read_bytes()).hexdigest(),
                     labels_sha256=hashlib.sha256(label_path.read_bytes()).hexdigest()))
    with (args.out/"manifest.csv").open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=records[0])
        w.writeheader()
        w.writerows(records)
    print("Completed",len(records),"development frames",flush=True)


if __name__=="__main__":
    main()
