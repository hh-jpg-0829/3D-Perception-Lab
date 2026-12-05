"""Run the pinned author's KITTI-C generators and check a V4 pair byte for byte.

Run on Linux/WSL because the author CLIs use a fork-based multiprocessing pool.
Supply the two upstream gen_*.py files from commit
481a3b8634b2d291b84736cab1b546ed266efafa at create/kitti_c/{beam_missing,crosstalk}/.
No network or labels are required by this check.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from perception_lab.pointcloud.kitti import load_kitti_bin
from perception_lab.robustness.v4_pairs import corrupt_scan


OFFICIAL = {
    "beam_missing": ("gen_beam_missing.py", "02f6ca49aff21db8001b66f1fcdb9e17bd1292365ebe35b5caf2eaa34bfaea85"),
    "cross_talk": ("gen_crosstalk.py", "7c64a769db20290874e72308fe0a08cb87f847ef604238ce6f3e89810721848a"),
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", required=True, type=Path)
    parser.add_argument("--scan", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    files = {}
    for name, (filename, expected) in OFFICIAL.items():
        path = (args.sources / filename).resolve()
        if sha256(path.read_bytes()) != expected:
            raise ValueError(f"Unexpected author code: {path}")
        files[name] = path

    obs = load_kitti_bin(args.scan)
    args.output.mkdir(exist_ok=False, parents=True)
    data = args.output / "input"
    (data / "training/velodyne").mkdir(parents=True)
    (data / "ImageSets").mkdir()
    shutil.copyfile(args.scan, data / "training/velodyne" / args.scan.name)
    (data / "ImageSets/val.txt").write_text(args.scan.stem + "\n", encoding="ascii")

    checks = []
    for name, path in files.items():
        folder = args.output / name
        command = [sys.executable, str(path), "-c", "1", "-r", str(data), "-d", str(folder)]
        with (args.output / (name + ".log")).open("x", encoding="utf8") as stream:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
        official_bytes = (folder / "velodyne" / args.scan.name).read_bytes()
        pair = corrupt_scan(obs, name, seed=1205)
        actual_bytes = pair.points.astype("<f4", copy=False).tobytes()
        checks.append(dict(condition=name, author_argv=command,
                           official_sha256=sha256(official_bytes), v4_sha256=sha256(actual_bytes),
                           equal=(official_bytes == actual_bytes), **{"pair": pair.metadata}))
    receipt = dict(scan=str(args.scan), scan_sha256=sha256(args.scan.read_bytes()),
                   numpy=np.__version__, python=sys.version, author_seed=1205, checks=checks)
    (args.output / "parity.json").write_text(json.dumps(receipt, indent=2), encoding="utf8")
    if not all(check["equal"] for check in checks):
        raise RuntimeError("Registered paired generator output differs from official CLI")
    print(f"{args.scan.name}: official beam_missing and cross_talk outputs byte-identical")


if __name__ == "__main__":
    main()
