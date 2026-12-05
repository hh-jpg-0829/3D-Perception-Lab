"""Size two proposed windows from cached archive directories and official poses only."""

import argparse
import csv
import io
import json
import shutil
from contextlib import ExitStack
from hashlib import file_digest, sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from fetch_kitti_subset import ARCHIVES, CHUNK, SMALL_SHA256, members_for


def motion(poses_text, window):
    poses = np.loadtxt(io.BytesIO(poses_text)).reshape(-1, 3, 4)
    first, last = window
    subset = poses[first:last + 1]
    if len(subset) != last - first + 1 or not np.isfinite(subset).all():
        raise ValueError("Incomplete reference poses")
    centres = subset[:, :, 3]
    yaw = np.unwrap(np.arctan2(subset[:, 0, 2], subset[:, 2, 2]))
    return dict(pose_file_rows=len(poses), path_m=float(np.linalg.norm(np.diff(centres, axis=0), axis=1).sum()),
                absolute_heading_change_deg=float(np.rad2deg(abs(np.diff(yaw)).sum())),
                net_heading_change_deg=float(np.rad2deg(yaw[-1] - yaw[0])),
                camera_y_span_m=float(np.ptp(centres[:, 1])))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    scope = json.loads(args.scope.read_bytes())
    a = ARCHIVES["scan"]
    tail = b"".join((args.cache / f"scan_{a.etag}" / f"{i}_{min(a.size, i + CHUNK)}.part").read_bytes()
                    for i in range(a.directory, a.size, CHUNK))
    if len(tail) != a.size - a.directory:
        raise ValueError("Incomplete scan central directory")
    rows, profiles, offsets = [], {}, []
    with ExitStack() as stack:
        archives = {"scan": stack.enter_context(ZipFile(io.BytesIO(tail)))}
        for key in SMALL_SHA256:
            path = args.cache / f"{key}.zip"
            with path.open("rb") as f:
                if file_digest(f, "sha256").hexdigest() != SMALL_SHA256[key]:
                    raise ValueError(f"Cached {key} archive hash mismatch")
            archives[key] = stack.enter_context(ZipFile(path))
        for seq, spec in scope["sequences"].items():
            pose_member = f"dataset/poses/{seq}.txt"
            profiles[seq] = motion(archives["poses"].read(pose_member), spec["scans"])
            partial = {**scope, "sequences": {seq: spec}}
            for key, archive in archives.items():
                for name in members_for(partial, key):
                    z = archive.getinfo("dataset/" + name)
                    rows.append(dict(sequence=seq, role=spec["role"], kind=key, path=name, size=z.file_size,
                                     compressed=z.compress_size, crc32=f"{z.CRC:08x}", url=ARCHIVES[key].url))
                    if key == "scan":
                        offsets.append(z.compress_size + 30 + len(z.filename.encode("ascii")))
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "member_manifest.csv").open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    receipt = dict(scope_sha256=sha256(args.scope.read_bytes()).hexdigest(), scan_directory_sha256=sha256(tail).hexdigest(),
                   scope_files=len(rows), estimated_http_range_body_bytes=sum(offsets),
                   local_raw_bytes=sum(r["size"] for r in rows), new_dataset_transfer_bytes=0,
                   free_bytes=shutil.disk_usage(args.cache).free, motion=profiles,
                   per_sequence={s: {k: sum(r["size"] for r in rows if r["kind"] == k and r["sequence"] == s)
                                     for k in archives} for s in profiles})
    (args.output / "summary.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
