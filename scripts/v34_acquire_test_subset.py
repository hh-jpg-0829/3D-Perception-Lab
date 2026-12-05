"""Import authorized 00/01 members with ranged reads, a persistent budget and sealed labels."""

import argparse
import csv
import io
import json
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from acquire_v33_data import LimitedLedger
from fetch_kitti_subset import ARCHIVES, CHUNK, SMALL_SHA256, checked, get_range, publish
from perception_lab.fusion.projection import read_odometry_calibration


def obtain_scan(z, data):
    if len(data) < 30 or not data.startswith(b"PK\x03\x04"):
        raise ValueError("Invalid local member signature")
    if struct.unpack_from("<H", data, 6)[0] & 1:
        raise ValueError("Encrypted ZIP member is outside the authorized archive format")
    method = struct.unpack_from("<H", data, 8)[0]
    name_len, extra = struct.unpack_from("<HH", data, 26)
    if data[30:30 + name_len] != z.filename.encode("ascii") or method != z.compress_type:
        raise ValueError("Unexpected scan member name or compression")
    start = 30 + name_len + extra
    raw = data[start:start + z.compress_size]
    if len(raw) != z.compress_size or method not in (0, 8):
        raise ValueError("Unexpected or incomplete scan payload")
    return checked(raw if method == 0 else zlib.decompress(raw, -15), z)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("scope", "plan", "cache", "data", "work"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--workers", type=int, default=12, choices=range(1, 25))
    args = p.parse_args()
    digest = sha256(args.scope.read_bytes()).hexdigest()
    if digest != "4106a543dbf7679550642775c0d7bc5110bbcf28ea659969a8b6a7028d623927":
        raise ValueError("Expected authorized immutable 00/01 window spec")
    with (args.plan / "member_manifest.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    expected = {f"sequences/{s}/{kind}/{i:06d}.{suffix}" for s in ("00", "01") for i in range(600)
                for kind, suffix in (("velodyne", "bin"), ("labels", "label"))}
    expected.update({path for s in ("00", "01") for path in (f"poses/{s}.txt", f"sequences/{s}/calib.txt")})
    if len(rows) != len(expected) or {r["path"] for r in rows} != expected:
        raise ValueError("Manifest differs from authorization")
    args.work.mkdir(parents=True, exist_ok=True)
    archive = ARCHIVES["scan"]
    tail = b"".join((args.cache / f"scan_{archive.etag}" / f"{i}_{min(archive.size,i+CHUNK)}.part").read_bytes()
                    for i in range(archive.directory, archive.size, CHUNK))
    if sha256(tail).hexdigest() != json.loads((args.plan / "summary.json").read_bytes())["scan_directory_sha256"]:
        raise ValueError("Central directory fingerprint mismatch")
    ledger = LimitedLedger(args.work)
    done = []
    with ZipFile(io.BytesIO(tail)) as scans:
        ordered = sorted((z.header_offset + archive.directory, z.filename) for z in scans.infolist())
        bounds = {name: (start, end) for (start, name), (end, _) in zip(ordered, ordered[1:] + [(archive.directory, "")])}

        def save(row, z, loader):
            path = args.data / ("sealed_final" if row["sequence"] == "00" else "replication") / row["path"]
            if z.CRC != int(row["crc32"], 16) or z.file_size != int(row["size"]):
                raise ValueError(f"Manifest mismatch {z.filename}")
            exists = path.exists()
            raw = checked(path.read_bytes(), z) if exists else loader()
            if row["kind"] == "scan":
                if len(raw) == 0 or len(raw) % 16 or not np.isfinite(np.frombuffer(raw, dtype="<f4")).all():
                    raise ValueError(f"Invalid scan {z.filename}")
            if row["kind"] == "poses":
                poses = np.loadtxt(io.BytesIO(raw))
                expected_rows = {"00": 4541, "01": 1101}[row["sequence"]]
                if poses.shape != (expected_rows, 12) or not np.isfinite(poses).all():
                    raise ValueError(f"Incomplete official poses {z.filename}")
                rot = poses.reshape(-1, 3, 4)[:, :, :3]
                if not np.allclose(rot @ rot.transpose(0, 2, 1), np.eye(3), atol=2e-5) or not np.allclose(np.linalg.det(rot), 1.0, atol=2e-5):
                    raise ValueError(f"Invalid reference rotation {z.filename}")
            if not exists:
                publish(path, raw)
            if row["kind"] == "calib":
                read_odometry_calibration(path)
            return {**row, "sha256": sha256(raw).hexdigest(), "location": str(path), "status": "crc_size_verified"}

        def scan(row):
            z = scans.getinfo("dataset/" + row["path"])
            lo, hi = bounds[z.filename]
            if not 30 + z.compress_size <= hi - lo < z.compress_size + 2048:
                raise ValueError(f"Non-contiguous member boundary {z.filename}")
            return save(row, z, lambda: obtain_scan(z, get_range(archive, lo, hi, ledger)))

        for key in ("calib", "poses", "labels"):
            path = args.cache / f"{key}.zip"
            with path.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != SMALL_SHA256[key]:
                    raise ValueError(f"Cache hash mismatch {key}")
            with ZipFile(path) as az:
                for r in (r for r in rows if r["kind"] == key):
                    info = az.getinfo("dataset/" + r["path"])
                    done.append(save(r, info, lambda: checked(az.read(info), info)))
        with ThreadPoolExecutor(args.workers) as pool:
            for n, item in enumerate(pool.map(scan, (r for r in rows if r["kind"] == "scan")), 1):
                done.append(item)
                if n % 100 == 0:
                    print(f"verified scans {n}/1200", flush=True)
    by_path = {r["path"]: r for r in done}
    for r in (r for r in done if r["kind"] == "scan"):
        lab = r["path"].replace("velodyne", "labels").replace(".bin", ".label")
        if int(r["size"]) != 4 * int(by_path[lab]["size"]):
            raise ValueError(f"Scan/label row-count mismatch {lab}")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=done[0])
    writer.writeheader()
    writer.writerows(sorted(done, key=lambda r: r["path"]))
    manifest = args.work / "verified.csv"
    payload = stream.getvalue().encode("utf-8")
    if manifest.exists():
        if manifest.read_bytes() != payload:
            raise ValueError("Existing verified manifest differs from local recheck")
    else:
        publish(manifest, payload)
    budget = dict(ledger.db.execute("SELECT state,sum(size) FROM requests GROUP BY state"))
    ledger.db.close()
    print(json.dumps(dict(files=len(done), paired_frames=1200, ledger_bytes=budget, labels_scored=0)), flush=True)


if __name__ == "__main__":
    main()
