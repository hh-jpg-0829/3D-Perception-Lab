"""Read back the published members without evaluating any algorithm or decoding class IDs."""

import argparse
import csv
from bisect import bisect_right
from hashlib import sha256
import io
import json
from pathlib import Path
import sqlite3
from zipfile import ZipFile
import zlib

import numpy as np

from fetch_kitti_subset import ARCHIVES, CHUNK


def transfer_readback(output):
    """Reconstruct partial-body progress from the next retry cursor for each pinned range."""
    a = ARCHIVES["scan"]
    cache = output/"cache"
    tail = b"".join((cache/f"scan_{a.etag}"/f"{i}_{min(i+CHUNK,a.size)}.part").read_bytes()
                    for i in range(a.directory, a.size, CHUNK))
    intervals = []
    with ZipFile(io.BytesIO(tail)) as z:
        for line in (cache/"scan_members.jsonl").read_text().splitlines():
            record = json.loads(line)
            if record["status"] != "published":
                continue
            member = z.getinfo("dataset/"+record["path"])
            addr = a.directory + member.header_offset
            body = record["payload_offset"]
            intervals.extend(((addr, addr+30+len(member.filename.encode("ascii"))),
                              (body, body+member.compress_size)))
    intervals.sort()
    starts = [lo for lo,_ in intervals]
    attempts = [[] for _ in intervals]
    uri = f"file:{(cache/'transfer.sqlite3').as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as db:
        for archive,start,size,state in db.execute("SELECT archive,start,size,state FROM requests ORDER BY rowid"):
            i = bisect_right(starts,start)-1
            if archive != "scan" or i < 0 or start >= intervals[i][1]:
                raise ValueError("Unexpected data member or metadata network request")
            attempts[i].append((start,size,state))
    received = upper = 0
    by_state = {}
    for (lo,hi), group in zip(intervals,attempts,strict=True):
        if not group or group[0][0] != lo or group[-1][2] != "received":
            raise ValueError("Incomplete or duplicated range transfer")
        for j,(start,size,state) in enumerate(group):
            stop = group[j+1][0] if j+1 < len(group) else hi
            actual = stop-start
            if not 0 <= actual <= size or (state != "reserved" and actual != size):
                raise ValueError("Cannot reconstruct gross response-body bytes")
            received += actual
            upper += size
            by_state[state] = by_state.get(state,0)+1
    if upper > 3*2**30:
        raise ValueError("Recorded transfer budget exceeded")
    return {"response_body_bytes_handed_to_downloader":received,
            "maximum_bytes_reserved_including_uncertain_retries":upper,
            "HTTP_requests_by_state":by_state, "dataset_byte_budget":3*2**30,
            "scope":"Pinned ZIP header and compressed data ranges. Application payload; excludes TCP/TLS framing."}


def checked_calibration(blob):
    matrices = {}
    for line in blob.decode("ascii").splitlines():
        name, _, values = line.partition(":")
        if name not in {"P0", "P1", "P2", "P3", "Tr"}:
            continue
        data = np.array(values.split(), dtype=np.float64)
        if name in matrices or data.shape != (12,) or not np.isfinite(data).all():
            raise ValueError(f"Duplicate, invalid or nonfinite {name}")
        matrices[name] = data.reshape(3, 4)
    if matrices.keys() != {"P0", "P1", "P2", "P3", "Tr"}:
        raise ValueError("Expected four projections and one camera-from-LiDAR transform")
    for key in ("P0", "P1", "P2", "P3"):
        if np.linalg.matrix_rank(matrices[key][:, :3]) != 3:
            raise ValueError(f"Rank deficient camera projection {key}")
    r = matrices["Tr"][:, :3]
    if (not np.allclose(r.T @ r, np.eye(3), rtol=0, atol=1e-5)
            or not np.isclose(np.linalg.det(r), 1., rtol=0, atol=1e-5)):
        raise ValueError("Tr rotation is not in SO(3)")
    return sorted(matrices)


def audit(root, output):
    with (output/"five_sequence_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    scopes = json.loads((output/"combined_scope.json").read_bytes())["sequences"]
    report = {}
    for seq in scopes:
        report[seq] = {"first_last": scopes[seq]["scans"], "scans": 0, "labels": 0,
                       "matched_points": 0, "image_2": 0}
    scanned = {}
    labels = {}
    for item in rows:
        blob = (root/item["path"]).read_bytes()
        if (int(item["size_bytes"]) != len(blob) or sha256(blob).hexdigest() != item["sha256"]
                or f"{zlib.crc32(blob):08x}" != item["crc32"]):
            raise ValueError(f"Member fingerprint mismatch: {item['path']}")
        seq = item["sequence"]
        key = seq, item["frame"]
        stats = report[seq]
        if item["kind"] == "scan":
            points = np.frombuffer(blob, "<f4").reshape(-1, 4)
            if key in scanned or not points.size or not np.isfinite(points).all():
                raise ValueError(f"Invalid scan {key}")
            scanned[key] = len(points)
            stats["scans"] += 1
            stats["matched_points"] += len(points)
        elif item["kind"] == "labels":
            if key in labels:
                raise ValueError(f"Duplicate labels {key}")
            labels[key] = len(np.frombuffer(blob, "<u4"))
            stats["labels"] += 1
        elif item["kind"] == "calib":
            stats["calibration_fields"] = checked_calibration(blob)
        elif item["kind"] == "poses":
            poses = np.loadtxt(blob.splitlines()).reshape(-1, 3, 4)
            rots = poses[:, :, :3]
            if (len(poses) <= scopes[seq]["scans"][1] or not np.isfinite(poses).all()
                    or not np.allclose(rots.transpose(0, 2, 1) @ rots, np.eye(3), rtol=0, atol=1e-5)
                    or not np.allclose(np.linalg.det(rots), 1., rtol=0, atol=1e-5)):
                raise ValueError(f"Incomplete or invalid official reference poses {seq}")
            stats["official_pose_rows"] = len(poses)
        elif item["kind"] == "image_2":
            stats["image_2"] += 1
    expected = {(s, f"{i:06}") for s, v in scopes.items() for i in range(v["scans"][0], v["scans"][1]+1)}
    if set(scanned) != expected or scanned != labels:
        raise ValueError("Missing, extra or unaligned acquisition rows")
    if not all("calibration_fields" in s and "official_pose_rows" in s for s in report.values()):
        raise ValueError("Missing calibration or reference")
    result = {"crc32_sha256_size_match": len(rows), "aligned_scans": len(scanned), "by_sequence": report,
              "transfer":transfer_readback(output)}
    with (output/"independent_format_readback.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit(args.data_root, args.output)
