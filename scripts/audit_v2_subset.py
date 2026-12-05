"""离线盘点 v2 清单中的 KITTI 文件，分别记录文件可用性和逐点配对。"""

import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from stat import S_ISREG
from struct import error as StructError
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from perception_lab.pointcloud.kitti import load_kitti_bin
from perception_lab.run_artifacts import publish_directory


DEFAULT_SCOPE = Path(__file__).resolve().parents[1] / "configs/v2_dataset_scope.json"


def inclusive_range(bounds):
    start, end = bounds
    if not (type(start) is int and type(end) is int and 0 <= start <= end):
        raise ValueError(f"Invalid inclusive frame range: {bounds}")
    return range(start, end + 1)


def check_content(path, kind, byte_count, last_frame, scan_points):
    """返回记录数（如适用）；标签在扫描缺失时只能核验自身格式。"""
    if kind == "scan":
        return len(load_kitti_bin(path))
    if kind == "labels":
        if byte_count == 0 or byte_count % 4:
            raise ValueError("Expected a nonempty array of little-endian uint32 labels")
        count = byte_count // 4
        if scan_points is not None and count != scan_points:
            raise ValueError(f"{count} labels for {scan_points} original scan points")
        return count
    if kind == "image_2":
        with Image.open(path) as image:
            if image.format != "PNG":
                raise ValueError("Expected PNG image")
            image.verify()
        with Image.open(path) as image:
            image.load()
        return None
    if kind == "poses":
        lines = path.read_text(encoding="ascii").splitlines()
        if not lines or any(len(line.split()) != 12 for line in lines):
            raise ValueError("Expected 12 numbers in each pose row")
        poses = np.array([line.split() for line in lines], dtype=np.float64)
        if not np.isfinite(poses).all() or len(poses) <= last_frame:
            raise ValueError(f"Expected finite 3x4 poses covering original frame {last_frame}")
        rotations = poses.reshape(-1, 3, 4)[:, :, :3]
        if (np.max(np.abs(rotations)) > 1.00001
                or not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), rtol=0, atol=1e-5)
                or not np.allclose(np.linalg.det(rotations), 1.0, rtol=0, atol=1e-5)):
            raise ValueError("Invalid pose rotation")
        return len(poses)

    matrices = {}
    for line in path.read_text(encoding="ascii").splitlines():
        name, _, values = line.partition(":")
        if name in ("P2", "Tr"):
            if name in matrices:
                raise ValueError(f"Duplicate calibration key: {name}")
            matrices[name] = np.array(values.split(), dtype=np.float64)
    for name in ("P2", "Tr"):
        matrix = matrices.get(name)
        if matrix is None or matrix.shape != (12,) or not np.isfinite(matrix).all():
            raise ValueError(f"Expected 12 finite calibration entries for {name}")
    return None


def inspect(root, layout, sequence, kind, last_frame, frame=None, scan_points=None):
    relative = layout[kind].format(sequence=sequence, frame=frame)
    path = root / relative
    row = dict(sequence=sequence, frame="" if frame is None else f"{frame:06d}", kind=kind,
               path=relative, status="valid", size_bytes=None, records=None, sha256="", detail="")
    try:
        before = path.stat()
        row["size_bytes"] = before.st_size
        if not S_ISREG(before.st_mode):
            raise ValueError("Expected a regular file")
        row["records"] = check_content(path, kind, row["size_bytes"], last_frame, scan_points)
        row["sha256"] = sha256(path.read_bytes()).hexdigest()
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("File changed during validation")
        if kind == "labels" and scan_points is None:
            row.update(status="unpaired", detail="No valid scan for point-count comparison")
    except FileNotFoundError:
        row.update(status="missing", detail="File not present")
    except PermissionError as error:
        row.update(status="unreadable", detail=str(error))
    except (ValueError, OSError, SyntaxError, StructError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as error:
        row.update(status="invalid", detail=str(error))
    return row


def audit(data_root, scope, output_dir):
    if not data_root.is_dir():
        raise ValueError(f"Dataset root is not available: {data_root}")
    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {output_dir}")
    source = scope.read_bytes()
    plan = json.loads(source)
    rows, per_sequence = [], {}
    for sequence, requested in plan["sequences"].items():
        scans = inclusive_range(requested["scans"])
        images = inclusive_range(requested["image_2"]) if "image_2" in requested else ()
        if not all(i in scans for i in images):
            raise ValueError(f"{sequence}: image_2 frames must be inside the scan range")
        last = scans.stop - 1
        layout = plan["dataset_layout"]
        calib = inspect(data_root, layout, sequence, "calib", last)
        poses = inspect(data_root, layout, sequence, "poses", last)
        rows.extend((calib, poses))
        valid_scans = aligned = triplets = consecutive = longest = 0
        for frame in scans:
            scan = inspect(data_root, layout, sequence, "scan", last, frame)
            scan_ok = scan["status"] == "valid"
            count = scan["records"] if scan_ok else None
            label = inspect(data_root, layout, sequence, "labels", last, frame, count)
            rows.extend((scan, label))
            valid_scans += scan_ok
            aligned += label["status"] == "valid"
            consecutive = consecutive + 1 if scan_ok else 0
            longest = max(consecutive, longest)
            if frame in images:
                image = inspect(data_root, layout, sequence, "image_2", last, frame)
                rows.append(image)
                triplets += scan_ok and image["status"] == "valid" and calib["status"] == "valid"
        per_sequence[sequence] = dict(planned_scans=len(scans), valid_scans=valid_scans,
                                      aligned_scan_label_pairs=aligned, planned_images=len(images),
                                      matched_scan_image_calib=triplets, longest_contiguous_scans=longest,
                                      calib_status=calib["status"], poses_status=poses["status"])

    summary = dict(checked_utc=datetime.now(timezone.utc).isoformat(), data_root=str(data_root.resolve()),
                   scope_sha256=sha256(source).hexdigest(), expected_members=len(rows),
                   member_status=dict(Counter(r["status"] for r in rows)), sequences=per_sequence,
                   files_by_kind={k: dict(Counter(r["status"] for r in rows if r["kind"] == k))
                                  for k in plan["dataset_layout"]},
                   note="Inventory only. Missing members are not experiment failures. SHA-256 values "
                        "are local fingerprints. Equal point counts do not establish semantic correctness.")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temporary:
        staged = Path(temporary) / "inventory"
        staged.mkdir()
        with (staged / "members.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        with (staged / "summary.json").open("x", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        publish_directory(staged, output_dir)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path, help="含 sequences/ 和 poses/ 的目录")
    parser.add_argument("--scope", type=Path, default=DEFAULT_SCOPE)
    parser.add_argument("--output-dir", required=True, type=Path, help="未使用的新输出目录")
    args = parser.parse_args()
    print(json.dumps(audit(args.data_root, args.scope, args.output_dir), indent=2, ensure_ascii=False))
