"""Locate the local nuScenes mini tarball, extract without replacing data, verify referenced files."""
import gzip
import hashlib
import json
import os
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath, PureWindowsPath


def relative_name(name):
    path = PurePosixPath(name)
    windows = PureWindowsPath(name)
    if (path.is_absolute() or windows.drive or "\\" in name or ":" in name
            or ".." in path.parts or any(p.endswith((" ", ".")) or PureWindowsPath(p).is_reserved()
                                         for p in path.parts)):
        raise ValueError(f"Unsafe archive path: {name!r}")
    return Path(*path.parts)


def verify_inventory(root, *, expected_scenes=10):
    root = Path(root)
    for name in ("v1.0-mini", "samples", "sweeps"):
        if not (root / name).is_dir():
            raise FileNotFoundError(root / name)
    metadata = root / "v1.0-mini"
    required = ("scene", "sample", "sample_data", "sensor", "calibrated_sensor", "ego_pose",
                "sample_annotation", "instance", "category", "log", "map", "attribute", "visibility")
    for table in required:
        if not (metadata / f"{table}.json").stat().st_size:
            raise ValueError(f"Empty metadata table {table}")
    scenes = json.loads((metadata / "scene.json").read_bytes())
    records = json.loads((metadata / "sample_data.json").read_bytes())
    if len(scenes) != expected_scenes or not records:
        raise ValueError(f"Unexpected scene or sample_data count: {len(scenes)}, {len(records)}")
    totals = {"samples": 0, "sweeps": 0}
    size = 0
    seen = set()
    for row in records:
        rel = relative_name(row["filename"])
        if not rel.parts or rel.parts[0] not in totals or row["token"] in seen:
            raise ValueError(f"Invalid sensor record {row['token']}: {rel}")
        seen.add(row["token"])
        n = (root / rel).stat().st_size
        if not n or (str(rel).lower().endswith(".pcd.bin") and n % 20):
            raise ValueError(f"Invalid sensor file length: {rel} ({n})")
        size += n
        totals[rel.parts[0]] += 1
    if not all(totals.values()):
        raise ValueError("Both keyframe samples and non-keyframe sweeps are required")
    for row in json.loads((metadata / "map.json").read_bytes()):
        if not (root / relative_name(row["filename"])).stat().st_size:
            raise ValueError(f"Empty map {row['filename']}")
    return {"scene_count": len(scenes), "sensor_records": totals, "referenced_sensor_bytes": size}


def _same(existing, staged):
    if existing.stat().st_size != staged.stat().st_size:
        return False
    with existing.open("rb") as a, staged.open("rb") as b:
        return hashlib.file_digest(a, "sha256").digest() == hashlib.file_digest(b, "sha256").digest()


def extract_local(archive, root):
    root = Path(root).resolve()
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".mini_unpack_", dir=root.parent) as work:
        stage = Path(work)
        expanded = 0
        with gzip.open(archive, "rb") as stream, tarfile.open(fileobj=stream, mode="r|") as src:
            for item in src:
                dest = stage / relative_name(item.name)
                if item.isdir():
                    dest.mkdir(parents=True, exist_ok=True)
                    continue
                if not item.isfile() or item.size < 0:
                    raise ValueError(f"Unsupported tar member: {item.name}")
                expanded += item.size
                if expanded > 24 * 1024**3:
                    raise ValueError("Archive exceeds the mini-only 24 GiB expanded-size bound")
                dest.parent.mkdir(parents=True, exist_ok=True)
                with src.extractfile(item) as source, dest.open("xb") as target:
                    shutil.copyfileobj(source, target, length=1024**2)
            while stream.read(1024**2):
                pass  # read through the gzip CRC/footer
        receipt = verify_inventory(stage)
        if not root.exists():
            from perception_lab.run_artifacts import publish_directory
            publish_directory(stage, root)
        else:
            # Verify all collisions before extending an existing partial unpack.
            files = [p for p in stage.rglob("*") if p.is_file()]
            for p in files:
                target = root / p.relative_to(stage)
                if not target.resolve().is_relative_to(root):
                    raise ValueError(f"Existing directory redirects outside data root: {target}")
                if target.exists() and not _same(target, p):
                    raise FileExistsError(f"Existing file differs; preserved: {target}")
            for p in files:
                target = root / p.relative_to(stage)
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    # Hard links are unavailable on exFAT. On Windows rename fails on collision.
                    if os.name == "nt":
                        p.rename(target)
                    else:
                        with target.open("xb") as dst, p.open("rb") as src_file:
                            shutil.copyfileobj(src_file, dst)
        return dict(receipt, archive=str(Path(archive).resolve()), archive_bytes=Path(archive).stat().st_size,
                    expanded_archive_bytes=expanded)


def prepare(root, archives):
    root = Path(root)
    try:
        return verify_inventory(root)
    except (FileNotFoundError, ValueError, KeyError) as incomplete:
        invalid = []
        for archive in archives:
            if Path(archive).is_file():
                try:
                    return extract_local(archive, root)
                except (gzip.BadGzipFile, EOFError, tarfile.TarError, FileNotFoundError, ValueError) as error:
                    invalid.append(f"{archive}: {error}")
        if invalid:
            raise ValueError("Local archive verification failed: " + " | ".join(invalid)) from incomplete
        places = ", ".join(str(p) for p in archives)
        raise FileNotFoundError(f"Incomplete data root {root} ({incomplete}); no local tarball in {places}") from incomplete
