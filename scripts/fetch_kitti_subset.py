"""Fetch the frozen KITTI subset from pinned official archives, with bounded HTTP ranges."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import file_digest, sha256
import io
import http.client
import json
import os
from pathlib import Path
import sqlite3
import struct
from threading import Lock
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.request import Request, urlopen
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED
import zlib


LIMIT = 2 * 1024**3
CHUNK = 2 * 1024**2
DEFAULT_SCOPE = Path(__file__).resolve().parents[1] / "configs/v2_dataset_scope.json"
S3 = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_"


@dataclass(frozen=True)
class Archive:
    key: str
    url: str
    size: int
    etag: str
    directory: int


ARCHIVES = {
    a.key: a for a in (
        Archive("calib", S3+"calib.zip", 600238, "c88231cf2f7a58ee91d5891b09990539", 595816),
        Archive("poses", S3+"poses.zip", 1309620, "3a0e3b5db6625780a673a4b535e88b78", 1308524),
        Archive("labels", "https://www.semantic-kitti.org/assets/data_odometry_labels.zip",
                179298418, "aafe072-58e4321ecbea8", 176740764),
        Archive("scan", S3+"velodyne.zip", 84786535790, "34d95a5a43ab5c3c4bd2190b4f380190-5054", 84781246416),
        Archive("image_2", S3+"color.zip", 68989244961, "737518363a6617bcc2e2d2210becdac4-8225", 68978758117),
    )
}
# Whole-file digests recorded during the first pinned, official retrieval.
SMALL_SHA256 = {
    "calib": "fa45d2bbff828776e6df689b161415fb7cd719345454b6d3567c2ff81fa4d075",
    "poses": "a969190799bb3fc4a15f5f0675b1ee6b7067292599b3269bdafc1e5ba883b9e1",
    "labels": "408ec524636a393bae0288a0b2f48bf5418a1af988e82dee8496f89ddb7e6dda",
}


class Ledger:
    """A persistent transfer cap. Incomplete requests retain their full reservation."""

    def __init__(self, directory):
        self.lock = Lock()
        self.db = sqlite3.connect(directory / "transfer.sqlite3", check_same_thread=False, timeout=60)
        self.db.execute("CREATE TABLE IF NOT EXISTS requests "
                        "(archive TEXT, start INTEGER, size INTEGER, state TEXT)")
        self.db.commit()

    def reserve(self, archive, start, size):
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            used = self.db.execute("SELECT COALESCE(SUM(size),0) FROM requests").fetchone()[0]
            if used + size > LIMIT:
                self.db.rollback()
                raise RuntimeError("The cumulative 2 GiB payload reservation would be exceeded")
            record = self.db.execute("INSERT INTO requests VALUES (?,?,?,'reserved')",
                                     (archive, start, size)).lastrowid
            self.db.commit()
            return record

    def finish(self, record, received=None):
        with self.lock:
            if received is None:
                self.db.execute("UPDATE requests SET state='received' WHERE rowid=?", (record,))
            else:
                self.db.execute("UPDATE requests SET state='short', size=? WHERE rowid=?", (received, record))
            self.db.commit()


def get_range(a, start, stop, ledger):
    if not 0 <= start < stop <= a.size:
        raise ValueError("Invalid byte range")
    data = bytearray()
    failures = 0
    while start + len(data) < stop:
        cursor = start + len(data)
        n = stop - cursor
        rid = ledger.reserve(a.key, cursor, n)
        request = Request(a.url, headers={"Range": f"bytes={cursor}-{stop-1}",
                          "If-Match": f'"{a.etag}"', "Accept-Encoding": "identity"})
        try:
            with urlopen(request, timeout=30) as response:
                if (response.status != 206 or response.headers.get("Content-Range") !=
                        f"bytes {cursor}-{stop-1}/{a.size}" or response.headers.get("ETag") != f'"{a.etag}"'
                        or int(response.headers["Content-Length"]) != n):
                    raise ValueError(f"Unexpected range/ETag: {a.key} / {cursor}-{stop-1}")
                while start+len(data) < stop:
                    chunk = response.read1(min(256*1024, stop-start-len(data)))
                    if not chunk:
                        break
                    data.extend(chunk)
            count = len(data)+start-cursor
            ledger.finish(rid, None if count == n else count)
            if count == 0:
                raise ConnectionError("No bytes returned")
            failures = 0
        except (OSError, http.client.HTTPException) as exc:
            # The live request's uncertain bytes stay reserved against the ceiling.
            failures += 1
            print(f"retry {a.key} {cursor}-{stop} failure={failures} {exc}", flush=True)
            if failures == 6:
                raise
            sleep(min(failures, 3))
    return bytes(data)


def publish(path, data):
    """Exclusive final publication, preserving an existing destination on Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        stream.write(data)
    try:
        if os.name == "nt":
            temp.rename(path)  # Windows refuses to replace any existing destination.
        else:
            os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def cached_interval(a, start, end, cache, ledger):
    part = cache / f"{a.key}_{a.etag}" / f"{start}_{end}.part"
    if not part.exists():
        publish(part, get_range(a, start, end, ledger))
    if part.stat().st_size != end-start:
        raise ValueError(f"Incomplete cache file: {part}")
    return part


def collect(a, start, stop, cache, ledger, workers):
    intervals = [(i, min(i+CHUNK, stop)) for i in range(start, stop, CHUNK)]
    with ThreadPoolExecutor(workers) as pool:
        parts = list(pool.map(lambda r: cached_interval(a, *r, cache, ledger), intervals))
    return b"".join(p.read_bytes() for p in parts)


def members_for(scope, key):
    names = []
    for seq, window in scope["sequences"].items():
        if key in ("poses", "calib"):
            names.append(scope["dataset_layout"][key].format(sequence=seq))
            continue
        bounds = window.get("image_2") if key == "image_2" else window["scans"]
        if bounds is not None:
            names.extend(scope["dataset_layout"][key].format(sequence=seq, frame=i)
                         for i in range(bounds[0], bounds[1]+1))
    return names


def checked(data, info):
    if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
        raise ValueError(f"Size/CRC32 mismatch for {info.filename}")
    return data


def remote_member(a, info, base, ledger):
    name = info.filename.encode("ascii")
    start = base + info.header_offset
    h = get_range(a, start, start+30+len(name), ledger)
    sig, _, flags, method, _, _, _, _, _, name_len, extra_len = struct.unpack("<I5H3I2H", h[:30])
    if (sig != 0x04034b50 or flags & 1 or name_len != len(name) or h[30:] != name
            or method != info.compress_type or method not in (ZIP_STORED, ZIP_DEFLATED)):
        raise ValueError(f"Unexpected local ZIP header: {name}")
    payload = start+30+name_len+extra_len
    data = get_range(a, payload, payload+info.compress_size, ledger)
    return checked(data if method == ZIP_STORED else zlib.decompress(data, -15), info), payload


def fetch(a, scope, root, cache, ledger, workers):
    small = a.key in ("poses", "calib", "labels")
    if small:
        package = cache / f"{a.key}.zip"
        if not package.exists():
            publish(package, collect(a, 0, a.size, cache, ledger, workers))
        if package.stat().st_size != a.size:
            raise ValueError(f"Invalid archive size: {package}")
        with package.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != SMALL_SHA256[a.key]:
                raise ValueError(f"Invalid archive SHA-256: {package}")
        container = ZipFile(package)
    else:
        # ZIP64 offsets become relative to this tail when opened by zipfile.
        directory = collect(a, a.directory, a.size, cache, ledger, workers)
        container = ZipFile(io.BytesIO(directory))
    manifest = cache / f"{a.key}_members.jsonl"
    names = members_for(scope, a.key)
    with container, manifest.open("a", encoding="utf-8") as log:
        def get(relative):
            info = container.getinfo("dataset/" + relative)
            path = root / relative
            offset = None
            if path.exists():
                data = checked(path.read_bytes(), info)
                status = "reused"
            else:
                if small:
                    data = checked(container.read(info), info)
                else:
                    data, offset = remote_member(a, info, a.directory, ledger)
                publish(path, data)
                status = "published"
            return dict(path=relative, archive=a.key, url=a.url, etag=a.etag, size=len(data),
                        crc32=f"{info.CRC:08x}", sha256=sha256(data).hexdigest(), status=status,
                        payload_offset=offset, compressed_bytes=info.compress_size)
        with ThreadPoolExecutor(workers) as pool:
            for i, record in enumerate(pool.map(get, names), start=1):
                log.write(json.dumps(record)+"\n")
                log.flush()
                if i % 20 == 0 or i == len(names):
                    print(f"{a.key}: {i}/{len(names)} verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--kinds", nargs="+", choices=list(ARCHIVES), default=list(ARCHIVES))
    args = parser.parse_args()
    if not 1 <= args.workers <= 24:
        parser.error("workers must be between 1 and 24")
    scope = json.loads(DEFAULT_SCOPE.read_bytes())
    args.cache.mkdir(exist_ok=True, parents=True)
    ledger = Ledger(args.cache)
    try:
        for key in args.kinds:
            fetch(ARCHIVES[key], scope, args.data_root, args.cache, ledger, args.workers)
    finally:
        ledger.db.close()


if __name__ == "__main__":
    main()
