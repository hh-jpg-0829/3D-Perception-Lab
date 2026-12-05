"""Inventory or selectively extract full-val files from sequential nuScenes tar archives.

The CSV must contain relative_filename. Supply a smaller CSV for a smoke run.
Inventory verifies member headers and sizes. Extraction also hashes the actual bytes.
Use a fresh report directory on each attempt and one writer per data root.
"""

import argparse
from contextlib import ExitStack
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tarfile
import tempfile


TABLES = {
    'attribute', 'calibrated_sensor', 'category', 'ego_pose', 'instance', 'log',
    'map', 'sample', 'sample_annotation', 'sample_data', 'scene', 'sensor', 'visibility',
}
TABLE_FILES = {table + '.json' for table in TABLES}
SENSOR_FILE = re.compile(r'[A-Za-z0-9_-][A-Za-z0-9_.+-]*\.pcd(?:\.bin)?\Z')
RESERVED = re.compile(r'(?i:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)')
FIELDS = ('relative_filename', 'status', 'archive', 'member_bytes', 'sha256', 'error')
CHUNK = 1024 * 1024


def allowed(name):
    """Allow only native, relative nuScenes table/map/sensor paths on both OSes."""
    parts = name.split('/')
    if len(parts) == 2:
        folder, filename = parts
        return ((folder == 'v1.0-trainval' and filename in TABLE_FILES)
                or (folder == 'maps' and bool(re.fullmatch('[0-9a-f]{32}\\.png', filename))))
    if len(parts) != 3:
        return False
    folder, sensor, filename = parts
    return (folder in ('samples', 'sweeps') and len(filename) <= 240
            and SENSOR_FILE.fullmatch(filename) is not None and not RESERVED.match(filename)
            and ((sensor == 'LIDAR_TOP' and filename.endswith('.pcd.bin'))
                 or (sensor == 'RADAR_FRONT' and filename.endswith('.pcd'))))


def read_manifest(path):
    rows = {}
    spellings = set()
    with path.open(encoding='utf-8-sig', newline='') as stream:
        records = csv.DictReader(stream)
        if not records.fieldnames or records.fieldnames.count('relative_filename') != 1:
            raise ValueError('CSV requires a unique relative_filename column')
        for record in records:
            name = record['relative_filename']
            if not name or not allowed(name):
                raise ValueError(f'Invalid or disallowed manifest path at row {records.line_num}: {name!r}')
            if name not in rows and name.casefold() in spellings:
                raise ValueError(f'Paths collide on case-insensitive filesystems: {name}')
            spellings.add(name.casefold())
            rows[name] = dict.fromkeys(FIELDS, '') | {'relative_filename': name, 'status': 'UNSCANNED'}
    if not rows:
        raise ValueError('CSV has no selected files')
    return rows


def file_mode(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError(f'Symlink or reparse point in destination: {path}')
    return info.st_mode


def save_member(source, destination, root, size, reserve):
    # Check each component under the explicit data root before following it.
    directory = root
    for part in destination.relative_to(root).parts[:-1]:
        directory = directory / part
        mode = file_mode(directory)
        if mode is None:
            directory.mkdir()
        elif not stat.S_ISDIR(mode):
            raise ValueError(f'Expected a directory: {directory}')
    mode = file_mode(destination)
    if mode is not None:
        if not stat.S_ISREG(mode) or destination.stat().st_size != size:
            raise ValueError(f'Existing destination differs in type or size: {destination}')
        expected = hashlib.file_digest(source, 'sha256').hexdigest()
        with destination.open('rb') as existing:
            if hashlib.file_digest(existing, 'sha256').hexdigest() != expected:
                raise ValueError(f'Existing file differs from archive SHA-256 {expected}: {destination}')
        return 'REUSED', expected
    if shutil.disk_usage(directory).free < size + reserve:
        raise OSError(f'Insufficient space for {size} bytes plus reserve {reserve}: {directory}')
    digest = hashlib.sha256()
    temporary = tempfile.NamedTemporaryFile(dir=directory, prefix='.v5partial-', delete=False)
    try:
        with temporary:
            written = 0
            while block := source.read(CHUNK):
                temporary.write(block)
                digest.update(block)
                written += len(block)
            if written != size:
                raise ValueError(f'Expected {size} bytes, read {written}: {destination}')
            temporary.flush()
            os.fsync(temporary.fileno())
        if os.name == 'nt':
            os.rename(temporary.name, destination)  # Windows rename refuses an existing target.
        else:
            os.link(temporary.name, destination)  # POSIX atomic no-clobber publish.
    finally:
        Path(temporary.name).unlink(missing_ok=True)
    return 'EXTRACTED', digest.hexdigest()


def scan(rows, archives, root, reserve, early_stop):
    remaining = len(rows)
    for archive in archives:
        print(f'Reading {archive}', file=sys.stderr, flush=True)
        with ExitStack() as stack:
            raw = stack.enter_context(archive.open('rb'))
            gzipped = raw.read(2) == b'\x1f\x8b'
            raw.seek(0)
            stream = stack.enter_context(gzip.GzipFile(fileobj=raw)) if gzipped else raw
            contents = stack.enter_context(tarfile.open(fileobj=stream, mode='r|*', bufsize=CHUNK))
            for member in contents:
                contents.members.clear()  # Only regular files are accepted; no link resolution is used.
                name = member.name.removeprefix('./')
                if name not in rows:
                    continue
                row = rows[name]
                try:
                    if row['status'] != 'UNSCANNED':
                        raise ValueError(f'Duplicate selected member, also found in {archive}: {name}')
                    row.update(archive=str(archive), member_bytes=member.size)
                    if not member.isfile() or member.issparse() or member.size <= 0:
                        raise ValueError(f'Selected member is empty or not a regular file: {name}')
                    if name.endswith('.pcd.bin') and member.size % 20:
                        raise ValueError(f'LiDAR length {member.size} is not 5 float32 values per point: {name}')
                    if root is None:
                        row['status'] = 'LISTED'
                    else:
                        with contents.extractfile(member) as source:
                            row['status'], row['sha256'] = save_member(source, root / name, root, member.size, reserve)
                except (OSError, ValueError, tarfile.TarError, EOFError, KeyboardInterrupt) as error:
                    row.update(status='ERROR', error=f'{type(error).__name__}: {error}')
                    raise
                remaining -= 1
                if early_stop and remaining == 0:
                    return True
            if gzipped:
                while stream.read(CHUNK):
                    pass  # A full scan verifies the gzip footer, including CRC and uncompressed size.
    for row in rows.values():
        if row['status'] == 'UNSCANNED':
            row['status'] = 'MISSING'
    return False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--archives', required=True, nargs='+', type=Path)
    parser.add_argument('--report-dir', required=True, type=Path, help='must not already exist')
    parser.add_argument('--extract-to', type=Path, help='explicitly enable extraction to this data root')
    parser.add_argument('--reserve-gib', type=float, default=4.0)
    parser.add_argument('--stop-when-found', action='store_true', help='skip remaining archive data once every selected member is found; later duplicates are not checked')
    args = parser.parse_args(argv)
    if not (0 <= args.reserve_gib <= sys.maxsize / 2**30):
        parser.error('--reserve-gib is outside the supported nonnegative range')
    args.report_dir.mkdir(parents=True, exist_ok=False)
    rows = {}
    error = ''
    stopped_early = False
    reserve = math.ceil(args.reserve_gib * 2**30)
    try:
        rows = read_manifest(args.manifest)
        root = args.extract_to
        if root is not None:
            root = root.absolute()
            file_mode(root)
            root.mkdir(parents=True, exist_ok=True)
        stopped_early = scan(rows, args.archives, root, reserve, args.stop_when_found)
    except (OSError, ValueError, tarfile.TarError, EOFError, csv.Error, KeyboardInterrupt) as failure:
        error = f'{type(failure).__name__}: {failure}'
    counts = {}
    for row in rows.values():
        counts[row['status']] = counts.get(row['status'], 0) + 1
    valid = not error and all(key in ('LISTED', 'REUSED', 'EXTRACTED') for key in counts)
    summary = dict(mode='extract' if args.extract_to is not None else 'inventory',
                   manifest=str(args.manifest), manifest_sha256=None, archives=list(map(str, args.archives)),
                   data_root=str(args.extract_to) if args.extract_to is not None else None,
                   reserve_bytes=reserve, unique_requested=len(rows), status_counts=counts,
                   selected_header_bytes=sum(row['member_bytes'] or 0 for row in rows.values()),
                   stopped_after_last_requested_member=stopped_early, complete=valid, error=error)
    if args.manifest.is_file():
        with args.manifest.open('rb') as stream:
            summary['manifest_sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
    with (args.report_dir / 'members.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows.values())
    (args.report_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary))
    return 0 if valid else 2


if __name__ == '__main__':
    raise SystemExit(main())
