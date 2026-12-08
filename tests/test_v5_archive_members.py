import csv
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import tarfile
from types import SimpleNamespace

import pytest

from scripts import v5_archive_members as archive_tool


LIDAR = 'samples/LIDAR_TOP/n1__LIDAR_TOP__1.pcd.bin'
RADAR = 'sweeps/RADAR_FRONT/n1__RADAR_FRONT__2.pcd'
META = 'v1.0-trainval/scene.json'
MAP = 'maps/' + 'a' * 32 + '.png'


def write_archive(path, members):
    with tarfile.open(path, 'w:gz') as archive:
        for name, payload in members:
            item = tarfile.TarInfo(name)
            if payload is None:
                item.type = tarfile.SYMTYPE
                item.linkname = '../../outside'
                archive.addfile(item)
            else:
                item.size = len(payload)
                archive.addfile(item, io.BytesIO(payload))
    return path


def run(tmp, label, names, archives, *flags):
    manifest = tmp / (label + '.csv')
    with manifest.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['relative_filename'])
        writer.writerows((name,) for name in names)
    report = tmp / label
    result = archive_tool.main(['--manifest', str(manifest), '--report-dir', str(report),
                                '--archives', *map(str, archives), *map(str, flags)])
    with (report / 'members.csv').open(newline='', encoding='utf-8') as stream:
        rows = {row['relative_filename']: row for row in csv.DictReader(stream)}
    return result, json.loads((report / 'summary.json').read_text()), rows


def test_inventory_extract_and_resume_with_no_overwrite(tmp_path):
    a = write_archive(tmp_path / 'a.tgz', [('./' + LIDAR, bytes(40)), (META, b'[]'),
                                         ('../../trap', b'bad')])
    b = write_archive(tmp_path / 'b.tgz', [(RADAR, b'pcd-body'), (MAP, b'map-bytes')])
    names = [LIDAR, RADAR, META, MAP, LIDAR]
    root = tmp_path / 'data'
    rc, summary, rows = run(tmp_path, 'inventory', names, [a, b])
    assert rc == 0 and summary['status_counts'] == {'LISTED': 4}
    assert summary['selected_header_bytes'] == 59 and rows[RADAR]['sha256'] == ''
    assert not root.exists()
    rc, summary, rows = run(tmp_path, 'extract', names, [a, b], '--extract-to', root)
    assert rc == 0 and summary['status_counts'] == {'EXTRACTED': 4}
    assert rows[LIDAR]['sha256'] == hashlib.sha256(bytes(40)).hexdigest()
    assert set(p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()) == set(names)
    rc, summary, _ = run(tmp_path, 'resume', names, [a, b], '--extract-to', root)
    assert rc == 0 and summary['status_counts'] == {'REUSED': 4}
    (root / RADAR).write_bytes(b'conflict')  # same length, different bytes
    rc, summary, rows = run(tmp_path, 'conflicting', names, [a, b], '--extract-to', root)
    assert rc == 2 and rows[RADAR]['status'] == 'ERROR'
    assert 'SHA-256' in summary['error'] and (root / RADAR).read_bytes() == b'conflict'


def test_archive_members_missing_duplicate_and_early_stop(tmp_path):
    a = write_archive(tmp_path / 'a.tgz', [(RADAR, b'pcd')])
    rc, _, rows = run(tmp_path, 'missing', [LIDAR, RADAR], [a])
    assert rc == 2 and rows[LIDAR]['status'] == 'MISSING'
    rc, summary, _ = run(tmp_path, 'duplicate', [RADAR], [a, a])
    assert rc == 2 and 'Duplicate' in summary['error']
    rc, summary, _ = run(tmp_path, 'early', [RADAR], [a, tmp_path / 'absent'], '--stop-when-found')
    assert rc == 0 and summary['stopped_after_last_requested_member']


@pytest.mark.parametrize(('sensor', 'extension', 'payload'), [
    ('LIDAR_TOP', '.pcd.bin', bytes(20)), ('RADAR_FRONT', '.pcd', b'pcd'),
])
def test_sensor_log_positive_timezone_survives_inventory_and_extract(tmp_path_factory, sensor, extension, payload):
    tmp_path = tmp_path_factory.mktemp('tz')  # Keep official-length basenames within Windows MAX_PATH.
    name = f'samples/{sensor}/n008-2018-08-01-15-16-36+0800__{sensor}__1533107856000000{extension}'
    archive = write_archive(tmp_path / 'log.tgz', [(name, payload)])
    rc, _, rows = run(tmp_path, 'inventory', [name], [archive])
    assert rc == 0 and rows[name]['status'] == 'LISTED'
    root = tmp_path / 'data'
    rc, _, rows = run(tmp_path, 'extract', [name], [archive], '--extract-to', root, '--reserve-gib', '0')
    assert rc == 0 and rows[name]['status'] == 'EXTRACTED' and (root / name).read_bytes() == payload


@pytest.mark.parametrize('bad', ['../escape', 'Q:/' + 'fixture', 'samples/CAM_FRONT/a.jpg',
                                 'samples/LIDAR_TOP/../outside.pcd.bin',
                                 'sweeps/RADAR_FRONT/CON.pcd', 'sweeps/RADAR_FRONT/a\\b.pcd',
                                 'v1.0-trainval/other.json', 'maps/bad.png'])
def test_disallowed_manifest_rejected_before_access(tmp_path, bad):
    root = tmp_path / 'data'
    rc, summary, _ = run(tmp_path, 'bad', [bad], [tmp_path / 'absent'], '--extract-to', root)
    assert rc == 2 and 'disallowed' in summary['error'] and not root.exists()


@pytest.mark.parametrize('member', [(LIDAR, b'truncated'), (RADAR, None), (META, b'')])
def test_invalid_selected_member_is_reported(tmp_path, member):
    a = write_archive(tmp_path / 'a.tgz', [member])
    rc, _, rows = run(tmp_path, 'bad', [LIDAR, RADAR, META], [a], '--extract-to', tmp_path / 'data')
    assert rc == 2 and rows[member[0]]['status'] == 'ERROR'
    assert not (tmp_path / 'data' / member[0]).exists()


def test_partial_run_recovers_complete_files_and_honors_disk_reserve(tmp_path, monkeypatch):
    a = write_archive(tmp_path / 'a.tgz', [(META, b'[]'), (LIDAR, bytes(40))])
    root = tmp_path / 'data'
    original = archive_tool.os.fsync
    calls = []

    def interrupted(fd):
        calls.append(fd)
        if len(calls) == 2:
            raise KeyboardInterrupt()
        original(fd)

    with monkeypatch.context() as ctx:
        ctx.setattr(archive_tool.os, 'fsync', interrupted)
        rc, summary, rows = run(tmp_path, 'interrupt', [META, LIDAR], [a], '--extract-to', root,
                                '--reserve-gib', '0')
    assert rc == 2 and 'KeyboardInterrupt' in summary['error'] and rows[META]['status'] == 'EXTRACTED'
    assert not (root / LIDAR).exists() and not list(root.rglob('.v5partial-*'))
    rc, summary, rows = run(tmp_path, 'reserve', [META, LIDAR], [a], '--extract-to', root,
                            '--reserve-gib', str(2**30))
    assert rc == 2 and 'Insufficient space' in summary['error'] and rows[META]['status'] == 'REUSED'
    assert not (root / LIDAR).exists()
    rc, summary, _ = run(tmp_path, 'continue', [META, LIDAR], [a], '--extract-to', root, '--reserve-gib', '0')
    assert rc == 0 and summary['status_counts'] == {'EXTRACTED': 1, 'REUSED': 1}


def test_existing_directory_redirection_rejected(tmp_path, monkeypatch):
    a = write_archive(tmp_path / 'a.tgz', [(LIDAR, bytes(20))])
    root = tmp_path / 'data'
    root.mkdir()
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    if os.name == 'nt':
        # Directory junctions exercise Windows reparse handling without elevated symlink privileges.
        import _winapi
        try:
            _winapi.CreateJunction(str(elsewhere), str(root / 'samples'))
        except OSError as error:
            if not isinstance(error, PermissionError) and error.winerror not in (1, 50):
                raise
            # exFAT lacks junctions and a sandbox may deny them. Exercise the same NTFS status bit.
            component = root / 'samples'
            component.mkdir(exist_ok=True)
            real_lstat = Path.lstat

            def protected_lstat(path):
                result = real_lstat(path)
                if path == component:
                    return SimpleNamespace(st_mode=result.st_mode, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
                return result

            monkeypatch.setattr(Path, 'lstat', protected_lstat)
    else:
        (root / 'samples').symlink_to(elsewhere, target_is_directory=True)
    rc, summary, _ = run(tmp_path, 'redirect', [LIDAR], [a], '--extract-to', root)
    assert rc == 2 and 'in destination' in summary['error'] and not list(elsewhere.iterdir())


def test_full_scan_rejects_corrupt_gzip_footer(tmp_path):
    a = write_archive(tmp_path / 'a.tgz', [(RADAR, b'pcd')])
    damaged = bytearray(a.read_bytes())
    damaged[-8] ^= 1
    a.write_bytes(damaged)
    rc, summary, _ = run(tmp_path, 'bad_footer', [RADAR], [a])
    assert rc == 2 and 'CRC check failed' in summary['error']
