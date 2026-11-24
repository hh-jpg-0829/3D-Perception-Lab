"""Synthetic HTTP and ZIP data only; exercise the bounded KITTI subset transfer."""

import io
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from zipfile import ZIP_STORED, ZipFile

import pytest


spec = spec_from_file_location("fetch_kitti_subset", Path(__file__).resolve().parents[1] /
                               "scripts/fetch_kitti_subset.py")
fetch = module_from_spec(spec)
sys.modules[spec.name] = fetch
spec.loader.exec_module(fetch)


class Response(io.BytesIO):
    def __init__(self, data, archive, start, stop, *, status=206, tag=None):
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Range": f"bytes {start}-{stop-1}/{archive.size}",
                        "Content-Length": str(stop-start), "ETag": tag or f'"{archive.etag}"'}


@pytest.fixture
def ledger(tmp_path):
    result = fetch.Ledger(tmp_path)
    try:
        yield result
    finally:
        result.db.close()


def range_from(request):
    value = request.get_header("Range").removeprefix("bytes=")
    start, end = map(int, value.split("-"))
    return start, end+1


def test_partial_body_resumes_at_exact_byte_and_counts_once(monkeypatch, ledger):
    data = b"0123456789abcdef"
    archive = fetch.Archive("scan", "https://example.invalid/file", len(data), "tag", 0)
    calls = []

    def respond(request, timeout):
        start, stop = range_from(request)
        calls.append((start, stop))
        end = min(start+4, stop)
        assert request.get_header("If-match") == '"tag"'
        return Response(data[start:end], archive, start, stop)

    monkeypatch.setattr(fetch, "urlopen", respond)
    assert fetch.get_range(archive, 2, 13, ledger) == data[2:13]
    assert calls == [(2, 13), (6, 13), (10, 13)]
    assert ledger.db.execute("SELECT SUM(size) FROM requests").fetchone()[0] == 11


@pytest.mark.parametrize(("status", "tag"), [(200, '"tag"'), (206, '"changed"')])
def test_rejects_full_body_or_changed_archive_before_read(monkeypatch, ledger, status, tag):
    archive = fetch.Archive("scan", "https://example.invalid/file", 99, "tag", 0)

    class Unreadable(Response):
        def read1(self, size):
            pytest.fail("Invalid HTTP response must not be consumed.")

    monkeypatch.setattr(fetch, "urlopen", lambda request, timeout:
                        Unreadable(b"", archive, 0, 5, status=status, tag=tag))
    with pytest.raises(ValueError, match="Unexpected range"):
        fetch.get_range(archive, 0, 5, ledger)


def test_persistent_budget_rejects_before_request(monkeypatch, ledger):
    monkeypatch.setattr(fetch, "LIMIT", 10)
    ledger.reserve("scan", 10, 6)
    with pytest.raises(RuntimeError, match="2 GiB"):
        ledger.reserve("scan", 16, 5)


def test_selective_member_from_directory_tail_and_safe_reuse(monkeypatch, ledger, tmp_path):
    relative = "sequences/07/velodyne/000327.bin"
    name, data = "dataset/"+relative, b"synthetic point records"
    out = io.BytesIO()
    with ZipFile(out, "w", compression=ZIP_STORED) as z:
        z.writestr("unselected.bin", b"x"*1234)
        z.writestr(name, data)
    blob = out.getvalue()
    start_dir = blob.index(b"PK\x01\x02")
    archive = fetch.Archive("scan", "https://example.invalid/file", len(blob), "id", start_dir)
    scope = {"sequences": {"07": {"scans": [327, 327]}},
             "dataset_layout": {"scan": "sequences/{sequence}/velodyne/{frame:06d}.bin"}}
    cache = tmp_path/"cache"
    root = tmp_path/"data"
    cache.mkdir()
    calls = []

    def respond(request, timeout):
        start, stop = range_from(request)
        calls.append((start, stop))
        return Response(blob[start:stop], archive, start, stop)

    monkeypatch.setattr(fetch, "urlopen", respond)
    fetch.fetch(archive, scope, root, cache, ledger, 1)
    assert (root/relative).read_bytes() == data
    assert not (root/"unselected.bin").exists()
    assert min(start for start, _ in calls) > 1234
    calls.clear()
    fetch.fetch(archive, scope, root, cache, ledger, 1)
    assert calls == []
    (root/relative).write_bytes(b"old data")
    with pytest.raises(ValueError, match="CRC32"):
        fetch.fetch(archive, scope, root, cache, ledger, 1)
    assert (root/relative).read_bytes() == b"old data"
