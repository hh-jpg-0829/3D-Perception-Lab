"""Synthetic checks for frozen cohort statistics, transfer limits and ZIP member selection."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import zlib

import pytest

@pytest.fixture
def fetch(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import v35_object_fetch
    return v35_object_fetch


def test_training_seeds_are_equal_weight_after_averaging_observations():
    from scripts.v35_unified_tables import average_seeds
    rows = [dict(train_seed=1, recall=0.0), dict(train_seed=1, recall=1.0),
            dict(train_seed=2, recall=1.0), dict(train_seed=3, recall="")]
    value, sd, count = average_seeds(rows, "recall")
    assert value == 0.75 and sd == pytest.approx(2**-1.5) and count == 2
    assert average_seeds([dict(train_seed=1, recall="")], "recall") == ("", "", 0)


def test_transfer_ceiling_survives_reopen_and_unconfirmed_request(tmp_path, monkeypatch, fetch):
    monkeypatch.setattr(fetch, "CAP", 10)
    db = tmp_path / "cap.sqlite3"
    first = fetch.Transfers(db, 1)
    first.reserve("scan", 0, 6)
    first.db.close()
    second = fetch.Transfers(db, 0)
    try:
        with pytest.raises(RuntimeError, match="cap"):
            second.reserve("scan", 6, 4)
        req = second.reserve("scan", 6, 3)
        second.finish(req, 1)
        second.reserve("scan", 7, 2)
        assert second.used == 10
    finally:
        second.db.close()


def test_only_adjacent_authorized_members_can_share_an_http_request(monkeypatch, fetch):
    buf = BytesIO()
    names = [f"training/test/{i:06}.bin" for i in range(4)]
    with ZipFile(buf, "w") as z:
        for name in names:
            z.writestr(name, b"data")
    data = buf.getvalue()
    archive = ZipFile(BytesIO(data))
    starts = [entry.header_offset for entry in archive.infolist()]
    receipt = dict(central_offset=archive.start_dir, metadata_received_bytes=42,
                   directory_sha256="test", etag="locked")
    monkeypatch.setattr(fetch, "central_directory", lambda url: (archive, receipt))
    rows = [dict(member=names[i], kind="test", id=f"{i:06}") for i in (0, 2, 3)]
    jobs, meta = fetch.make_jobs(rows, {"test":dict(receipt, url="synthetic")})
    assert meta == 42 and len(jobs) == 2
    assert jobs[0][1][0][:2] == (starts[0], starts[1])
    assert [r[2]["id"] for r in jobs[1][1]] == ["000002", "000003"]


def test_valid_rejects_misaligned_scan_even_with_correct_crc(fetch):
    blob = b"wrong"
    info = dict(kind="velodyne", id="000001", member="test", unpacked_bytes=len(blob),
                expected_crc32=f"{zlib.crc32(blob):08x}")
    with pytest.raises(ValueError, match="scan"):
        fetch.valid(blob, info)
