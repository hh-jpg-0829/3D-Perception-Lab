import io
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import pytest

SCRIPTS = str(Path(__file__).resolve().parents[1] / "scripts")
sys.path.insert(0, SCRIPTS)
try:
    from v34_acquire_test_subset import obtain_scan
finally:
    sys.path.remove(SCRIPTS)


@pytest.mark.parametrize("compression", [ZIP_STORED, ZIP_DEFLATED])
def test_zip_member_local_range_is_decoded_and_checked(compression):
    buffer = io.BytesIO()
    raw = bytes(range(16)) * 20
    with ZipFile(buffer, "w", compression=compression) as archive:
        archive.writestr("dataset/sample.bin", raw)
    with ZipFile(buffer) as archive:
        entry = archive.getinfo("dataset/sample.bin")
        assert obtain_scan(entry, buffer.getvalue()[:archive.start_dir]) == raw


def test_zip_member_rejects_shifted_range_and_wrong_payload():
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr("dataset/a", b"01234567")
    with ZipFile(buffer) as archive:
        info = archive.getinfo("dataset/a")
        member = bytearray(buffer.getvalue()[:archive.start_dir])
        with pytest.raises(ValueError, match="signature"):
            obtain_scan(info, member[1:])
        with pytest.raises(ValueError, match="signature"):
            obtain_scan(info, member[:4])
        member[-1] ^= 1
        with pytest.raises(ValueError, match="CRC"):
            obtain_scan(info, member)
