from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from v4_final_integrity import verify_archive
from v4_recovery_by_distance import range_bins


def test_range_is_horizontal_with_boundary_in_upper_band():
    points = np.array([[0, 0, 100], [19, 0, 100], [12, 16, 0], [-40, 0, 75]], dtype=np.float32)
    np.testing.assert_array_equal(range_bins(points), [0, 0, 1, 2])


def test_archive_rejects_valid_zip_with_wrong_member_hash(tmp_path):
    path = tmp_path / "example.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("scan.txt", "different input")
    with pytest.raises(ValueError, match="scan.txt"):
        verify_archive(path, {"scan.txt": "0" * 64})
