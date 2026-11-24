"""用临时合成片段验证 v2 数据库存盘点。"""

import csv
import json
from pathlib import Path
from runpy import run_path

import numpy as np
from PIL import Image
import pytest


audit = run_path(str(Path(__file__).resolve().parents[1] / "scripts/audit_v2_subset.py"))["audit"]
LAYOUT = {"scan": "sequences/{sequence}/velodyne/{frame:06d}.bin",
          "labels": "sequences/{sequence}/labels/{frame:06d}.label",
          "image_2": "sequences/{sequence}/image_2/{frame:06d}.png",
          "poses": "poses/{sequence}.txt", "calib": "sequences/{sequence}/calib.txt"}
IDENTITY = "1 0 0 0 0 1 0 0 0 0 1 0"


@pytest.fixture()
def inputs(tmp_path):
    data, scope, output = tmp_path / "synthetic", tmp_path / "scope.json", tmp_path / "inventory"
    data.mkdir()
    scope.write_text(json.dumps(dict(sequences={"07": {"scans": [2, 4], "image_2": [2, 2]}},
                                     dataset_layout=LAYOUT)), encoding="utf-8")
    paths = {kind: data / template.format(sequence="07", frame=2) for kind, template in LAYOUT.items()}
    for path in paths.values():
        path.parent.mkdir(exist_ok=True, parents=True)
    np.array([[0, 0, 0, 0.5], [2, 0, 0, 0]], dtype="<f4").tofile(paths["scan"])
    np.array([40, 44], dtype="<u4").tofile(paths["labels"])
    Image.new("RGB", (3, 2), "blue").save(paths["image_2"])
    paths["poses"].write_text((IDENTITY + "\n") * 5, encoding="ascii")
    paths["calib"].write_text(f"P2: {IDENTITY}\nTr: {IDENTITY}\n", encoding="ascii")
    return data, scope, output, paths


def test_inventory_counts_inclusive_windows_and_original_scan_rows(inputs):
    data, scope, output, paths = inputs
    np.array([0], dtype="<u4").tofile(paths["labels"].with_name("000003.label"))
    summary = audit(data, scope, output)
    assert summary == json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["expected_members"] == 9
    assert summary["member_status"] == {"valid": 5, "missing": 3, "unpaired": 1}
    assert summary["sequences"]["07"] == dict(planned_scans=3, valid_scans=1,
                                              aligned_scan_label_pairs=1, planned_images=1,
                                              matched_scan_image_calib=1, longest_contiguous_scans=1,
                                              calib_status="valid", poses_status="valid")
    with (output / "members.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 9
    valid_label = next(r for r in rows if r["kind"] == "labels" and r["frame"] == "000002")
    assert valid_label["status"] == "valid" and valid_label["records"] == "2"
    assert len(valid_label["sha256"]) == 64


@pytest.mark.parametrize(("kind", "bad"), [
    ("labels", np.array([40], dtype="<u4").tobytes()),
    ("labels", b"abc"),
    ("scan", b"too short"),
    ("scan", np.array([[0, 1, np.nan, 1]], dtype="<f4").tobytes()),
    ("poses", (IDENTITY + "\n").encode("ascii") * 3),
    ("poses", b"# corrupt\n"),
    ("poses", ("1e308 0 0 0 0 1 0 0 0 0 1 0\n" * 5).encode("ascii")),
    ("calib", b"P2: 1 2\n"),
    ("image_2", b"Invalid PNG"),
])
def test_detects_malformed_and_incomplete_files(inputs, kind, bad):
    data, scope, output, paths = inputs
    paths[kind].write_bytes(bad)
    summary = audit(data, scope, output)
    assert summary["files_by_kind"][kind]["invalid"] == 1
    seq = summary["sequences"]["07"]
    if kind in ("scan", "labels"):
        assert seq["aligned_scan_label_pairs"] == 0
    if kind in ("scan", "calib", "image_2"):
        assert seq["matched_scan_image_calib"] == 0
    if kind == "scan":
        assert summary["files_by_kind"]["labels"]["unpaired"] == 1


def test_keeps_existing_outputs_and_rejects_unavailable_root(inputs):
    data, scope, output, _ = inputs
    with pytest.raises(ValueError, match="root is not available"):
        audit(data / "not_mounted", scope, output)
    assert not output.exists()
    audit(data, scope, output)
    original = (output / "summary.json").read_bytes()
    with pytest.raises(FileExistsError):
        audit(data, scope, output)
    assert (output / "summary.json").read_bytes() == original
