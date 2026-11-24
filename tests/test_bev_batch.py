"""用临时模拟 Velodyne 文件测试实际批量入口。"""

import csv
from os import environ
from pathlib import Path
from subprocess import run
from sys import executable

import numpy as np
import pytest
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parents[1]


def run_cli(tmp_path, script, *options):
    environment = environ.copy()
    environment["PYTHONPATH"] = str(PROJECT_DIR / "src")
    environment["MPLCONFIGDIR"] = str(tmp_path / "mplconfig")
    return run(
        [executable, "-B", str(PROJECT_DIR / "scripts" / script), *map(str, options)],
        cwd=PROJECT_DIR,
        env=environment,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=60,
    )


def run_batch(tmp_path, input_dir, output_dir, *options):
    return run_cli(tmp_path, "demo_bev_batch.py", "--kitti-dir", input_dir, "--output-dir", output_dir, *options)


def read_summary(output_dir):
    with (output_dir / "summary.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_batch_renders_sorted_frames_and_uses_shared_scales(tmp_path):
    input_dir = tmp_path / "simulated"
    input_dir.mkdir()
    np.array([[-9.5, -11.875, 0, 0.25], [-9.875, -11.875, 0.5, 2]], dtype="<f4").tofile(
        input_dir / "000001.bin"
    )
    np.array([[-9.875, -11.875, -1, 0], [-9.875, -11.875, 0.5, 0.5],
              [35, -11.875, 0, 1]], dtype="<f4").tofile(input_dir / "000000.bin")
    output_dir = tmp_path / "output"

    result = run_batch(tmp_path, input_dir, output_dir, "--source", "simulated")

    assert result.returncode == 0, result.stderr
    assert "Intensity color range: 0 to 2; point count color range: 1 to 2" in result.stdout
    records = read_summary(output_dir)
    assert [(record["frame"], record["mapped_points"], record["occupied_cells"],
             record["max_points_per_cell"]) for record in records] == [
        ("000000.bin", "2", "1", "2"), ("000001.bin", "2", "2", "1"),
    ]
    for record in records:
        assert (record["rows"], record["columns"]) == ("96", "180")
        with Image.open(output_dir / record["figure"]) as image:
            assert image.format == "PNG"
            assert record["source"] == f"Simulated | {record['frame']}"
            assert record["source"] in image.info["Title"]
            image.verify()


def test_batch_renders_frame_when_all_points_are_outside_roi(tmp_path):
    input_dir = tmp_path / "simulated"
    input_dir.mkdir()
    np.array([[50, 0, 0, 0.5]], dtype="<f4").tofile(input_dir / "000000.bin")
    output_dir = tmp_path / "output"

    result = run_batch(tmp_path, input_dir, output_dir)

    assert result.returncode == 0, result.stderr
    record, = read_summary(output_dir)
    assert (record["mapped_points"], record["occupied_cells"], record["max_points_per_cell"]) == ("0", "0", "0")
    assert record["source"] == "Local XYZI | 000000.bin"
    assert (output_dir / record["figure"]).is_file()


@pytest.mark.parametrize("script", ["demo_bev_mapping.py", "demo_bev_layers.py"])
def test_single_frame_figures_preserve_declared_simulated_source(tmp_path, script):
    scan = tmp_path / "000000.bin"
    np.array([[0, 0, 0, 0.5]], dtype="<f4").tofile(scan)
    output = tmp_path / "simulated.png"

    result = run_cli(tmp_path, script, "--kitti-bin", scan, "--output", output, "--source", "simulated")

    assert result.returncode == 0, result.stderr
    assert "Simulated | 000000.bin" in result.stdout
    with Image.open(output) as image:
        assert "Simulated | 000000.bin" in image.info["Title"]
        assert "KITTI" not in image.info["Title"]


def test_batch_rejects_no_frames_without_creating_output(tmp_path):
    input_dir = tmp_path / "simulated"
    input_dir.mkdir()
    output_dir = tmp_path / "output"

    result = run_batch(tmp_path, input_dir, output_dir)

    assert result.returncode != 0
    assert "No .bin frames" in result.stderr
    assert not output_dir.exists()


def test_batch_rejects_corrupt_input_without_partial_output(tmp_path):
    input_dir = tmp_path / "simulated"
    input_dir.mkdir()
    np.array([[0, 0, 0, 0]], dtype="<f4").tofile(input_dir / "000000.bin")
    (input_dir / "000001.bin").write_bytes(b"\x00")
    output_dir = tmp_path / "output"

    result = run_batch(tmp_path, input_dir, output_dir)

    assert result.returncode != 0
    assert "invalid file length" in result.stderr
    assert not output_dir.exists()


def test_batch_preserves_existing_outputs(tmp_path):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    existing = output_dir / "existing.txt"
    existing.write_text("preserve", encoding="utf-8")

    result = run_batch(tmp_path, tmp_path, output_dir)

    assert result.returncode != 0
    assert "Output directory already exists" in result.stderr
    assert existing.read_text(encoding="utf-8") == "preserve"
