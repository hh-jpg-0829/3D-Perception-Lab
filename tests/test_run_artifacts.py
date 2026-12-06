"""Source exports and Windows file scanners should not discard experiment results."""
from pathlib import Path
import shutil

import pytest
from perception_lab import run_artifacts


def test_export_has_no_head_even_in_parent_repository(tmp_path):
    (tmp_path / ".git").mkdir()
    project = tmp_path / "source_export"
    project.mkdir()
    assert run_artifacts.git_head(project) is None


def test_unversioned_source_inventory_obeys_project_ignores(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("source snapshot requires the Git executable")
    (tmp_path/".gitignore").write_text("data/\n*.bin\n", encoding="utf8")
    (tmp_path/"script.py").write_text("pass\n", encoding="utf8")
    (tmp_path/"frame.bin").write_bytes(b"example")
    (tmp_path/"data").mkdir()
    (tmp_path/"data"/"secret.txt").touch()
    assert run_artifacts.source_paths(tmp_path, None) == {".gitignore", "script.py"}
    assert not (tmp_path/".git").exists()


def test_transient_windows_file_scanner(tmp_path, monkeypatch):
    staged = tmp_path / "staged"
    destination = tmp_path / "published"
    staged.mkdir()
    (staged / "summary.csv").write_text("rows\n1\n", encoding="utf8")
    original_rename = Path.rename
    calls = []

    def locked_once(path, target):
        calls.append(target)
        if len(calls) == 1:
            error = PermissionError("temporarily locked")
            error.winerror = 5
            raise error
        return original_rename(path, target)

    monkeypatch.setattr(Path, "rename", locked_once)
    monkeypatch.setattr(run_artifacts, "sleep", lambda _: None)
    run_artifacts.publish_directory(staged, destination)
    assert calls == [destination, destination]
    assert (destination / "summary.csv").read_text(encoding="utf8") == "rows\n1\n"
    with pytest.raises(FileExistsError):
        run_artifacts.publish_directory(staged, destination)


def test_non_sharing_error_propagates(tmp_path, monkeypatch):
    def failed(*args):
        raise PermissionError("read-only directory")

    monkeypatch.setattr(Path, "rename", failed)
    with pytest.raises(PermissionError, match="read-only directory"):
        run_artifacts.publish_directory(tmp_path/"staged", tmp_path/"out")


def test_plane_demo_publishes_both_products(tmp_path, monkeypatch):
    import numpy as np
    from scripts import demo_plane_fit

    xx, yy = np.meshgrid(np.arange(5), np.arange(-2, 3))
    xyzi = np.column_stack((xx.ravel(), yy.ravel(), np.full(xx.size, -1.5), np.ones(xx.size)))
    for frame in demo_plane_fit.FRAMES:
        xyzi.astype("<f4").tofile(tmp_path/f"{frame}.bin")
    monkeypatch.setattr(demo_plane_fit, "SCANS", tmp_path)
    destination = tmp_path/"report"
    demo_plane_fit.render(destination)
    assert (destination/"plane_residuals.png").read_bytes().startswith(b"\x89PNG")
    assert len((destination/"planes.csv").read_text(encoding="utf8").splitlines()) == 4
