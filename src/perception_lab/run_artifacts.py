"""Publish experiment outputs and report source identity when it is available."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import sleep


def git_head(root: Path) -> str | None:
    """Return this project's commit, or None for a source export without Git."""
    if not (root / ".git").exists():
        return None  # Do not accidentally record a parent repository's HEAD.
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"], cwd=root,
            capture_output=True, text=True, check=False,
        )
    except FileNotFoundError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def source_paths(root: Path, head: str | None) -> set[str]:
    """Enumerate this checkout or apply its ignore rules to an unversioned export."""
    options = ["ls-files", "--others", "--exclude-standard", "-z"]
    if head:
        listing = subprocess.check_output(["git", *options, "--cached"], cwd=root)
    else:
        # An empty disposable index lets Git interpret all nested .gitignore files
        # without writing anything to the source directory or inheriting a parent repo.
        with TemporaryDirectory() as git_dir:
            subprocess.run(["git", "init", "--quiet", "--bare", git_dir], check=True)
            listing = subprocess.check_output(
                ["git", f"--git-dir={git_dir}", f"--work-tree={root.resolve()}", *options], cwd=root,
            )
    return {name.decode("utf8") for name in listing.split(b"\0") if name}


def publish_directory(staged: Path, destination: Path) -> None:
    """Rename a completed directory, retrying transient Windows sharing errors."""
    for delay in (0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6):
        if delay:
            sleep(delay)
        if destination.exists():
            raise FileExistsError(f"Output already exists: {destination}")
        try:
            staged.rename(destination)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or delay == 1.6:
                raise
