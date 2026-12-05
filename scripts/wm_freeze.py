"""Checksums for the cached-BEV training and scoring protocol."""
import hashlib
import json
from pathlib import Path


# Local modules imported by the cached-BEV scorer, including package initializers.
SCORING_SOURCES = (
    "scripts/wm_evaluate.py", "scripts/wm_train.py", "scripts/wm_freeze.py",
    "src/perception_lab/__init__.py", "src/perception_lab/world_model/__init__.py",
    "src/perception_lab/world_model/models.py",
)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical_sha256(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf8")).hexdigest()


def source_manifest(root, relative_files):
    return {name: digest(root / name) for name in relative_files}


def verify_sources(root, manifest, relative_files):
    expected = set(relative_files)
    if set(manifest) != expected:
        raise ValueError("Scoring source inventory differs from the required preregistration.")
    for name in sorted(expected):
        if digest(root / name) != manifest[name]:
            raise ValueError(f"Scoring source changed after preregistration: {name}")
