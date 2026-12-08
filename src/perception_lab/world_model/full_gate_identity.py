"""Bind Full training to the code used to construct and verify its supervision."""
import hashlib
from pathlib import Path


def source_hashes():
    root = Path(__file__).resolve().parents[3]
    paths = [root/"scripts"/name for name in ("gate_v23_full.py","mini_v23_gate.py","v23_full_dataset_audit.py")]
    paths.extend(Path(__file__).with_name(name) for name in
                 ("data.py","full_box_labels.py","full_gate_identity.py","full_training_data.py",
                  "mini_data.py","mini_geometry.py","wm21_observation.py","wm21_observation.cpp"))
    result = {}
    for path in paths:
        with path.open("rb") as source:
            result[path.relative_to(root).as_posix()] = hashlib.file_digest(source,"sha256").hexdigest()
    return result
