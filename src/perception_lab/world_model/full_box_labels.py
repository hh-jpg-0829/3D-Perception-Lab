"""Split-local keyframe boxes for supervision. Workers query a read-only SQLite index."""
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace

import numpy as np

from .mini_data import MiniData


def box_index_path(cache_root, audit, scenes):
    tables = audit["metadata_tables"]
    key = ["keyframe-boxes-v1", sorted(scenes),
           *[tables[name]["sha256"] for name in ("sample", "scene", "sample_annotation")]]
    digest = hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).hexdigest()
    return Path(cache_root) / "keyframe_labels" / (digest + ".sqlite")


def build_box_index(path, meta, scene_names):
    """Preserve double-precision global geometry and frozen annotation velocity semantics."""
    def table(name):
        return json.loads((meta / (name + ".json")).read_bytes())

    scene_tokens = {r["token"] for r in table("scene") if r["name"] in scene_names}
    if len(scene_tokens) != len(scene_names):
        raise ValueError("Unknown or duplicate split scene")
    samples = {r["token"]: r for r in table("sample") if r["scene_token"] in scene_tokens}
    instance = SimpleNamespace(samples=samples)
    annotations = {r["token"]: r for r in table("sample_annotation") if r["sample_token"] in samples}
    grouped = {key: [] for key in samples}
    for record in annotations.values():
        speed = MiniData._speed(instance, record, annotations)
        grouped[record["sample_token"]].append([*record["translation"], *record["rotation"], *record["size"], speed])
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        connection = sqlite3.connect(temporary)
        try:
            with connection:
                connection.execute("CREATE TABLE boxes (sample TEXT PRIMARY KEY, payload BLOB NOT NULL)")
                connection.executemany("INSERT INTO boxes VALUES (?, ?)",
                                       ((k, np.asarray(v, dtype="<f8").tobytes()) for k, v in grouped.items()))
        finally:
            connection.close()
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_boxes(connection, sample):
    found = connection.execute("SELECT payload FROM boxes WHERE sample=?", (sample,)).fetchone()
    if found is None:
        raise ValueError("Sample does not belong to the requested supervision split")
    return np.frombuffer(found[0], dtype="<f8").reshape(-1, 11)
