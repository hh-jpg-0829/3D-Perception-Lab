import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from v23_full_perf_camera_cache import build_cache, camera_path


TOKEN = "a" * 32


def make_source(tmp_path):
    source = tmp_path / "raw" / "samples" / "CAM_FRONT" / "camera.jpg"
    source.parent.mkdir(parents=True)
    color = np.arange(19 * 23 * 3, dtype=np.uint8).reshape(19, 23, 3)
    Image.fromarray(color).save(source)
    row = dict(filename="samples/CAM_FRONT/camera.jpg", channel="CAM_FRONT",
               timestamp=123, calibrated_sensor_token="camera", width=23, height=19,
               bytes=source.stat().st_size)
    return SimpleNamespace(root=tmp_path / "raw", sensors={TOKEN: row}), source


def test_resized_cache_keeps_decoded_rgb_and_source_proof(tmp_path):
    data, source = make_source(tmp_path)
    cache = tmp_path / "cache"
    proof, _ = build_cache(data, [TOKEN], cache, (224, 400), 1024 ** 2)
    with Image.open(source) as image:
        expected = np.asarray(image.convert("RGB").resize((400, 224), Image.Resampling.BILINEAR))
    np.testing.assert_array_equal(np.load(cache / (TOKEN + ".npy"), allow_pickle=False), expected.transpose(2, 0, 1))
    assert proof[TOKEN]["raw_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert proof[TOKEN]["cache_sha256"] == hashlib.sha256((cache / (TOKEN + ".npy")).read_bytes()).hexdigest()
    assert proof[TOKEN]["cache_bytes"] == 268928


def test_capacity_budget_and_manifest_path_are_explicit(tmp_path):
    data, _ = make_source(tmp_path)
    with pytest.raises(ValueError, match="capacity"):
        build_cache(data, [TOKEN], tmp_path / "too_small", (224, 400), 1)
    assert not (tmp_path / "too_small").exists()
    data.sensors[TOKEN]["filename"] = "../some_other_record.jpg"
    with pytest.raises(ValueError, match="identity"):
        camera_path(data, TOKEN)
