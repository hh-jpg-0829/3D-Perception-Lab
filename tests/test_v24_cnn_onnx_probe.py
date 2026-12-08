"""Offline synthetic checks for the fixed forecast export protocol."""
from importlib import util
from pathlib import Path

import numpy as np
import pytest


script = Path(__file__).resolve().parents[1] / "scripts/v24_cnn_onnx_probe.py"
spec = util.spec_from_file_location("cnn_export", script)
probe = util.module_from_spec(spec)
spec.loader.exec_module(probe)


def test_reference_source_matches_registered_checkpoint_proof():
    source = (script.parents[1] / "src/perception_lab/world_model/mini_model.py").read_bytes()
    lf = source.replace(b"\r\n", b"\n")
    variants = (lf, lf.replace(b"\n", b"\r\n"))
    assert {probe.hashlib.sha256(form).hexdigest() for form in variants} == probe.MODEL_SOURCE_SHA256


def test_fixed_inputs_and_validation(tmp_path):
    path = tmp_path / "fixture.npy"
    np.save(path, np.ones(probe.SHAPE[1:], np.float32))
    cases = probe.inputs([path])
    assert cases["provided_000"].shape == probe.SHAPE
    assert len(np.flatnonzero(cases["synthetic_sparse"])) == 1024
    assert not cases["synthetic_zero"].any()
    assert probe.tensor_sha(cases["synthetic_dense"]) == probe.tensor_sha(probe.inputs([])["synthetic_dense"])
    np.save(path, np.zeros((1, 5, 160, 160), np.float32))
    with pytest.raises(ValueError, match="finite float32"):
        probe.inputs([path])


def test_logits_zero_is_the_occupied_decision_boundary():
    base = np.array([0.0, 1., -.01], dtype=np.float32)
    shifted = base.copy()
    shifted[0] = -1e-8
    pred = [shifted] + [base]*4
    rows = probe.compare(pred, [base]*5, "test", "sample", 1e-4, 1e-4, .001)
    assert rows[0]["occ_flip_fraction"] == pytest.approx(1/3)
    assert not rows[0]["passed"]
    assert all(r["passed"] for r in rows[1:])
    with pytest.raises(ValueError, match="head count"):
        probe.compare(pred[:-1], [base]*5, "test", "sample", 1e-4, 1e-4, .001)
