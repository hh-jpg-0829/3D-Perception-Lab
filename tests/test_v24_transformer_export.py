"""Offline regression tests for frozen T1/T2/T3 graph signatures and masks."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import v24_transformer_export as export


@pytest.fixture(scope="module", autouse=True)
def thread_count():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("times", [[-.3, -.1, .1, 0.], [-.3, -.2, -.2, 0.],
                                  [-.3, -.2, -.1, -.01], [float("nan"), -.2, -.1, 0.]])
def test_invalid_time_rejected_outside_trace(times):
    batch = export.fixture("T1", "empty")
    batch["seconds_from_anchor"] = torch.tensor([times])
    with pytest.raises(ValueError, match="timestamp|Nonfinite"):
        export.validate_inputs("T1", batch)


@pytest.mark.parametrize("issue", ["future_key", "missing", "wrong_shape", "wrong_mask_type", "nonfinite"])
def test_invalid_modality_contract_rejected(issue):
    batch = export.fixture("T3", "empty")
    if issue == "future_key":
        batch["future_truth"] = torch.tensor(1)
    elif issue == "missing":
        del batch["motion_valid"]
    elif issue == "wrong_shape":
        batch["radar"] = batch["radar"][:, :-1]
    elif issue == "wrong_mask_type":
        batch["camera_valid"] = batch["camera_valid"].to(torch.float32)
    else:
        batch["anchor_from_camera"][0, 0, 0, 0] = float("inf")
    with pytest.raises(ValueError):
        export.validate_inputs("T3", batch)


def test_identity_bound_to_frozen_group_options_weights_and_source(tmp_path):
    weights, receipt = tmp_path / "best.pt", tmp_path / "freeze.json"
    weights.write_bytes(b"synthetic checkpoint receipt")
    options = {"spatial": True, "temporal": False}
    proof = {"candidates": {"T2": {"9": export.sha(weights)}}, "threshold": .5,
             "inference_sources_sha256": export.source_hashes(),
             "checkpoint_proof": {"T2/9": {"model_options": options}}}
    receipt.write_text(json.dumps(proof), encoding="utf8")
    assert export.frozen_identity("T2", weights, receipt, 9)[0] == options
    for field, value in (("candidates", {}), ("threshold", .51), ("inference_sources_sha256", {})):
        receipt.write_text(json.dumps(dict(proof, **{field:value})), encoding="utf8")
        with pytest.raises(ValueError):
            export.frozen_identity("T2", weights, receipt, 9)


@pytest.mark.parametrize("group", export.GROUPS)
@pytest.mark.parametrize("task", ["future", "posterior"])
def test_real_onnx_cpu_against_original_graph(group, task, tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    torch.manual_seed(33)
    model = export.FullTransformer(group).eval()
    if group == "T3":
        # Exercise a learned displacement distinct from the measured prior, with
        # colliding destinations, clipping and a dynamically empty support.
        with torch.no_grad():
            model.flow_residual.bias.copy_(torch.tensor([.4, -.12]))
    wrapper = export.FixedTransformer(model, task).eval()
    path = tmp_path / "model.onnx"
    export.export_graph(wrapper, export.fixture(group, "observed"), path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    for kind in ("observed", "masked", "empty"):
        data = export.fixture(group, kind)
        with torch.inference_mode():
            original = model(data, task=task, intervention="clean")
        observed = session.run(list(export.HEADS), {k:v.numpy() for k,v in data.items()})
        for name, output in zip(export.HEADS, observed, strict=True):
            np.testing.assert_allclose(output, original[name].numpy(), atol=1e-4, rtol=1e-4)
        if group != "T1":
            assert bool(np.any(observed[3] > 0)) == (kind == "observed")
            assert bool(np.any(observed[4] > 0)) == (kind == "observed")
