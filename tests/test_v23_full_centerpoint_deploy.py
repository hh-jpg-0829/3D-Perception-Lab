"""Offline deployment protocol tests. No nuScenes files, GPU or TensorRT required."""
import csv
import sys
from types import SimpleNamespace

import pytest
from scripts import v23_full_centerpoint_deploy as d


def formal():
    return dict(methods=sorted(d.METHODS), budgets=[512, 1024], smoke_frames=0,
                seed=20261205, format=d.cp.FORMAT, input_manifest="frozen manifest",
                detector_input="visible original current scan + registered recovered donors; all dt=0",
                environment=dict(commit=d.cp.PCDET_COMMIT, weights=d.cp.frozen.PILLAR_WEIGHT_SHA256,
                                 config=d.cp.frozen.PILLAR_CONFIG_SHA256, base_config=d.cp.frozen.BASE_CONFIG_SHA256))


@pytest.mark.parametrize("key,value", [
    ("methods", ["Clean", "Corrupt", "Static", "Normal", "Shuffle"]),
    ("methods", ["static"] * 11), ("budgets", [1024]), ("smoke_frames", 100), ("seed", 9)
])
def test_full_gate_rejects_old_protocol_subsets_and_modified_settings(key, value):
    args = formal()
    d.require_full(args)
    with pytest.raises(ValueError):
        d.require_full(dict(args, **{key: value}))


def test_native_hybrid_protocol_may_differ_only_in_registered_backend_identity(monkeypatch):
    monkeypatch.setattr(d, "deployment_sources", lambda: {"runner": "fixed"})
    ref = formal()
    identity = dict(backend=d.dense.TRT16, sources=d.deployment_sources(), reference=d.cp.digest(ref),
                    build="a"*64, engine="b"*64, export="c"*64)
    candidate = dict(ref, environment=dict(ref["environment"], deployment=identity))
    d.paired_protocol(ref, candidate)
    for changed in (dict(candidate, input_manifest="other"), dict(candidate, format="ten sweeps"),
                    dict(candidate, environment=dict(candidate["environment"], weights="other"))):
        with pytest.raises(ValueError, match="lineage"):
            d.paired_protocol(ref, changed)


def test_hybrid_uses_frozen_pillar_encoder_and_native_decoder_with_all_36_head_tensors():
    events = []
    class Tensor:
        def contiguous(self):
            events.append("contiguous")
            return self
    bev = Tensor()
    def vfe(batch):
        assert batch["batch_size"] == 1
        events.append("vfe")
        return batch | {"pillar_features": "native"}
    def scatter(batch):
        assert batch["pillar_features"] == "native"
        events.append("scatter")
        return batch | {"spatial_features": bev}
    def run(value):
        assert value is bev
        events.append("engine")
        return d.dense.NAMES
    def decode(batch_size, heads):
        assert batch_size == 1 and len(heads) == 6
        assert d.dense.pack_heads(heads) == d.dense.NAMES
        events.append("native decode")
        return ["decoded"]
    model = SimpleNamespace(vfe=vfe, map_to_bev_module=scatter,
                            dense_head=SimpleNamespace(generate_predicted_boxes=decode))
    assert d.HybridDetector(model, run)({"batch_size": 1}) == (["decoded"], {})
    assert events == ["vfe", "scatter", "contiguous", "engine", "native decode"]
    with pytest.raises(ValueError, match="Incomplete raw head"):
        d.HybridDetector(model, lambda _: [1])({"batch_size": 1})


def test_full_inference_requires_every_smoke_arm_same_engine_and_same_official_frames(tmp_path):
    ref = formal()
    tokens = [f"s-{i}" for i in range(100)]
    identity = {"engine": "fp16"}
    smoke = dict(ref, smoke_frames=100, environment=dict(ref["environment"], deployment=identity))
    d.cp.save_new(tmp_path / "inference_protocol.json", smoke)
    for method in ref["methods"]:
        for budget in ref["budgets"]:
            out = tmp_path / f"{method}__{budget}"
            d.cp.save_new(out / "predictions.json", dict(meta=d.cp.modalities(method), results=dict.fromkeys(tokens, [])))
            (out / "frames.csv").write_text("signed", encoding="utf8")
            d.cp.save_new(out / "inference_receipt.json", dict(method=method, budget=budget, frames=100,
                protocol=d.cp.digest(smoke), status={"ok":98, "fallback_visible_only":2},
                prediction_sha256=d.sha(out / "predictions.json"), frames_sha256=d.sha(out / "frames.csv")))
    d.check_smoke(tmp_path, ref, identity, tokens)
    with pytest.raises(ValueError, match="different engine"):
        d.check_smoke(tmp_path, ref, {"engine":"fp32"}, tokens)
    with pytest.raises(ValueError, match="Invalid 100-frame"):
        d.check_smoke(tmp_path, ref, identity, tokens[::-1])
    (tmp_path / "static__1024/frames.csv").write_text("changed", encoding="utf8")
    with pytest.raises(ValueError, match="Invalid 100-frame"):
        d.check_smoke(tmp_path, ref, identity, tokens)


def test_backend_deltas_report_all_arms_signed_percentage_points_and_errors():
    ref = [dict(method=m, budget=b, frames=6019, scenes=150, official={"mAP":0.5, "NDS":0.6},
                dynamic={"mean_ap":0.12}, status={"inference_error":1}, detector_ms={"median":30, "p95":40})
           for m in d.METHODS for b in (512,1024)]
    other = [dict(r, official={"mAP":0.499, "NDS":0.60}, dynamic={"mean_ap":None}) for r in ref]
    table = d.paired_scores(ref, other[::-1])
    assert len(table) == 22
    assert all(r["mAP_delta_pp"] == pytest.approx(-0.1) and r["NDS_delta_pp"] == 0 for r in table)
    assert all(r["dynamic_AP_delta_pp"] is None and r["hybrid_errors"] == 1 for r in table)
    for invalid in (other[:-1], other+[other[0]], [dict(other[0], scenes=149), *other[1:]],
                    [dict(other[0], official={"mAP":float("nan"), "NDS":0.6}), *other[1:]]):
        with pytest.raises(ValueError):
            d.paired_scores(ref, invalid)


def test_source_ledger_preserves_fallback_source_hash_and_detects_tampering(tmp_path):
    p = formal()
    root = tmp_path / "static__512"
    root.mkdir()
    path = root / "frames.csv"
    with path.open("x", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["scene", "sample_token", "source_sha256", "points", "source_status"])
        for index in range(6019):
            writer.writerow([f"scene-{index % 150}", f"token{index}", f"{index:064x}", 12, "fallback_visible_only"])
    manifest = dict(protocol=d.cp.digest(p), method="static", budget=512, scenes=150, frames=6019,
                    frames_sha256=d.sha(path))
    d.cp.save_new(root / "inference_receipt.json", manifest)
    rows = d.checked_ledger(tmp_path, "static", 512, p)
    assert len(rows) == 6019 and rows[0][-1] == "fallback_visible_only"
    with path.open("a", encoding="utf8") as f:
        f.write("extra")
    with pytest.raises(ValueError, match="Changed"):
        d.checked_ledger(tmp_path, "static", 512, p)


def test_no_write_to_formal_directory_or_existing_destination(tmp_path):
    args = ["score", "--reference", str(tmp_path/"formal"), "--root", str(tmp_path/"data"),
            "--candidate", str(tmp_path/"hybrid")]
    with pytest.raises(SystemExit):
        d.main(args + ["--output", str(tmp_path/"formal"/"new")])
    previous = tmp_path / "previous"
    previous.mkdir()
    with pytest.raises(FileExistsError):
        d.main(args + ["--output", str(previous)])
    assert list(previous.iterdir()) == []


def test_engine_registration_checks_graph_device_precision_and_output_order(tmp_path, monkeypatch):
    reference = formal()
    export = tmp_path / "export"
    engine = tmp_path / "engine"
    export.mkdir()
    engine.mkdir()
    graph = export / "centerpoint_dense.onnx"
    graph.write_bytes(b"synthetic graph")
    device = {"sm":[12,0], "gpu":"synthetic"}
    monkeypatch.setattr(d.dense, "hardware", lambda: device)
    manifest = dict(reference=d.cp.digest(reference), sources=d.deployment_sources(), graph=d.sha(graph),
                    input_shape=list(d.dense.SHAPE), output_names=d.dense.NAMES,
                    output_shapes=[[1,2]]*len(d.dense.NAMES), hardware=device)
    d.cp.save_new(export / "export.json", manifest)
    plan = engine / "dense.plan"
    plan.write_bytes(b"synthetic engine")
    sidecar = engine / "dense.plan.json"
    d.cp.save_new(sidecar, dict(onnx_sha256=manifest["graph"], precision="fp16", engine_sha256=d.sha(plan)))
    d.cp.save_new(engine / "build.json", dict(export=d.sha(export/"export.json"),
        graph=manifest["graph"], engine=d.sha(plan), precision="fp16", plan_receipt=d.sha(sidecar), hardware=device))
    class Tensor:
        dtype = "float32"
        shape = (1,2)
        def contiguous(self):
            return self
    values = {key:Tensor() for key in reversed(d.dense.NAMES)}
    def load(path, *, backend, input_names, output_names, device):
        assert path == plan and backend == "tensorrt" and device == "cuda"
        assert input_names == ["spatial_features"] and tuple(output_names) == d.dense.NAMES
        return lambda data: values
    monkeypatch.setitem(sys.modules, "v24_wm_engine", SimpleNamespace(load_backend=load, plan_receipt=lambda _: sidecar))
    args = SimpleNamespace(export_dir=export, engine_dir=engine, backend="trt_fp16")
    run, receipt = d.runtime(args, None, reference)
    assert run(Tensor()) == tuple(values[n] for n in d.dense.NAMES)
    assert receipt["engine"] == d.sha(plan)
    values[d.dense.NAMES[1]].shape = (1,3)
    with pytest.raises(ValueError, match="shape/dtype"):
        run(Tensor())
    args.backend = "trt_fp32"
    with pytest.raises(ValueError, match="precision"):
        d.runtime(args, None, reference)
    args.backend = "trt_fp16"
    plan.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Engine"):
        d.runtime(args, None, reference)
