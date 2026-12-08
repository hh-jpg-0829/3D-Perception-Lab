"""Deploy the frozen Full recovery detector. All stages write into fresh directories.

export -> build -> infer (smoke and full in separate processes) -> score.
benchmark measures native and hybrid batch-one latency in separate invocations.
"""
import argparse
import csv
from pathlib import Path
import re
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import benchmark_tensorrt_v5 as dense
import v23_full_centerpoint as cp

WEIGHT_SEED = 20261204
METHODS = {"static", "gated", "shuffle", "static_matched", "gated_matched", "shuffle_matched"} | {
    f"{group}_seed_{WEIGHT_SEED}" for group in ("M1", "M7", "T1", "T2", "T3")
}
sha = cp.frozen.sha256


def require_full(protocol):
    if (len(protocol["methods"]) != 11 or set(protocol["methods"]) != METHODS
            or protocol["budgets"] != [512, 1024] or protocol["smoke_frames"] != 0
            or protocol["format"] != cp.FORMAT or protocol["seed"] != 20261205
            or protocol["detector_input"] != "visible original current scan + registered recovered donors; all dt=0"):
        raise ValueError("Expected the frozen 11 methods, both budgets and full inference roster")
    env = protocol["environment"]
    if (env["weights"], env["config"], env["base_config"], env["commit"]) != (
        cp.frozen.PILLAR_WEIGHT_SHA256, cp.frozen.PILLAR_CONFIG_SHA256,
        cp.frozen.BASE_CONFIG_SHA256, cp.PCDET_COMMIT
    ):
        raise ValueError("Frozen CenterPoint source, weights or config differs")


def reference_protocol(args):
    protocol = cp.load(args.reference / "full" / "inference_protocol.json")
    require_full(protocol)
    sources = [Path(cp.__file__), REPO / "src/perception_lab/world_model/full_detector_input.py",
               *(REPO / "scripts" / n for n in ("v5_paired_detector.py", "v5_fullval_clean.py", "v5_centerpoint_smoke.py"))]
    if (protocol["code"] != {p.name: sha(p) for p in sources}
            or protocol["input_manifest"] != sha(args.recovery / "detector_inputs.csv")
            or protocol["recovery_protocol"] != sha(args.recovery / "protocol.json")):
        raise ValueError("Formal input ledger, recovery settings or renderer source differs")
    spec = cp.load(args.recovery / "protocol.json")
    if (spec["methods"] != protocol["methods"] or spec["budgets"] != protocol["budgets"]
            or spec["scene"] is not None or spec["split"] != "val"
            or spec["evaluated_frames"] != 6019 or spec["full_roster_frames"] != 6019):
        raise ValueError("Expected official Full recovery validation inputs")
    return protocol


def deployment_sources():
    files = (Path(__file__), Path(dense.__file__), REPO / "scripts/v24_wm_engine.py")
    return {p.name: sha(p) for p in files}


def context(args, protocol):
    torch = cp.deterministic_torch()
    from nuscenes.utils.splits import val
    index = cp.FullIndex(args.root, args.root / cp.frozen.VERSION, val)
    net, data, labels, env = cp.setup(args, index, torch)
    if env != protocol["environment"]:
        raise ValueError("Current GPU, model state, libraries or extensions differ from the formal run")
    return torch, index, net, data, labels


def static_rows(args, index):
    roster = {t: (s, index.get("sample", t)["data"]["LIDAR_TOP"])
              for s, tokens in index.scenes.items() for t in tokens}
    spec = cp.load(args.recovery / "protocol.json")
    with (args.recovery / "detector_inputs.csv").open(encoding="utf8", newline="") as f:
        return cp.input_matrix(csv.DictReader(f), roster, spec["methods"], spec["budgets"])["static", 512]


class HybridDetector:
    """Only the dense 2D backbone and six prediction heads are replaced."""

    def __init__(self, model, predict_dense):
        self.model = model
        self.predict_dense = predict_dense

    def __call__(self, batch):
        batch = self.model.map_to_bev_module(self.model.vfe(batch))
        outputs = self.predict_dense(batch["spatial_features"].contiguous())
        heads = dense.unpack_heads(outputs)
        boxes = self.model.dense_head.generate_predicted_boxes(batch["batch_size"], heads)
        return boxes, {}


def observed_bev(torch, net, data, names, index, points, token):
    captured = []
    def capture(module, inputs, output):
        captured.append(output["spatial_features"].detach().clone())
    hook = net.map_to_bev_module.register_forward_hook(capture)
    try:
        boxes = cp.forward(torch, net, data, names, index, points, token)
    finally:
        hook.remove()
    if len(captured) != 1 or tuple(captured[0].shape) != dense.SHAPE or captured[0].dtype != torch.float32:
        raise ValueError("Unexpected frozen BEV input")
    return captured[0], boxes


def export(args):
    protocol = reference_protocol(args)
    torch, index, net, data, labels = context(args, protocol)
    import onnx
    rows = static_rows(args, index)
    # Pick the first frame with actual recovered donors in canonical scene/keyframe order.
    scene, token = next((s, t) for s, seq in index.scenes.items() for t in seq if rows[t]["status"] == "ok")
    points = cp.read_detector_input(args.recovery, rows[token])
    shard = args.reference / "full/static__512/scenes" / (scene + ".json")
    checked = cp.check_shard(cp.load(shard), cp.digest(protocol), index.scenes[scene], "static", 512)
    frame = next(i for i in checked if i["sample_token"] == token)
    if frame["status"] != "ok" or frame["source_sha256"] != rows[token]["sha256"]:
        raise ValueError("Reference frame lineage mismatch")
    with torch.inference_mode():
        bev, boxes = observed_bev(torch, net, data, labels, index, points, token)
        native_heads = dense.pack_heads(net.dense_head.forward_ret_dict["pred_dicts"])
        module = dense.dense_wrapper(net)
        candidate_heads = module(bev)
        if not all(torch.equal(a, b) for a, b in zip(native_heads, candidate_heads, strict=True)):
            raise ValueError("PyTorch wrapper raw heads differ")
        hybrid = HybridDetector(net, module)
        if (cp.digest(boxes) != cp.digest(frame["boxes"]) or
                cp.digest(boxes) != cp.digest(cp.forward(torch, hybrid, data, labels, index, points, token))):
            raise ValueError("Raw-PyTorch adapter and formal official-format detections differ")
        path = args.output / "centerpoint_dense.onnx"
        torch.onnx.export(module, (bev,), str(path), opset_version=17, dynamo=False, external_data=False,
                          input_names=["spatial_features"], output_names=list(dense.NAMES))
    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    if ([v.name for v in graph.graph.input] != ["spatial_features"]
            or [v.name for v in graph.graph.output] != list(dense.NAMES)):
        raise ValueError("ONNX input/output names differ from the frozen heads")
    cp.save_new(args.output / "export.json", dict(reference=cp.digest(protocol), sources=deployment_sources(),
                token=token, points_sha256=rows[token]["sha256"], boxes_sha256=cp.digest(boxes),
                graph=sha(path), input_shape=dense.SHAPE, output_names=dense.NAMES,
                output_shapes=[list(x.shape) for x in native_heads], hardware=dense.hardware()))


def checked_export(directory):
    receipt = cp.load(directory / "export.json")
    if (receipt["graph"] != sha(directory / "centerpoint_dense.onnx") or
            receipt["sources"] != deployment_sources() or tuple(receipt["input_shape"]) != dense.SHAPE
            or tuple(receipt["output_names"]) != dense.NAMES or len(receipt["output_shapes"]) != len(dense.NAMES)):
        raise ValueError("Changed graph, signature or deployment source")
    return receipt


def build(args):
    import v24_wm_engine
    exported = checked_export(args.export_dir)
    dense.trt10()
    if exported["hardware"] != dense.hardware():
        raise ValueError("Build hardware differs from export")
    path = args.output / "dense.plan"
    v24_wm_engine.build_engine(args.export_dir / "centerpoint_dense.onnx", path, args.precision)
    cp.save_new(args.output / "build.json", dict(export=sha(args.export_dir / "export.json"),
                graph=exported["graph"], engine=sha(path), precision=args.precision,
                plan_receipt=sha(v24_wm_engine.plan_receipt(path)), hardware=dense.hardware()))


def runtime(args, net, reference):
    import v24_wm_engine
    exported = checked_export(args.export_dir)
    if exported["reference"] != cp.digest(reference) or exported["hardware"] != dense.hardware():
        raise ValueError("Graph belongs to another formal protocol or device")
    evidence = dict(backend=args.backend, export=sha(args.export_dir / "export.json"),
                    sources=deployment_sources(), reference=cp.digest(reference))
    if args.backend == dense.TORCH:
        return dense.dense_wrapper(net), evidence
    if args.engine_dir is None:
        raise ValueError("Specify the hardware-local engine directory")
    manifest = cp.load(args.engine_dir / "build.json")
    path = args.engine_dir / "dense.plan"
    sidecar = v24_wm_engine.plan_receipt(path)
    settings = cp.load(sidecar)
    if (manifest["export"] != evidence["export"] or manifest["graph"] != exported["graph"]
            or manifest["engine"] != sha(path) or manifest["precision"] != args.backend.removeprefix("trt_")
            or manifest["plan_receipt"] != sha(sidecar) or settings["onnx_sha256"] != exported["graph"]
            or settings["precision"] != manifest["precision"] or settings["engine_sha256"] != manifest["engine"]
            or manifest["hardware"] != dense.hardware()):
        raise ValueError("Engine or its export, precision, or device identity differs")
    runner = v24_wm_engine.load_backend(path, backend="tensorrt", input_names=["spatial_features"],
                                        output_names=list(dense.NAMES), device="cuda")
    def run(x):
        values = runner({"spatial_features": x.contiguous()})
        result = tuple(values[key] for key in dense.NAMES)
        if any(list(y.shape) != shape or y.dtype != x.dtype for y, shape in
               zip(result, exported["output_shapes"], strict=True)):
            raise ValueError("Engine output shape/dtype differs from exported raw head")
        return result
    return run, dict(evidence, engine=manifest["engine"], build=sha(args.engine_dir / "build.json"))


def infer(args):
    reference = reference_protocol(args)
    original = cp.setup
    def setup(cli, index, torch):
        net, data, labels, env = original(cli, index, torch)
        if env != reference["environment"]:
            raise ValueError("Frozen model/device environment differs")
        predict, identity = runtime(args, net, reference)
        if not args.smoke_frames:
            tokens = [t for seq in index.scenes.values() for t in seq][:100]
            check_smoke(args.smoke or (args.output.parent / "smoke"), reference, identity, tokens)
        return HybridDetector(net, predict), data, labels, dict(env, deployment=identity)
    # The signed runner stays byte-identical. Its input checks, seeding, NMS/export,
    # fallback rows, error handling, per-scene receipts and repeat checks remain active.
    with patch.object(cp, "setup", setup):
        cp.infer(args)


def check_smoke(directory, reference, identity, tokens):
    protocol = cp.load(directory / "inference_protocol.json")
    expected = dict(reference, smoke_frames=100,
                    environment=dict(reference["environment"], deployment=identity))
    if protocol != expected:
        raise ValueError("Independent 100-frame smoke used a different engine or input protocol")
    for method in reference["methods"]:
        for budget in reference["budgets"]:
            root = directory / f"{method}__{budget}"
            receipt = cp.load(root / "inference_receipt.json")
            predictions = cp.load(root / "predictions.json")
            if (receipt["method"] != method or receipt["budget"] != budget or receipt["frames"] != 100
                    or receipt["protocol"] != cp.digest(protocol) or receipt["status"].get("inference_error", 0)
                    or predictions["meta"] != cp.modalities(method) or list(predictions["results"]) != tokens
                    or receipt["prediction_sha256"] != sha(root / "predictions.json")
                    or receipt["frames_sha256"] != sha(root / "frames.csv")):
                raise ValueError(f"Invalid 100-frame smoke for {method}/{budget}")


def paired_protocol(reference, candidate):
    require_full(reference)
    env = candidate["environment"].copy()
    deployed = env.pop("deployment")
    if (dict(candidate, environment=env) != reference or deployed["reference"] != cp.digest(reference)
            or deployed["sources"] != deployment_sources() or deployed["backend"] not in (dense.TRT16, dense.TRT32)
            or any(not re.fullmatch("[0-9a-f]{64}", deployed.get(k, "")) for k in ("build", "engine", "export"))):
        raise ValueError("Different native/hybrid lineage, input ledger, or evaluation scope")


def checked_ledger(root, method, budget, protocol):
    directory = root / f"{method}__{budget}"
    receipt = cp.load(directory / "inference_receipt.json")
    ledger = directory / "frames.csv"
    if (receipt["protocol"] != cp.digest(protocol) or receipt["method"] != method
            or receipt["budget"] != budget or receipt["frames"] != 6019 or receipt["scenes"] != 150
            or receipt["frames_sha256"] != sha(ledger)):
        raise ValueError("Changed or incomplete official frame ledger")
    with ledger.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [(r["scene"], r["sample_token"], r["source_sha256"], int(r["points"]), r["source_status"]) for r in rows]
    if (len(ids) != 6019 or len({r[1] for r in ids}) != len(ids) or len({r[0] for r in ids}) != 150
            or any(not re.fullmatch("[0-9a-f]{64}", r[2]) or r[3] <= 0 or
                   r[4] not in ("ok", "fallback_visible_only") for r in ids)):
        raise ValueError("Missing or duplicate official source frame")
    return ids


def validate_scores(results):
    rows = {(r["method"], r["budget"]): r for r in results}
    if len(rows) != len(results) or set(rows) != {(m,b) for m in METHODS for b in (512, 1024)}:
        raise ValueError("Expected 22 distinct scored conditions")
    for r in results:
        if r["frames"] != 6019 or r["scenes"] != 150:
            raise ValueError("Partial scores")
    return rows


def paired_scores(native, hybrid):
    reference, candidate = validate_scores(native), validate_scores(hybrid)
    rows = []
    for (method, budget), a in reference.items():
        b = candidate[method, budget]
        row = dict(method=method, budget=budget, frames=a["frames"], scenes=a["scenes"])
        for name, group, key in (("mAP", "official", "mAP"), ("NDS", "official", "NDS"),
                                 ("dynamic_AP", "dynamic", "mean_ap")):
            left, right = a[group][key], b[group][key]
            if (group == "official" and (left is None or right is None)) or any(
                v is not None and not 0 <= v <= 1 for v in (left, right)
            ):
                raise ValueError("Expected fractional metric in [0, 1]")
            row.update({name+"_native": left, name+"_hybrid": right,
                        name+"_delta_pp": None if left is None or right is None else 100 * (right-left)})
        for name, result in (("native", a), ("hybrid", b)):
            row[name+"_errors"] = result["status"].get("inference_error", 0)
            row[name+"_inference_p50_ms"] = result["detector_ms"]["median"]
            row[name+"_inference_p95_ms"] = result["detector_ms"]["p95"]
        rows.append(row)
    return rows


def score(args):
    from importlib.metadata import version
    from v23_full_verify_official_maps import verify_maps
    from v5_paired_scores import EVAL_TABLES
    ref = cp.load(args.reference / "full/inference_protocol.json")
    candidate = cp.load(args.candidate / "full/inference_protocol.json")
    paired_protocol(ref, candidate)
    tables = {n: sha(args.root / cp.frozen.VERSION / (n+".json")) for n in sorted(EVAL_TABLES)}
    cp.save_new(args.output / "scoring_inputs.json", dict(tables=tables, maps=verify_maps(args.root),
                devkit=version("nuscenes-devkit"), reference=cp.digest(ref), candidate=cp.digest(candidate)))
    for method in ref["methods"]:
        for budget in ref["budgets"]:
            if (checked_ledger(args.reference / "full", method, budget, ref) !=
                    checked_ledger(args.candidate / "full", method, budget, candidate)):
                raise ValueError(f"Unpaired source rows for {method}/{budget}")
    scores = []
    for label, directory in (("native", args.reference), ("hybrid", args.candidate)):
        overlap = args.output / (label+"_overlap.json")
        cp.compare_smoke(SimpleNamespace(smoke=directory/"smoke", inference=directory/"full", output=overlap))
        # Re-score both predictions on this exact GT directory. No detector rerun.
        out = args.output / label
        cp.score(SimpleNamespace(root=args.root, inference=directory/"full", overlap=overlap, output=out))
        scores.append(cp.load(out / "all_methods.json"))
    cp.csv_new_or_identical(args.output / "backend_deltas.csv", paired_scores(*scores))


def benchmark(args):
    reference = reference_protocol(args)
    torch, index, net, data, labels = context(args, reference)
    rows = static_rows(args, index)
    run, evidence = runtime(args, net, reference)
    hybrid = HybridDetector(net, run)
    tokens = [t for seq in index.scenes.values() for t in seq][:dense.WARMUP + dense.MEASURED]
    with torch.inference_mode():
        example = next(t for t in tokens if rows[t]["status"] == "ok")
        bev, _ = observed_bev(torch, net, data, labels, index, cp.read_detector_input(args.recovery, rows[example]), example)
        native, deployed = dense.dense_wrapper(net)(bev), run(bev)
        head_rows = []
        for key, a, b in zip(dense.NAMES, native, deployed, strict=True):
            stats = dense.numerical(a.cpu().numpy(), b.cpu().numpy())
            head_rows.append(dict(sample_token=example, output=key, **dense.combine([stats])))
        dense.write_csv(args.output / "head_numerics.csv", head_rows)
        del native, deployed
        dense_stats, timings = dense.timing(lambda _: run(bev))
        dense.write_csv(args.output / "dense_timing.csv", timings)
        def end_to_end(i):
            token = tokens[i]
            points = cp.read_detector_input(args.recovery, rows[token])
            cp.forward(torch, hybrid, data, labels, index, points, token)
        end_stats, timings = dense.timing(end_to_end)
    for row in timings:
        token = tokens[row["index"]]
        row.update(sample_token=token, source_sha256=rows[token]["sha256"])
    dense.write_csv(args.output / "end_to_end_timing.csv", timings)
    cp.save_new(args.output / "timing.json", dict(**evidence, dense=dense_stats, end_to_end=end_stats,
                condition="static/512", raw_head_example=example,
                warmup=dense.WARMUP, measured=dense.MEASURED, tokens=tokens,
                scope="dense repeats one resident BEV; end-to-end includes verified recipe I/O through global boxes"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    for name in ("export", "build", "infer", "score", "benchmark"):
        p = commands.add_parser(name)
        p.add_argument("--output", type=Path, required=True, help="New output directory")
        if name in ("export", "infer", "benchmark", "score"):
            for k in ("root", "reference"):
                p.add_argument("--"+k, type=Path, required=True)
        if name in ("export", "infer", "benchmark"):
            for k in ("recovery", "checkpoint", "tools-dir"):
                p.add_argument("--"+k, type=Path, required=True)
        if name in ("build", "infer", "benchmark"):
            p.add_argument("--export-dir", type=Path, required=True)
        if name in ("infer", "benchmark"):
            p.add_argument("--backend", required=True, choices=[dense.TRT16, dense.TRT32] + ([dense.TORCH] if name == "benchmark" else []))
            p.add_argument("--engine-dir", type=Path)
        if name == "build":
            p.add_argument("--precision", choices=["fp16", "fp32"], required=True)
        if name == "score":
            p.add_argument("--candidate", type=Path, required=True, help="Contains smoke/ and full/ for the same engine")
        if name == "infer":
            p.add_argument("--smoke-frames", type=int, choices=[0, 100], required=True)
            p.add_argument("--smoke", type=Path, help="Verified hybrid smoke directory; default is sibling smoke/")
    args = parser.parse_args(argv)
    out = args.output.resolve()
    for key in ("root", "reference", "recovery", "tools_dir", "export_dir", "engine_dir", "candidate", "smoke"):
        path = getattr(args, key, None)
        if path and out.is_relative_to(path.resolve()):
            parser.error("Output must be independent of original inputs and archives")
    out.mkdir(parents=True, exist_ok=False)
    try:
        {"export": export, "build": build, "infer": infer, "score": score, "benchmark": benchmark}[args.stage](args)
    except Exception as exc:
        cp.save_new(out / "failure.json", dict(stage=args.stage, error=type(exc).__name__, detail=str(exc)))
        raise


if __name__ == "__main__":
    main()
