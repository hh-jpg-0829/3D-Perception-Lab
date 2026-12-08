"""Batch-one target-GPU latency for one frozen, previously checked NPZ observation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import benchmark_tensorrt_v5 as latency
import v24_wm_engine as engine

BACKENDS = ("torch-fp32", "ort-cuda", "tensorrt")


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open("x", encoding="utf8") as f:
        json.dump(value, f, indent=2, allow_nan=False)


def checked_input(path, protocol):
    digest = engine.file_hash(path)
    provided = protocol["provided_sha256"]
    if provided.count(digest) != 1:
        raise ValueError("Supply a distinct real-input NPZ previously included in the export check")
    expected = protocol["input_sha256"][f"provided_{provided.index(digest)}"]
    with np.load(path, allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files}
    hashes = {k: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest() for k, a in arrays.items()}
    if hashes != expected or set(arrays) != set(protocol["input_names"]):
        raise ValueError("Changed per-tensor contents or named input signature")
    return arrays, digest


def measure(args):
    import torch
    import v24_transformer_export as ex
    p = read(args.deployment / "deployment.json")
    options, weight = ex.frozen_identity(args.group, args.checkpoint, args.freeze, args.seed)
    graph = args.deployment / "model.onnx"
    common = dict(schema_version=1, group=args.group, task=args.task, seed=args.seed, intervention="clean",
                  threshold=.5, model_options=options, checkpoint_sha256=weight, freeze_sha256=engine.file_hash(args.freeze),
                  onnx_sha256=engine.file_hash(graph), weights="frozen_checkpoint", input_names=list(ex.input_names(args.group)),
                  output_names=list(ex.HEADS), sources=ex.source_hashes(), adapter_sha256=engine.file_hash(ex.__file__),
                  runtime_adapter_sha256=engine.file_hash(engine.__file__))
    if any(p.get(k) != v for k, v in common.items()) or p.get("numeric_gate_passed") is not True:
        raise ValueError("Formal deployment receipt, task or numeric gate differs")
    if (not 0 <= p["atol"] <= 1e-4 or not 0 <= p["rtol"] <= 1e-4 or not 0 <= p["max_occ_flip_fraction"] <= .001):
        raise ValueError("Deployment tolerances exceed the registered protocol")
    if args.backend != "torch-fp32" and args.backend != p["backend"]:
        raise ValueError("Benchmark requires an export checked using the selected GPU backend")
    arrays, digest = checked_input(args.input, p)
    batch = ex.validate_inputs(args.group, arrays)
    if not torch.cuda.is_available():
        raise RuntimeError("Target GPU is required")
    torch.set_num_threads(p["pytorch_threads"])
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    if (str(torch.__version__) != p["torch_version"] or
            (p["device_name"] != "CPU" and p["device_name"] != torch.cuda.get_device_name())):
        raise ValueError("Current PyTorch or measured GPU differs from tested deployment")
    batch = {k: v.to("cuda") for k, v in batch.items()}
    plan = None
    precision = "fp32"
    backend_version = str(torch.__version__)
    if args.backend == "torch-fp32":
        model = ex.FullTransformer(args.group, **options).eval()
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True), strict=True)
        model.cuda()
        def run():
            return model(batch, task=args.task, intervention="clean")
    else:
        if p["device_name"] != torch.cuda.get_device_name():
            raise ValueError("Export numerical checks used a different device")
        if args.backend == "tensorrt":
            plan = args.deployment / "model.plan"
            side = read(engine.plan_receipt(plan))
            if (p["engine_sha256"] != engine.file_hash(plan) or side["engine_sha256"] != p["engine_sha256"]
                    or side["onnx_sha256"] != p["onnx_sha256"] or side["precision"] != p["precision"]):
                raise ValueError("TensorRT plan differs from the tested graph or precision")
            precision = side["precision"]
            import tensorrt
            backend_version = tensorrt.__version__
        else:
            import onnxruntime
            backend_version = onnxruntime.__version__
        if backend_version != p["backend_version"]:
            raise ValueError("Runtime version differs from numerical checks")
        call = engine.load_backend(plan or graph, backend=args.backend, input_names=p["input_names"],
                                   output_names=p["output_names"], device="cuda")
        def run():
            return call(batch)
    with torch.inference_mode():
        sample = run()
        if (set(sample) != set(ex.HEADS) or any(v.device.type != "cuda" or not torch.isfinite(v).all()
                                                 for v in sample.values())):
            raise ValueError("Five finite output heads on CUDA are required")
        del sample
        stats, rows = latency.timing(lambda _: run())
    latency.write_csv(args.output / "timing.csv", rows)
    paired = dict(**common, npz_sha256=digest, hardware=latency.hardware(),
                  pytorch_threads=p["pytorch_threads"], runner_sha256=engine.file_hash(__file__),
                  timing_source_sha256=engine.file_hash(latency.__file__), warmup=latency.WARMUP, measured=latency.MEASURED)
    write(args.output / "timing.json", dict(paired=paired, backend=args.backend, precision=precision, pid=os.getpid(),
          backend_version=backend_version, deployment_sha256=engine.file_hash(args.deployment/"deployment.json"),
          engine_sha256=engine.file_hash(plan) if plan else None, stats=stats, raw_sha256=engine.file_hash(args.output/"timing.csv"),
          scope="One registered caller-supplied window repeated. Device-ready inputs to five outputs, includes backend transfers, "
                "excludes sensor preprocessing. Wall time is primary. ORT uses host staging and may partition nodes. "
                "Device use sampled every 10 ms includes external allocations; allocator peaks cover PyTorch only."))


def compare(runs):
    import csv
    records = [read(path/"timing.json") for path in runs]
    if len(records) != 3 or {r["backend"] for r in records} != set(BACKENDS):
        raise ValueError("Supply one native, ORT CUDA, and TensorRT measurement")
    if any(r["paired"] != records[0]["paired"] for r in records):
        raise ValueError("Different observed input, model, task, graph, device or timing configuration")
    rows = []
    for path, r in zip(runs, records, strict=True):
        raw = path/"timing.csv"
        if engine.file_hash(raw) != r["raw_sha256"]:
            raise ValueError("Raw measurement file changed")
        with raw.open(encoding="utf8", newline="") as f:
            samples = list(csv.DictReader(f))
        if [int(s["index"]) for s in samples] != list(range(latency.WARMUP,latency.WARMUP+latency.MEASURED)):
            raise ValueError("Incomplete timed sample sequence")
        wall = latency.statistics([float(s["wall_ms"]) for s in samples])
        if wall != r["stats"]["wall"]:
            raise ValueError("Wall-time statistics disagree with raw samples")
        rows.append(dict(backend=r["backend"], precision=r["precision"], wall_p50_ms=wall["p50"],
                         wall_p95_ms=wall["p95"], windows_per_second=wall["fps"],
                         **{k:v for k,v in r["stats"].items() if k.endswith("_mib")}))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(required=True, dest="stage")
    p = stages.add_parser("measure")
    for name in ("checkpoint", "freeze", "deployment", "input", "output"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--group", required=True, choices=("T1","T2","T3"))
    p.add_argument("--task", required=True, choices=("future","posterior"))
    p.add_argument("--backend", required=True, choices=BACKENDS)
    p.add_argument("--seed", default=20261204, type=int)
    p = stages.add_parser("compare")
    p.add_argument("--runs", required=True, nargs=3, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        if args.stage == "measure":
            measure(args)
        else:
            latency.write_csv(args.output/"backend_comparison.csv", compare(args.runs))
    except Exception as exc:
        write(args.output/"failure.json", {"type": type(exc).__name__, "error": str(exc)})
        raise


if __name__ == "__main__":
    main()
