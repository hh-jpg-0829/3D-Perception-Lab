"""Fixed batch-one M1 forecast export and paired host-to-host inference checks."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import platform
import shutil
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np


SHAPE = (1, 4, 5, 160, 160)
HEADS = ("occ", "dynamic", "uncertainty", "camera_gate", "radar_gate")
SEED = 20261204
# The frozen source and Git's LF blob differ only by line endings.
MODEL_SOURCE_SHA256 = frozenset({
    "9bb5986ff2c4251f28ad5afecee7c897155dc422338aeaa72615d51df835ff13",
    "ea836a0fa0dc96de228585163be887ddd32242c951d2cc35494a46c160e13ddc",
})


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tensor_sha(x):
    return hashlib.sha256(x.tobytes(order="C")).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf8")


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def inputs(real):
    rng = np.random.default_rng(SEED)
    sparse = np.zeros(SHAPE, np.float32)
    flat = sparse.reshape(-1)
    flat[rng.choice(flat.size, 1024, replace=False)] = rng.random(1024)
    result = {"synthetic_zero": np.zeros(SHAPE, np.float32), "synthetic_sparse": sparse,
              "synthetic_dense": rng.random(SHAPE, dtype=np.float32)}
    for i, path in enumerate(real):
        a = np.load(path, allow_pickle=False)
        if a.shape == SHAPE[1:]:
            a = a[None]
        if a.shape != SHAPE or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError(f"Expected finite float32 LiDAR input {SHAPE} in {path}")
        result[f"provided_{i:03}"] = np.ascontiguousarray(a)
    return result


def load_wrapper(torch, args):
    file = args.source_root/"src/perception_lab/world_model/mini_model.py"
    if digest(file) not in MODEL_SOURCE_SHA256:
        raise ValueError("The model source differs from the formal checkpoint receipt")
    spec = importlib.util.spec_from_file_location("frozen_forecast_module", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(SEED)
    model = module.MiniWorldModel("M1").eval()
    if args.checkpoint:
        if not args.checkpoint_sha256 or digest(args.checkpoint) != args.checkpoint_sha256.lower():
            raise ValueError("Checkpoint SHA-256 must match the supplied completion receipt")
        state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
        model.load_state_dict(state, strict=True)
    elif args.checkpoint_sha256:
        raise ValueError("A hash is only valid with a checkpoint")

    class Future(torch.nn.Module):
        def forward(self, lidar):
            y = self.model({"lidar":lidar}, task="future", intervention="clean")
            return tuple(y[k] for k in HEADS)

    wrapper = Future()
    wrapper.model = model
    return wrapper.eval(), file


def compare(outputs, reference, backend, example, atol, rtol, max_flip):
    if len(outputs) != len(HEADS) or len(reference) != len(HEADS):
        raise ValueError("Unexpected output head count")
    rows = []
    for key, ref, out in zip(HEADS, reference, outputs):
        if out.shape != ref.shape or not np.isfinite(out).all() or not np.isfinite(ref).all():
            raise ValueError(f"Invalid {backend}/{example}/{key} shape or values")
        diff = np.abs(ref.astype(np.float64)-out.astype(np.float64))
        flips = float(np.mean((ref >= 0) != (out >= 0))) if key == "occ" else None
        ok = np.allclose(out, ref, atol=atol, rtol=rtol) and (flips is None or flips <= max_flip)
        rows.append(dict(backend=backend, example=example, head=key, elements=ref.size,
                         max_abs=float(diff.max()), mean_abs=float(diff.mean()),
                         outside_tolerance=int(np.count_nonzero(~np.isclose(out, ref, atol=atol, rtol=rtol))),
                         occ_flip_fraction=flips,
                         passed=bool(ok)))
    return rows


def trt_runner(torch, args, onnx_file):
    import tensorrt as trt
    if int(trt.__version__.split(".")[0]) != 10:
        raise RuntimeError("This builder supports TensorRT 10 only")
    log = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(log)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, log)
    if not parser.parse_from_file(str(onnx_file)):
        raise RuntimeError("TRT parser: "+str([str(parser.get_error(i)) for i in range(parser.num_errors)]))
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    if args.trt == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    engine_bytes = builder.build_serialized_network(network, config)
    if not engine_bytes:
        raise RuntimeError("TensorRT could not build the fixed M1 graph")
    (args.output / ("m1_"+args.trt+".plan")).write_bytes(bytes(engine_bytes))
    runtime = trt.Runtime(log)
    engine = runtime.deserialize_cuda_engine(engine_bytes)
    ctx = engine.create_execution_context()
    if set(engine.get_tensor_name(i) for i in range(engine.num_io_tensors)) != {"lidar", *HEADS}:
        raise ValueError("Unexpected TensorRT I/O")
    for name in ("lidar", *HEADS):
        if engine.get_tensor_dtype(name) != trt.float32:
            raise ValueError("The interface must use FP32 tensors for every backend")
    buffers = [torch.empty(tuple(engine.get_tensor_shape(k)), device="cuda", dtype=torch.float32) for k in HEADS]

    def predict(a):
        # Keep the runtime and engine alive through every context execution.
        _owners = (runtime, engine, log)
        source = torch.from_numpy(a).cuda()
        ctx.set_tensor_address("lidar", source.data_ptr())
        for k, dest in zip(HEADS, buffers):
            ctx.set_tensor_address(k, dest.data_ptr())
        if not ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        return [buf.cpu().numpy() for buf in buffers]
    return predict


def run(args):
    import onnx
    import onnxruntime as ort
    import torch

    device = torch.device(args.provider)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA is unavailable")
    if args.trt and device.type != "cuda":
        raise ValueError("Direct TensorRT requires a CUDA reference run")
    if args.trt and importlib.util.find_spec("tensorrt") is None:
        raise RuntimeError("No TensorRT Python bindings in selected environment")
    torch.set_num_threads(args.cpu_threads)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    cases = inputs(args.real_input)
    wrapper, source_file = load_wrapper(torch, args)
    protocol = dict(model="M1", task="future", model_source_sha256=digest(source_file),
                    script_sha256=digest(Path(__file__)), checkpoint_sha256=args.checkpoint_sha256,
                    weights="supplied_checkpoint" if args.checkpoint else "synthetic_seeded_initialization",
                    seed=SEED, shape=SHAPE, input_type="float32", gpu=torch.cuda.get_device_name() if
                    device.type=="cuda" else None, platform=platform.platform(), torch=torch.__version__,
                    onnx=onnx.__version__, ort=ort.__version__, ort_providers=ort.get_available_providers(),
                    ort_optimization=args.ort_optimization,
                    tensorrt_bindings=importlib.util.find_spec("tensorrt") is not None,
                    trtexec=shutil.which("trtexec"), precision="fp32", trt_precision=args.trt,
                    torch_autocast=False,
                    atol=args.atol, rtol=args.rtol, max_occ_flip_fraction=args.max_flip,
                    cases={k:tensor_sha(a) for k,a in cases.items()},
                    real_input_files=[dict(path=str(p),sha256=digest(p)) for p in args.real_input],
                    warmup_per_case=args.warmup, repeats_per_case=args.repeats, threads=args.cpu_threads,
                    clock="single batch; host numpy input to all five CPU outputs, excludes LiDAR preprocessing",
                    metric="numeric output equivalence and occupied-mask disagreement; no labelled accuracy")
    write_json(args.output/"protocol.json", protocol)
    graph = args.output/"m1_future.onnx"
    export_input = torch.from_numpy(cases["synthetic_dense"])
    with warnings.catch_warnings(record=True) as notices, torch.inference_mode():
        warnings.simplefilter("always")
        original = wrapper.model({"lidar":export_input}, task="future", intervention="clean")
        if not all(torch.equal(a,original[k]) for a,k in zip(wrapper(export_input),HEADS)):
            raise RuntimeError("Wrapper differs from the frozen prediction API")
        torch.onnx.export(wrapper, (export_input,), str(graph), input_names=["lidar"], output_names=list(HEADS),
                          opset_version=17, dynamo=False)
    write_json(args.output/"export_warnings.json", [str(w.message) for w in notices])
    onnx.checker.check_model(str(graph))
    graph_sha = digest(graph)
    ort_device = args.ort_provider or device.type
    requested = "CUDAExecutionProvider" if ort_device=="cuda" else "CPUExecutionProvider"
    if requested not in ort.get_available_providers():
        raise RuntimeError(f"{requested} unavailable: {ort.get_available_providers()}")
    def options(profile=False):
        op = ort.SessionOptions()
        op.intra_op_num_threads = args.cpu_threads
        op.inter_op_num_threads = 1
        op.graph_optimization_level = getattr(ort.GraphOptimizationLevel, "ORT_"+args.ort_optimization)
        op.enable_profiling = profile
        if profile:
            op.profile_file_prefix = str(args.output/"ort_execution")
        return op

    prof = ort.InferenceSession(str(graph), sess_options=options(True), providers=[requested])
    if prof.get_providers()[0] != requested:
        raise RuntimeError("ORT silently changed the requested execution provider")
    prof.run(list(HEADS), {"lidar":cases["synthetic_dense"]})
    events = json.loads(Path(prof.end_profiling()).read_bytes())
    providers = Counter(e["args"]["provider"] for e in events if e.get("args",{}).get("provider"))
    del prof
    if providers[requested] == 0:
        raise RuntimeError("ORT trace recorded zero nodes on the requested provider")
    sess = ort.InferenceSession(str(graph), sess_options=options(), providers=[requested])
    if sess.get_providers()[0] != requested or [x.name for x in sess.get_outputs()] != list(HEADS):
        raise RuntimeError("ORT provider or graph output signature changed")
    wrapper.to(device)
    def torch_predict(a):
        return [x.cpu().numpy() for x in wrapper(torch.from_numpy(a).to(device))]
    backends = {"torch_fp32":torch_predict, "ort_"+ort_device:lambda a:sess.run(list(HEADS),{"lidar":a})}
    if args.trt:
        backends["tensorrt_"+args.trt] = trt_runner(torch, args, graph)
    checks, timings = [], []
    with torch.inference_mode():
        for case, array in cases.items():
            ref = torch_predict(array)
            for name, predict in backends.items():
                checks.extend(compare(predict(array), ref, name, case, args.atol, args.rtol, args.max_flip))
                for i in range(args.warmup):
                    predict(array)
            names = list(backends)
            for i in range(args.repeats):
                for name in names[i%len(names):]+names[:i%len(names)]:
                    t = time.perf_counter_ns()
                    backends[name](array)
                    timings.append(dict(example=case,backend=name,repetition=i+1,
                                        milliseconds=(time.perf_counter_ns()-t)/1e6))
    compact = []
    for case in cases:
        for backend in backends:
            vals=[r["milliseconds"] for r in timings if r["example"]==case and r["backend"]==backend]
            compact.append(dict(example=case, backend=backend, mean_ms=float(np.mean(vals)),
                                p50_ms=float(np.median(vals)), p95_ms=float(np.percentile(vals,95))))
    write_csv(args.output/"accuracy.csv", checks)
    write_csv(args.output/"timing.csv", timings)
    write_csv(args.output/"latency.csv", compact)
    passed = all(r["passed"] for r in checks)
    write_json(args.output/"summary.json",dict(passed=passed, onnx_sha256=graph_sha,
               params=sum(p.numel() for p in wrapper.parameters()), provider_node_events=dict(providers),
               gate_failed=[r for r in checks if not r["passed"]], backends=list(backends)))
    return 0 if passed else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    ident = p.add_mutually_exclusive_group(required=True)
    ident.add_argument("--checkpoint", type=Path)
    ident.add_argument("--synthetic-weights", action="store_true")
    p.add_argument("--checkpoint-sha256")
    p.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--real-input", action="append", type=Path, default=[], help="Original online LiDAR feature .npy")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--provider", choices=("cpu","cuda"), default="cpu")
    p.add_argument("--ort-provider", choices=("cpu","cuda"), help="Defaults to the PyTorch reference device")
    p.add_argument("--ort-optimization", choices=("ENABLE_ALL","DISABLE_ALL"), default="ENABLE_ALL")
    p.add_argument("--trt", choices=("fp32","fp16"))
    p.add_argument("--cpu-threads", type=int, default=1)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--atol", type=float, default=1e-4)
    p.add_argument("--rtol", type=float, default=1e-4)
    p.add_argument("--max-flip", type=float, default=.001)
    args=p.parse_args()
    if min(args.cpu_threads,args.warmup,args.repeats)<1 or not 0<=args.max_flip<=1 or not all(
            math.isfinite(t) and t>=0 for t in (args.atol,args.rtol)):
        p.error("Invalid measurement counts or tolerance")
    args.output.mkdir(parents=True,exist_ok=False)
    try:
        return run(args)
    except Exception as e:
        write_json(args.output/"failure.json", dict(exception=type(e).__name__,message=str(e)))
        raise


if __name__ == "__main__":
    sys.exit(main())
