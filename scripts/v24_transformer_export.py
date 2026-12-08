"""Export a fixed batch-one frozen Transformer head and check its deployment numerics."""
import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from perception_lab.world_model.v24_model import FullTransformer


GROUPS = ("T1", "T2", "T3")
HEADS = ("occ", "dynamic", "uncertainty", "camera_gate", "radar_gate")
SEED = 20261204
SOURCE_NAMES = ("mini_model.py", "v24_attention.py", "v24_model.py")
BEV = (1, 4, 5, 160, 160)
SPECS = {
    "lidar": (BEV, torch.float32),
    "seconds_from_anchor": ((1, 4), torch.float32),
    "radar": (BEV, torch.float32),
    "image": ((1, 4, 3, 224, 400), torch.uint8),
    "intrinsics": ((1, 4, 3, 3), torch.float32),
    "anchor_from_camera": ((1, 4, 4, 4), torch.float32),
    "camera_valid": ((1, 4), torch.bool),
    "motion_prior": (BEV, torch.float32),
    "motion_valid": ((1, 4, 1, 160, 160), torch.bool),
    "warped_history": ((1, 4, 3, 160, 160), torch.float32),
}


def input_names(group):
    if group not in GROUPS:
        raise ValueError(f"Unknown group {group}")
    n = {"T1": 2, "T2": 7, "T3": 10}[group]
    return tuple(SPECS)[:n]


def validate_inputs(group, inputs):
    """The graph is static. Enforce timestamp/shape checks outside the traced graph."""
    names = input_names(group)
    if set(inputs) != set(names):
        raise ValueError("Unexpected or missing inference input")
    batch = {}
    for name in names:
        value = torch.as_tensor(inputs[name])
        shape, dtype = SPECS[name]
        if tuple(value.shape) != shape or value.dtype != dtype:
            raise ValueError(f"Invalid {name}: expected {shape} {dtype}, got {tuple(value.shape)} {value.dtype}")
        if value.is_floating_point() and not value.isfinite().all():
            raise ValueError(f"Nonfinite {name}")
        batch[name] = value
    times = batch["seconds_from_anchor"]
    if (times[:, -1] != 0).any() or not (times.diff(dim=1) > 0).all():
        raise ValueError("Historical timestamps must strictly increase to anchor time zero")
    return batch


def sha(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def source_hashes():
    directory = ROOT / "src/perception_lab/world_model"
    return {name: sha(directory / name) for name in SOURCE_NAMES}


def frozen_identity(group, checkpoint, freeze, seed):
    receipt = json.loads(freeze.read_bytes())
    sources = source_hashes()
    if any(receipt["inference_sources_sha256"].get(k) != v for k, v in sources.items()):
        raise ValueError("Transformer inference source differs from frozen receipt")
    weight_sha = sha(checkpoint)
    if receipt["candidates"].get(group, {}).get(str(seed)) != weight_sha or receipt["threshold"] != .5:
        raise ValueError("Checkpoint, group, seed or occupancy threshold differs from freeze")
    options = receipt["checkpoint_proof"][f"{group}/{seed}"]["model_options"]
    if set(options) != {"spatial", "temporal"} or any(type(x) is not bool for x in options.values()):
        raise ValueError("Invalid frozen attention configuration")
    return options, weight_sha


class FixedTransformer(nn.Module):
    """Flatten the original observed-input dictionary and retain the five native output heads."""
    def __init__(self, model, task):
        super().__init__()
        if task not in ("future", "posterior"):
            raise ValueError("Unknown prediction task")
        self.model, self.task = model, task
        self.names = input_names(model.group)

    def forward(self, *args):
        prediction = self.model(dict(zip(self.names, args, strict=True)), task=self.task, intervention="clean")
        return tuple(prediction[name] for name in HEADS)


def fixture(group, kind):
    """Deterministic CPU sensor tensors; no real frames or future supervision."""
    if kind not in ("observed", "masked", "empty"):
        raise ValueError("Unknown fixture")
    gen = torch.Generator().manual_seed(SEED)
    x = {k: torch.zeros(*SPECS[k][0], dtype=SPECS[k][1]) for k in input_names(group)}
    x["seconds_from_anchor"][0] = torch.tensor([-.299, -.197, -.098, 0.])
    if kind != "empty":
        x["lidar"].uniform_(generator=gen)
        x["lidar"][:, :, 0] = x["lidar"][:, :, 0] > .92
    if group != "T1":
        x["intrinsics"][:] = torch.tensor([[230., 0., 199.5], [0., 230., 111.5], [0., 0., 1.]])
        x["anchor_from_camera"][:] = torch.tensor([[0., 0., 1., 1.], [-1., 0., 0., 0.],
                                                   [0., -1., 0., 1.5], [0., 0., 0., 1.]])
        if kind != "empty":
            x["image"].random_(256, generator=gen)
        if kind == "observed":
            x["camera_valid"].fill_(True)
            x["camera_valid"][0, 1] = False
            x["radar"][:, :, :, 23::21, 17::19] = 1.
    if group == "T3" and kind == "observed":
        # Include adjacent sources converging on one destination and one that leaves the ROI.
        for slot in range(3):
            age = float(-x["seconds_from_anchor"][0, slot])
            for row, col, dx in ((79, 80, .37), (80, 80, -.63), (159, 159, 2.)):
                x["motion_valid"][0, slot, 0, row, col] = True
                x["motion_prior"][0, slot, :, row, col] = torch.tensor([dx * .25 / age, 0., 1., .8, age])
            x["warped_history"][0, slot, :, 80, 80] = torch.tensor([1., .6, 53.])
    return validate_inputs(group, x)


def write_json(path, obj):
    with path.open("x", encoding="utf8") as file:
        json.dump(obj, file, indent=2, allow_nan=False)


def export_graph(wrapper, example, path):
    import onnx
    with torch.inference_mode(), warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always")
        torch.onnx.export(wrapper, tuple(example.values()), str(path), input_names=list(wrapper.names),
                          output_names=list(HEADS), opset_version=17, dynamo=False)
    model = onnx.load(str(path))
    # The legacy exporter promotes the camera grid to DOUBLE when subtracting half-pixel
    # offsets. Eager CameraBEV feeds FP32 features and FP32 coordinates to grid_sample.
    # Match that operator boundary without changing the original sensor projection.
    nodes = []
    for node in model.graph.node:
        if node.domain == "" and node.op_type == "GridSample":
            cast_grid = f"camera_grid_fp32_{len(nodes)}"
            nodes.append(onnx.helper.make_node("Cast", [node.input[1]], [cast_grid], to=onnx.TensorProto.FLOAT))
            node.input[1] = cast_grid
        nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, str(path))
    if [x.name for x in model.graph.input] != list(wrapper.names) or [x.name for x in model.graph.output] != list(HEADS):
        raise ValueError("Exporter changed graph signature")
    return sorted({str(w.message) for w in notices})


def cases(group, real_paths):
    for name in ("observed", "masked", "empty"):
        yield name, fixture(group, name)
    for i, path in enumerate(real_paths):
        with np.load(path, allow_pickle=False) as loaded:
            yield f"provided_{i}", validate_inputs(group, {k: loaded[k] for k in loaded.files})


def run(args):
    from v24_wm_engine import build_engine, load_backend
    from v24_cnn_onnx_probe import compare, write_csv
    import onnx
    if not args.synthetic_weights and not (args.checkpoint and args.freeze):
        raise ValueError("Supply both --checkpoint and --freeze, or --synthetic-weights")
    if args.synthetic_weights and args.freeze:
        raise ValueError("A formal freeze cannot accompany synthetic weights")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    options, weight_sha = ({"spatial": True, "temporal": True}, None) if args.synthetic_weights else frozen_identity(
        args.group, args.checkpoint, args.freeze, args.seed)
    model = FullTransformer(args.group, **options).eval()
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True), strict=True)
    wrapper = FixedTransformer(model, args.task).eval()
    # Compare the Python API and tensor wrapper on CPU. GPU scatter_add may have
    # nondeterministic reduction order even across two ordinary PyTorch forwards.
    original_sample = fixture(args.group, "observed")
    with torch.inference_mode():
        original = model(original_sample, task=args.task, intervention="clean")
        if not all(torch.equal(x, original[k]) for k,x in zip(HEADS, wrapper(*original_sample.values()), strict=True)):
            raise ValueError("Export wrapper differs from frozen eager inference")
    graph = args.output / "model.onnx"
    notes = export_graph(wrapper, original_sample, graph)
    write_json(args.output / "export_warnings.json", notes)

    device = torch.device("cpu" if args.backend == "ort-cpu" else "cuda")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    if args.backend == "tensorrt":
        engine = args.output / "model.plan"
        build_engine(graph, engine, args.precision)
    else:
        engine = graph
    deploy = load_backend(engine, backend=args.backend, input_names=wrapper.names, output_names=HEADS, device=str(device))
    wrapper.to(device)
    protocol = dict(schema_version=1, group=args.group, task=args.task, intervention="clean", seed=args.seed,
                    weights="synthetic_seeded_initialization" if args.synthetic_weights else "frozen_checkpoint",
                    checkpoint_sha256=weight_sha, freeze_sha256=sha(args.freeze) if args.freeze else None,
                    onnx_sha256=sha(graph), model_options=options, input_names=wrapper.names, output_names=HEADS,
                    sources=source_hashes(), adapter_sha256=sha(__file__), torch_version=str(torch.__version__),
                    engine_sha256=sha(engine) if args.backend == "tensorrt" else None,
                    runtime_adapter_sha256=sha(Path(__file__).with_name("v24_wm_engine.py")),
                    onnx_version=onnx.__version__, backend=args.backend, threshold=.5, reference="torch_fp32",
                    precision=args.precision if args.backend == "tensorrt" else "fp32", atol=args.atol, rtol=args.rtol,
                    max_occ_flip_fraction=args.max_flip, provided_sha256=[sha(p) for p in args.real_input],
                    backend_version=(__import__("tensorrt").__version__ if args.backend == "tensorrt" else
                                     __import__("onnxruntime").__version__),
                    device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                    warmup_per_case=args.warmup, repetitions_per_case=args.repetitions,
                    pytorch_threads=args.threads)
    numeric, timing, digests = [], [], {}
    with torch.inference_mode():
        for label, batch in cases(args.group, args.real_input):
            digests[label] = {k: hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest() for k,v in batch.items()}
            batch = {k: v.to(device) for k,v in batch.items()}
            original = model(batch, task=args.task, intervention="clean")
            reference = [original[k].cpu().numpy() for k in HEADS]
            actual = deploy(batch)
            numeric.extend(compare([actual[k].cpu().numpy() for k in HEADS], reference, args.backend, label,
                                   args.atol, args.rtol, args.max_flip))
            for i in range(args.warmup + args.repetitions):
                backends = [("torch_fp32", lambda: wrapper(*batch.values())), (args.backend, lambda: deploy(batch))]
                for name, fn in (backends if i % 2 == 0 else reversed(backends)):
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    start = time.perf_counter()
                    fn()
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    if i >= args.warmup:
                        timing.append(dict(case=label, backend=name, repetition=i-args.warmup+1,
                                           input_ready_ms=1000*(time.perf_counter()-start)))
    passed = all(r["passed"] for r in numeric)
    write_csv(args.output / "numeric.csv", numeric)
    write_csv(args.output / "timing.csv", timing)
    summary = []
    for label in digests:
        for backend in ("torch_fp32", args.backend):
            ms = [r["input_ready_ms"] for r in timing if r["case"] == label and r["backend"] == backend]
            summary.append(dict(case=label, backend=backend, repeats=len(ms), mean_ms=float(np.mean(ms)),
                                p50_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)),
                                windows_per_second=1000 / float(np.mean(ms))))
    write_csv(args.output / "latency.csv", summary)
    write_json(args.output / "deployment.json", dict(protocol, input_sha256=digests, numeric_gate_passed=passed,
               measurement="Batch=1 device-ready observed input to all five backend outputs. Includes any backend "
                           "host staging and device synchronization. Excludes sensor preprocessing and scoring."))
    return 0 if passed else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", choices=GROUPS, required=True)
    p.add_argument("--task", choices=("future", "posterior"), required=True)
    selection = p.add_mutually_exclusive_group(required=True)
    selection.add_argument("--checkpoint", type=Path)
    selection.add_argument("--synthetic-weights", action="store_true")
    p.add_argument("--freeze", type=Path)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--backend", choices=("ort-cpu", "ort-cuda", "tensorrt"), default="ort-cpu")
    p.add_argument("--precision", choices=("fp32","fp16"), default="fp32")
    p.add_argument("--real-input", action="append", type=Path, default=[], help="Batched causal observation NPZ")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repetitions", type=int, default=10)
    p.add_argument("--atol", type=float, default=1e-4)
    p.add_argument("--rtol", type=float, default=1e-4)
    p.add_argument("--max-flip", type=float, default=.001)
    args = p.parse_args()
    if (args.threads < 1 or args.warmup < 0 or args.repetitions < 1 or
            not all(np.isfinite([args.atol,args.rtol,args.max_flip])) or min(args.atol,args.rtol) < 0 or
            not 0 <= args.max_flip <= 1 or (args.backend != "tensorrt" and args.precision != "fp32")):
        p.error("Invalid measurement configuration")
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        return run(args)
    except Exception as e:
        write_json(args.output / "failure.json", dict(exception=type(e).__name__, message=str(e)))
        raise


if __name__ == "__main__":
    sys.exit(main())
