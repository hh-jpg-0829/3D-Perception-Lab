"""Measure a layout-only CNN candidate on resident real windows and save a separate trace."""

import argparse
from copy import deepcopy
import csv
import importlib.util
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.utils.memory_format import convert_conv2d_weight_memory_format

import train_v23_full as frozen
from perception_lab.world_model.full_training_data import FullDataset
from perception_lab.world_model.mini_model import GROUPS


def compare(baseline, candidate, batch, dtype):
    graphs = []
    for model in (baseline, candidate):
        model.zero_grad(set_to_none=True)
        loss, current, future, _, _ = paired_forward(model, batch, dtype)
        loss.backward()
        tensors = [loss.detach(), *(v.detach() for x in (current, future) for v in x.values())]
        gradients = [p.grad.detach() for p in model.parameters()]
        graphs.append((tensors, gradients))
    atol, rtol = (3e-5, 1e-4) if dtype is None else (2e-2, 4e-2)
    summaries = {"atol": atol, "rtol": rtol}
    for index, name in enumerate(("outputs", "gradients")):
        pairs = list(zip(graphs[0][index], graphs[1][index], strict=True))
        errors = [(x.float() - y.float()).abs() for x, y in pairs]
        summaries[name + "_max_abs"] = max(float(e.max().item()) for e in errors)
        summaries[name + "_close"] = all(torch.allclose(x.float(), y.float(), atol=atol, rtol=rtol)
                                         for x, y in pairs)
    with torch.no_grad():
        predictions = [paired_forward(m, batch, dtype) for m in (baseline, candidate)]
        ious = []
        for _, current, future, targets, sector in predictions:
            counts = {name: np.zeros((3, 4), np.int64) for name in ("occ", "free", "dynamic", "whole_echo")}
            frozen.add_counts(counts, current, future, targets, sector)
            ious.append([float(tp / total) if total else None
                         for tp, total in zip(counts["occ"][0], counts["occ"].sum(axis=0), strict=True)])
    summaries["known_occ_iou_baseline"], summaries["known_occ_iou_candidate"] = ious
    return summaries


def paired_forward(model, batch, dtype):
    inputs, damaged, targets, sector = batch
    damaged_inputs = dict(inputs, lidar=torch.cat((inputs["lidar"][:, :3], damaged[:, None]), dim=1))
    with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
        future = model(inputs, task="future")
        current = model(damaged_inputs, task="posterior")
        loss = frozen.model_loss(future, targets, task="future") + frozen.model_loss(
            current, targets, task="posterior", sector=sector,
        )
    return loss, current, future, targets, sector


def make_runner(model, batch, dtype, mode):
    if mode == "train":
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)

        def step():
            optimizer.zero_grad(set_to_none=True)
            loss, *_ = paired_forward(model, batch, dtype)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        return step
    damaged = dict(batch[0], lidar=torch.cat((batch[0]["lidar"][:, :3], batch[1][:, None]), dim=1))

    @torch.inference_mode()
    def infer():
        with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
            model(batch[0], task="future")
            model(damaged, task="posterior")

    return infer


def measure(step, warmup, repeats):
    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    cuda_ms, wall_ms = [], []
    for _ in range(repeats):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start = perf_counter()
        a.record()
        step()
        b.record()
        b.synchronize()
        wall_ms.append(1000 * (perf_counter() - start))
        cuda_ms.append(a.elapsed_time(b))
    return dict(
        wall_p50_ms=float(np.median(wall_ms)), wall_p95_ms=float(np.percentile(wall_ms, 95)),
        cuda_p50_ms=float(np.median(cuda_ms)), cuda_p95_ms=float(np.percentile(cuda_ms, 95)),
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
    ), dict(cuda_ms=cuda_ms, wall_ms=wall_ms)


def trace_training(model, cpu_batch, output):
    wanted = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    activities = [kind for kind in wanted if kind in torch.profiler.supported_activities()]
    run = make_runner(model, to_cuda(cpu_batch), torch.float16, "train")
    run()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=activities) as prof:
        with torch.profiler.record_function("cpu_to_cuda"):
            resident = to_cuda(cpu_batch)
        step = make_runner(model, resident, torch.float16, "train")
        with torch.profiler.record_function("paired_cnn_training"):
            step()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(output / "cnn_trace.json"))
    table = prof.key_averages()
    sort_by = "self_device_time_total" if torch.profiler.ProfilerActivity.CUDA in activities else "self_cpu_time_total"
    (output / "cnn_operator_table.txt").write_text(table.table(sort_by=sort_by, row_limit=35), encoding="utf8")
    return [str(activity) for activity in activities]


def to_cuda(batch):
    inputs, damaged, targets, sector, _ = batch
    return frozen.to_device(inputs, "cuda"), damaged.to("cuda"), frozen.to_device(targets, "cuda"), sector.to("cuda")


def compile_trial(base, inputs, repeats):
    """Evaluate compiler availability and warmed timing on an isolated frozen copy."""
    if importlib.util.find_spec("triton") is None:
        return dict(status="unavailable", reason="Triton is absent in this Python environment")
    start = perf_counter()
    try:
        compiled = torch.compile(deepcopy(base), mode="default")
        validation = compare(deepcopy(base), compiled, inputs, torch.float16)
        duration = perf_counter() - start
        rows = []
        for mode in ("inference", "train"):
            batch = inputs if mode == "train" else tuple(
                {k: v[:1] for k, v in part.items()} if isinstance(part, dict) else part[:1] for part in inputs
            )
            for label, model in (("eager", deepcopy(base)), ("compiled", compiled)):
                model.train(mode == "train")
                step = make_runner(model, batch, torch.float16, mode)
                timings, raw = measure(step, 5, repeats)
                rows.append(dict(mode=mode, variant=label, **timings, samples=raw))
    except Exception as error:
        return dict(status="failed", reason=repr(error), seconds_before_failure=perf_counter() - start)
    return dict(status="ok", first_forward_backward_s=duration, validation=validation, rows=rows)


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    dataset = FullDataset(args.root, args.manifest, args.split, args.output / "cache",
                          args.group, 20261204, kernel=args.kernel)
    dataset.prepare_labels()
    ids = list(range(args.batch))
    cpu_batch = next(iter(frozen.loader(dataset, ids, args.batch, 0, 20261204)))
    inputs = to_cuda(cpu_batch)
    torch.manual_seed(20261204)
    base = frozen.MiniWorldModel(args.group).cuda()
    if args.weights:
        base.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    candidate = convert_conv2d_weight_memory_format(deepcopy(base), torch.channels_last)
    variants = {"eager": base, "channels_last_conv": candidate}
    rows, samples, parity = [], {}, {}
    for precision, dtype in (("fp32", None), ("amp_fp16", torch.float16)):
        parity[precision] = compare(base, candidate, inputs, dtype)
        for mode in ("inference", "train"):
            test_input = inputs if mode == "train" else tuple(
                {k: v[:1] for k, v in obj.items()} if isinstance(obj, dict) else obj[:1] for obj in inputs
            )
            batch_size = args.batch if mode == "train" else 1
            for name, original in variants.items():
                torch.cuda.empty_cache()
                model = deepcopy(original).train(mode == "train")
                step = make_runner(model, test_input, dtype, mode)
                result, timings = measure(step, 5, args.repeats)
                labels = dict(variant=name, precision=precision, mode=mode, batch=batch_size)
                rows.append({**labels, **result, "windows_per_second": 1000 * batch_size / result["wall_p50_ms"]})
                samples["_".join((precision, mode, name))] = timings
                del step, model
    with (args.output / "cnn_benchmark.csv").open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    receipt = dict(
        torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
        group=args.group, anchors=cpu_batch[-1]["anchor_token"], data=dataset.meta.name,
        scope="resident real windows; end-to-end data loading timed separately",
        model_sources=frozen.training_source_hashes(), manifest_sha256=frozen.sha(args.manifest / "inputs.jsonl"),
        weights_sha256=frozen.sha(args.weights) if args.weights else None,
        normalization="GroupNorm", compile_triton_present=importlib.util.find_spec("triton") is not None,
        validation=parity, timings=samples,
    )
    if args.trace:
        try:
            receipt["trace_activities"] = trace_training(base, cpu_batch, args.output)
        except (RuntimeError, ValueError) as error:
            receipt["trace_error"] = str(error)
    if args.try_compile:
        receipt["compile"] = compile_trial(base, inputs, args.repeats)
    frozen.write_json(args.output / "receipt.json", receipt)
    print(json.dumps({"rows": rows, "validation": parity}, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "manifest", "output", "weights", "kernel"):
        parser.add_argument("--" + name, type=Path, required=name in ("root", "manifest", "output"))
    parser.add_argument("--split", default="dev")
    parser.add_argument("--group", default="M7", choices=GROUPS)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--try-compile", action="store_true")
    args = parser.parse_args()
    if min(args.batch, args.repeats) < 1:
        parser.error("Batch and repeats must be positive")
    run(args)
