"""Benchmark the frozen V2.4 SDPA call with its real shapes and Boolean masks."""

import argparse
from contextlib import nullcontext
import csv
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch
import warnings

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from perception_lab.world_model.v24_attention import TokenBlock


SEED = 20261207
CASE_NAMES = ("spatial", "temporal", "fusion")
BACKENDS = dict(auto=None, math="MATH", flash="FLASH_ATTENTION", efficient="EFFICIENT_ATTENTION",
                cudnn="CUDNN_ATTENTION")
TOLERANCES = {"fp16": (2e-3, 5e-3), "bf16": (1.5e-2, 3e-2)}
DTYPES = dict(fp16=torch.float16, bf16=torch.bfloat16)


def capture_call(case, batch, modalities, dtype, training, device):
    """Capture inputs from the unchanged TokenBlock, including its padded visibility mask."""
    groups, length, causal = {
        "spatial": (batch * 4 * modalities, 100, False),
        "temporal": (batch * modalities * 100, 4, True),
        "fusion": (batch * 4 * 100, 3, False),
    }[case]
    torch.manual_seed(SEED)
    model = TokenBlock().to(device).train(training)
    x = torch.randn(groups, length, 128, device=device)
    valid = torch.rand(groups, length, device=device) > .25
    # Include the all-absent repair path and a fully visible row.
    valid[0].fill_(False)
    valid[1].fill_(True)
    saved = {}
    real = F.scaled_dot_product_attention

    def intercept(q, k, v, **kwargs):
        saved.update(q=q, k=k, v=v, **kwargs)
        return real(q, k, v, **kwargs)

    with torch.no_grad(), torch.autocast("cuda", dtype=dtype), patch.object(
        F, "scaled_dot_product_attention", intercept,
    ):
        model(x, valid, causal=causal)
    return {k: v.detach() if torch.is_tensor(v) else v for k, v in saved.items()}, valid


def backend_context(name):
    if name == "auto":
        return nullcontext()
    return sdpa_kernel(getattr(SDPBackend, BACKENDS[name]))


def calculate(call, backend, backward, *, parity=False):
    q, k, v = (call[key].detach().requires_grad_(backward) for key in ("q", "k", "v"))
    with backend_context(backend), torch.set_grad_enabled(backward):
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=call["attn_mask"],
                                         dropout_p=0. if parity else call["dropout_p"])
        # Same deterministic upstream gradient across all backends. Dropout-free
        # parity isolates the kernel, while performance retains training dropout.
        gradients = torch.autograd.grad(y, (q, k, v), grad_outputs=torch.ones_like(y)) if backward else ()
    return (y.detach(), *(x.detach() for x in gradients))


def compare(reference, candidate, valid, atol, rtol):
    # Production masks invalid queries after the attention block. Compare the
    # whole underlying SDPA operation too, including the dummy-key repair row.
    result = {}
    for key, a, b in zip(("output", "dq", "dk", "dv"), reference, candidate):
        a, b = a.float(), b.float()
        err = (a - b).abs()
        result[key] = dict(max_abs=err.max().item(), rmse=err.square().mean().sqrt().item(),
                           allclose=torch.allclose(a, b, rtol=rtol, atol=atol))
        if key == "output":
            keep = valid[:, None, :, None].expand_as(err)
            result[key]["valid_max_abs"] = err[keep].max().item()
    return result


def time_cuda(run, warmup, repeats):
    for _ in range(warmup):
        run()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
    for start, end in zip(starts, ends, strict=True):
        start.record()
        run()
        end.record()
    torch.cuda.synchronize()
    values = [a.elapsed_time(b) for a, b in zip(starts, ends, strict=True)]
    return dict(samples_ms=values, median_ms=float(np.median(values)), p95_ms=float(np.percentile(values, 95)),
                allocated_before_bytes=before, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved())


def profile(run, output, traces):
    kinds = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=kinds, record_shapes=True) as prof:
        run()
        torch.cuda.synchronize()
    if traces:
        prof.export_chrome_trace(str(output))
    return sorted({event.key for event in prof.key_averages() if "attention" in event.key.lower()})


def benchmark(args, case, precision, mode):
    backward = mode == "train"
    call, valid = capture_call(case, args.batch_size, args.modalities, DTYPES[precision], backward, torch.device("cuda"))
    mask = call["attn_mask"]
    atol, rtol = TOLERANCES[precision]
    reference = calculate(call, "math", backward, parity=True)
    rows = []
    for backend, api_name in BACKENDS.items():
        row = dict(case=case, mode=mode, precision=precision, backend=backend, batch_size=args.batch_size,
                   groups=call["q"].shape[0], length=call["q"].shape[2], q_stride=list(call["q"].stride()),
                   mask_shape=list(mask.shape), mask_dtype=str(mask.dtype),
                   mask_sha256=hashlib.sha256(mask.cpu().numpy().tobytes()).hexdigest(),
                   requested_dropout=call["dropout_p"], atol=atol, rtol=rtol)
        if api_name is not None and not hasattr(SDPBackend, api_name):
            rows.append(dict(row, status="unavailable", reason=f"Torch does not expose SDPBackend.{api_name}"))
            continue
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            try:
                result = calculate(call, backend, backward, parity=True)
                row["parity"] = compare(reference, result, valid, atol, rtol)
                del result
                row["parity_pass"] = all(v["allclose"] for v in row["parity"].values())

                def run():
                    return calculate(call, backend, backward)

                finite = run()
                if not all(torch.isfinite(tensor).all().item() for tensor in finite):
                    raise FloatingPointError("Nonfinite output or gradient in the timed precision")
                del finite
                trace = args.output / f"{case}_{precision}_{mode}_{backend}.json"
                row.update(time_cuda(run, args.warmup, args.repeats))
                row["operators"] = profile(run, trace, args.traces)
                row["trace"] = trace.name if args.traces else None
                row["status"] = "ok" if row["parity_pass"] else "parity_failed"
            except torch.cuda.OutOfMemoryError as error:
                row.update(status="oom", reason=str(error))
                torch.cuda.empty_cache()
            except (FloatingPointError, RuntimeError, NotImplementedError) as error:
                row.update(status="unavailable", reason=str(error))
            row["warnings"] = list(dict.fromkeys(str(w.message) for w in captured))
        rows.append(row)
        print(case, precision, mode, backend, row["status"],
              round(row["median_ms"], 4) if "median_ms" in row else row.get("reason"), flush=True)
    return rows


def write_report(output, rows, args):
    selected = ("case", "mode", "precision", "backend", "batch_size", "groups", "length", "status", "reason",
                "requested_dropout", "median_ms", "p95_ms", "peak_allocated_bytes", "peak_reserved_bytes",
                "parity_pass", "operators", "trace")
    with (output / "attention_benchmark.csv").open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=selected, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    version = dict(torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                   capability=list(torch.cuda.get_device_capability()), seed=SEED, warmup=args.warmup,
                   repeats=args.repeats, modalities=args.modalities,
                   parity_reference="same dtype, forced math, dropout disabled")
    (output / "attention_benchmark.json").write_text(
        json.dumps(dict(environment=version, results=rows), indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--modalities", choices=(1, 3), type=int, default=3)
    p.add_argument("--cases", choices=CASE_NAMES, nargs="+", default=list(CASE_NAMES))
    p.add_argument("--warmup", type=int, default=6)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--traces", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()
    if min(args.batch_size, args.warmup, args.repeats) <= 0:
        p.error("batch size, warmup and repeats must be positive")
    if args.modalities == 1 and "fusion" in args.cases:
        p.error("The one-modality model has no cross-modal fusion")
    if not torch.cuda.is_available():
        p.error("A local CUDA environment is required")
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for case in args.cases:
        for precision in DTYPES:
            for phase in ("inference", "train"):
                results.extend(benchmark(args, case, precision, phase))
    write_report(args.output, results, args)
