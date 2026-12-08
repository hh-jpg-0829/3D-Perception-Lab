"""Trace one paired Full Transformer training step in an exclusive GPU window."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess
from time import perf_counter

from v23_full_parallel_probe import enforce, snapshot
from v23_full_parallel_worker import build_read_only_dataset, load_frozen


MANIFEST_SHA256 = "90e7dff97700fb9fdb79eed0c53f15d556b019061b24405d8d1b23056d1e64b2"


def verify_release(release):
    data = (release / "MANIFEST.sha256").read_bytes()
    if sha256(data).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Manifest differs from the frozen source manifest")
    count = 0
    for line in data.decode("utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if name.startswith(("src/", "scripts/")):
            if sha256((release / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Frozen source changed: {name}")
            count += 1
    return count


def require_idle_gpu(cache):
    state = snapshot(cache)
    enforce(state, state)
    pids = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True, timeout=5,
    ).strip()
    if pids or state["gpu_used_mib"] > 256:
        raise RuntimeError("The exclusive GPU slot is occupied")
    return state


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("release", "root", "manifest", "cache", "kernel", "cnn-queue", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--model", choices=["T1", "T2", "T3"], default="T1")
    args = p.parse_args()
    args.release = args.release.resolve(strict=True)
    choice = json.loads((args.cnn_queue / "training_choice.json").read_bytes())
    if (choice["batch"] != choice["effective_batch"] or choice["gradient_accumulation"] != 1
            or json.loads((args.cnn_queue / "queue_status.json").read_bytes())["state"] != "completed"):
        p.error("Completed CNN queue and frozen effective batch required")
    args.output.mkdir(parents=True, exist_ok=False)
    initial = require_idle_gpu(args.cache)
    verified_files = verify_release(args.release)
    training = load_frozen(args.release)
    import numpy as np
    import torch
    from train_v24_full import FullTransformer, model_sources
    from v24_full_inputs import TransformerDataset

    args.group = "M1" if args.model == "T1" else "M7"
    args.seed = choice["seed"]
    args.learning_rate = choice["learning_rate"]
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dataset = TransformerDataset.from_base(build_read_only_dataset(args), args.model)
    indices = training.train_order(len(dataset), args.seed, 0)[:choice["batch"]]
    # A CPU-loaded batch is reused twice so that the trace isolates model work and H2D.
    cpu = next(iter(training.loader(dataset, indices, len(indices), 0, args.seed)))
    enforce(require_idle_gpu(args.cache), initial)
    device = torch.device("cuda")
    model = FullTransformer(args.model).to(device).train()
    optimizer, scaler = training.optimizer_state(model, args, device)

    def step():
        optimizer.zero_grad(set_to_none=True)
        loss, _, _, targets, _ = training.forward_loss(model, cpu, device)
        if not targets["free"].any():
            raise ValueError("Free labels absent in the real batch")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        return loss

    step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    if torch.profiler.ProfilerActivity.CUDA not in torch.profiler.supported_activities():
        raise RuntimeError("CUDA profiler unavailable")
    start = perf_counter()
    with torch.profiler.profile(activities=[
        torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA,
    ], record_shapes=True) as prof:
        loss = step()
        torch.cuda.synchronize()
    elapsed = perf_counter() - start
    events = prof.key_averages()
    backends = [e.key for e in events if "scaled_dot_product" in e.key
                and e.key.startswith("aten::_") and "backward" not in e.key]
    if not backends:
        raise RuntimeError("Profiler did not capture an internal SDPA implementation")
    prof.export_chrome_trace(str(args.output / "trace.json"))
    (args.output / "operators.txt").write_text(events.table(sort_by="self_device_time_total",
                                                            row_limit=100), encoding="utf-8")
    training.write_json(args.output / "receipt.json", {
        "scope": "one warmup and one profiled real train batch, paired forwards/backward/AdamW",
        "model": args.model, "choice": choice, "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__), "autocast": str(torch.get_autocast_dtype("cuda")),
        "sources": model_sources(), "release_manifest_sha256": MANIFEST_SHA256,
        "verified_source_files": verified_files, "anchors": cpu[-1]["anchor_token"], "cache": "read-only",
        "initialization_seed": args.seed, "measured_step_loss": float(loss.detach().item()),
        "profiled_host_seconds_including_profiler": elapsed, "attention_backends": sorted(backends),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    })


if __name__ == "__main__":
    main()
