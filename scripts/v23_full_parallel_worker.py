"""Run one isolated, bounded training probe using the frozen Full CNN implementation."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
from time import monotonic, sleep, time


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "manifest", "root", "cache", "kernel", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--group", choices=("M1", "M4", "M5", "M7"), required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--epoch", type=int, default=0, help="Zero-based frozen train order")
    parser.add_argument("--start-step", type=int, default=0)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--barrier", type=Path)
    parser.add_argument("--barrier-timeout", type=float, default=600)
    parser.add_argument("--cuda-events", action="store_true")
    parser.add_argument("--gate", type=Path, help="Validate the frozen secondary admission before probing")
    cfg = parser.parse_args()
    if min(cfg.batch_size, cfg.steps) < 1 or min(cfg.workers, cfg.seed, cfg.epoch, cfg.start_step, cfg.warmup) < 0:
        parser.error("Invalid batch, worker, seed, epoch, step or warm-up budget")
    if not all(math.isfinite(x) and x > 0 for x in (cfg.learning_rate, cfg.barrier_timeout)):
        parser.error("Learning rate and barrier timeout must be finite and positive")
    if os.name != "posix" and cfg.workers:
        parser.error("Multiworker probes require the Linux training host")
    return cfg


def load_frozen(release):
    sys.path[:0] = [str(release / "scripts"), str(release / "src")]
    import train_v23_full as training
    if Path(training.__file__).resolve() != release / "scripts" / "train_v23_full.py":
        raise RuntimeError("Training module did not resolve to the supplied frozen release")
    return training


def build_read_only_dataset(cfg):
    import numpy as np
    from perception_lab.world_model.full_training_data import FullDataset

    class ReadOnlyFullDataset(FullDataset):
        def lidar(self, token, anchor, center=None):
            view = "clean" if center is None else "sector-" + float(center).hex().replace("+", "p")
            path = self.cache / token[:2] / token / (anchor + "_" + view + ".npy")
            if not path.is_file():
                raise FileNotFoundError(f"Refusing to fill a missing shared BEV cache entry: {path}")
            return np.load(path, allow_pickle=False).astype(np.float32)

        def prepare_labels(self):
            # The frozen boxes() connection uses mode=ro&immutable=1.
            if self.box_index is None or not self.box_index.is_file():
                raise FileNotFoundError(f"Refusing to build a missing shared annotation index: {self.box_index}")

    dataset = ReadOnlyFullDataset(cfg.root, cfg.manifest, "train", cfg.cache, cfg.group, cfg.seed, kernel=cfg.kernel)
    dataset.prepare_labels()
    return dataset


def wait_for_start(barrier, timeout):
    if barrier is None:
        return
    deadline = monotonic() + timeout
    while not barrier.is_file():
        if monotonic() >= deadline:
            raise TimeoutError(f"Start barrier never opened: {barrier}")
        sleep(0.025)


def probe(cfg, training):
    import numpy as np
    import torch

    if cfg.gate is not None:
        training.read_admission(cfg.manifest, cfg.gate, kernel=cfg.kernel, data_root=cfg.root)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable for the benchmark")
    device = torch.device("cuda", 0)
    dataset = build_read_only_dataset(cfg)
    start_index = cfg.start_step * cfg.batch_size
    end_index = start_index + (cfg.warmup + cfg.steps) * cfg.batch_size
    indices = training.train_order(len(dataset), cfg.seed, cfg.epoch)[start_index:end_index]
    if len(indices) != end_index - start_index:
        raise ValueError("Frozen train split does not contain the full requested window segment")
    anchors = [dataset.rows[index]["anchor"] for index in indices]
    windows_hash = hashlib.sha256("\n".join(anchors).encode()).hexdigest()
    cfg.output.joinpath("windows.txt").write_text("\n".join(anchors) + "\n", encoding="ascii")
    random.seed(cfg.seed)
    np.random.seed(cfg.seed % (2**32))
    torch.manual_seed(cfg.seed)
    model = training.MiniWorldModel(cfg.group).to(device).train()
    optimizer, scaler = training.optimizer_state(model, cfg, device)
    identity = {
        "group": cfg.group, "pid": os.getpid(), "window_ids_sha256": windows_hash,
        "batch_size": cfg.batch_size, "workers": cfg.workers, "seed": cfg.seed,
        "learning_rate": cfg.learning_rate, "epoch": cfg.epoch, "start_step": cfg.start_step,
        "release": str(cfg.release), "model_sources": training.training_source_hashes(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "device": torch.cuda.get_device_name(device),
    }
    training.write_json(cfg.output / "ready", {**identity, "timestamp": time()})
    wait_for_start(cfg.barrier, cfg.barrier_timeout)
    started_at = time()
    clock = monotonic()
    batches = iter(training.loader(dataset, indices, cfg.batch_size, cfg.workers, cfg.seed + cfg.epoch))
    events = []
    samples = 0
    total_wait = 0.0
    with (cfg.output / "steps.jsonl").open("x", encoding="utf8", buffering=1) as log:
        for step in range(cfg.warmup + cfg.steps):
            if step == cfg.warmup:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                measured_at = time()
                measure_clock = monotonic()
            batch_clock = monotonic()
            batch = next(batches)
            wait = monotonic() - batch_clock
            timed = step >= cfg.warmup
            if cfg.cuda_events and timed:
                cuda_start, cuda_end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                cuda_start.record()
            optimizer.zero_grad(set_to_none=True)
            loss, _, _, targets, _ = training.forward_loss(model, batch, device)
            if not targets["free"].any():
                raise ValueError("Free labels absent in a benchmark batch")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if cfg.cuda_events and timed:
                cuda_end.record()
                events.append((cuda_start, cuda_end))
            n = len(targets["occ"])
            value = loss.item()
            if timed:
                samples += n
                total_wait += wait
            log.write(json.dumps({
                "timestamp": time(), "step": cfg.start_step + step, "timed": timed,
                "windows": n, "loader_wait_s": wait, "wall_seconds": monotonic() - batch_clock,
                "loss": value, "allocated_bytes": torch.cuda.memory_allocated(device),
                "reserved_bytes": torch.cuda.memory_reserved(device),
            }, allow_nan=False) + "\n")
    torch.cuda.synchronize(device)
    finished_at = time()
    duration = monotonic() - measure_clock
    wall = monotonic() - clock
    performance = {
        **identity, "started_at": started_at, "measured_at": measured_at, "finished_at": finished_at,
        "duration_s": duration, "wall_seconds": wall, "windows": samples, "windows_per_second": samples / duration,
        "warmup_steps": cfg.warmup, "timed_steps": cfg.steps, "dataloader_wait_s": total_wait,
        "cuda_stream_event_s": sum(a.elapsed_time(b) for a, b in events) / 1000 if events else None,
        **training.resources(cfg.output, device),
    }
    checkpoint = {
        "identity": identity, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(), "scheduler": {"type": "constant", "learning_rate": cfg.learning_rate},
        "rng": training.rng_state(), "global_step": cfg.start_step + cfg.warmup + cfg.steps,
    }
    training.atomic_write(cfg.output / "probe.pt", lambda stream: torch.save(checkpoint, stream))
    training.write_json(cfg.output / "metrics.json", performance)


def main():
    cfg = arguments()
    cfg.release = cfg.release.resolve(strict=True)
    cfg.output.mkdir(parents=True, exist_ok=False)
    training = load_frozen(cfg.release)
    try:
        probe(cfg, training)
    except BaseException as error:
        training.write_json(cfg.output / "failure.json", {
            "group": cfg.group, "pid": os.getpid(), "timestamp": time(),
            "exception": type(error).__name__, "message": str(error),
        })
        raise


if __name__ == "__main__":
    main()
