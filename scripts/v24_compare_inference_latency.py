"""Compare frozen M1/T1 batch-one inference on identical per-scene official Val anchors."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np


SEED = 20261204
ORDER = ("M1", "T1", "T1", "M1")
WARMUP = 12


def read(path):
    return json.loads(path.read_bytes())


def write_json(path, obj):
    with path.open("x", encoding="utf8") as out:
        json.dump(obj, out, indent=2, allow_nan=False)


def save_csv(path, rows):
    with path.open("x", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def scene_sample(rows, scenes, seed=SEED):
    """Choose an anchor per declared scene by a seeded hash, independent of scores/order."""
    scenes = list(scenes)
    if not scenes or len(scenes) != len(set(scenes)):
        raise ValueError("Expected unique declared validation scenes")
    chosen, seen = {}, set()
    for row in rows:
        scene, anchor = row["scene"], row["anchor"]
        if row["split"] != "val" or anchor in seen:
            raise ValueError("Wrong split or repeated validation anchor")
        seen.add(anchor)
        priority = hashlib.sha256(f"{seed}/{scene}/{anchor}".encode()).hexdigest()
        key = (priority, anchor)
        if scene not in chosen or key < chosen[scene]:
            chosen[scene] = key
    if set(chosen) != set(scenes):
        raise ValueError("Validation scenes differ from frozen split")
    return [{"scene": s, "anchor": chosen[s][1]} for s in sorted(scenes)]


def check_paired(records, anchors):
    expected = {(r["scene"], r["anchor"]) for r in anchors}
    if len(expected) != len(anchors) or len(records) != len(ORDER) * len(expected):
        raise ValueError("Duplicate anchors or unexpected trial size")
    fingerprint = {}
    for phase, method in enumerate(ORDER):
        rows = [r for r in records if r["phase"] == phase]
        if (len(rows) != len(anchors) or {(r["scene"], r["anchor"]) for r in rows} != expected
                or any(r["method"] != method for r in rows)):
            raise ValueError(f"Unpaired inference results in phase {phase}")
        for r in rows:
            key = (r["scene"], r["anchor"])
            if fingerprint.setdefault(key, r["lidar_sha256"]) != r["lidar_sha256"]:
                raise ValueError(f"Paired LiDAR input differs for {key}")


def paths(args, method):
    group = "cnn_admitted_v1" if method == "M1" else "transformer"
    evaluation = args.run / "eval_admitted_v1"
    return (args.run / f"{group}_seed_{SEED}" / f"train_{method}" / "best.pt",
            evaluation / "frozen_candidates.json", args.run / "dataset_verified")


def check_completion(args):
    if (args.deploy / "exit_code").read_text().strip() != "0":
        raise ValueError("The formal deployment must finish successfully before profiling")
    _, freeze, _ = paths(args, "T1")
    evaluation = read(freeze.parent / "complete.json")
    proof = read(freeze)
    if evaluation["freeze_sha256"] != sha(freeze):
        raise ValueError("Official evaluation and frozen candidates disagree")
    for method in ("M1", "T1"):
        measured_key = f"{method}_{SEED}_clean"
        directory = freeze.parent / measured_key
        marker = read(directory / "complete.json")
        if (marker["proof"] != evaluation["freeze_sha256"]
                or evaluation["forecast"][measured_key] != (Path(measured_key) / marker["attempt"]).as_posix()):
            raise ValueError(f"Official clean evaluation mismatch for {method}")
        summary = directory / marker["attempt"] / "summary.json"
        info = read(summary)
        if (sha(summary) != marker["sha256"]["summary.json"] or info["split"] != "val"
                or info["method"] != method or info["intervention"] != "clean"
                or info["seed"] != SEED or info["frames"] != 5698
                or info["weight_sha256"] != proof["candidates"][method][str(SEED)]):
            raise ValueError(f"Unverified official scoring summary for {method}")
    return proof


def measure_one(view, row, model, device, api):
    """Time whole observed-input path, then independently repeat only the GPU-ready forward."""
    import torch
    t0 = perf_counter()
    obs = view.observation(row)
    t1 = perf_counter()
    batch = api.stack([obs], device)
    with torch.autocast(device.type, enabled=device.type == "cuda"):
        pred = api.probabilities(model(batch, task="future", intervention="clean"))
    api.synchronize(device)
    t2 = perf_counter()
    with torch.autocast(device.type, enabled=device.type == "cuda"):
        logits = model(batch, task="future", intervention="clean")
    api.synchronize(device)
    t3 = perf_counter()
    if pred["occ"].shape[0:2] != (1, 3) or not np.isfinite(pred["occ"]).all():
        raise ValueError("Invalid forecast produced by measured model")
    del logits
    return dict(input_prepare_ms=(t1-t0)*1000, input_to_cpu_prediction_ms=(t2-t0)*1000,
                device_ready_forward_ms=(t3-t2)*1000,
                lidar_sha256=hashlib.sha256(np.ascontiguousarray(obs["lidar"]).view(np.uint8)).hexdigest())


def load_api(args):
    from v24_profile_frozen_step import verify_release
    verify_release(args.release)
    sys.path[:0] = [str(args.release / "scripts"), str(args.release / "src")]
    import v23_full_bev_eval as api
    if Path(api.__file__).resolve() != args.release / "scripts/v23_full_bev_eval.py":
        raise RuntimeError("Evaluator did not load from the frozen deployment")
    return api


def run_phase(args):
    from types import SimpleNamespace
    from v23_full_parallel_probe import enforce, snapshot
    from v24_profile_frozen_step import require_idle_gpu
    api = load_api(args)
    import torch
    method = ORDER[args.phase]
    weights, freeze, manifest = paths(args, method)
    kernel, gate = args.run / "native/trace.so", args.run / "full_admission_v1.json"
    cfg = SimpleNamespace(method=method, seed=SEED, split="val", weights=weights, freeze=freeze,
                          manifest=manifest, root=args.data, gate=gate, kernel=kernel)
    options = api.check_frozen(cfg)

    class CachedVal(api.FullDataset):
        def raw_points(self, token):
            raise FileNotFoundError(f"Refusing to create a missing shared BEV entry for {token}")

    ds = CachedVal(args.data, manifest, "val", args.cache, "M1", SEED, kernel=kernel)
    with (args.output / "windows.csv").open(encoding="utf8") as stream:
        roster = list(csv.DictReader(stream))
    if len(ds.rows) != 5698 or scene_sample(ds.rows, ds.allowed_scenes) != roster:
        raise ValueError("Frozen validation windows differ between timing phases")
    by_anchor = {r["anchor"]: r for r in ds.rows}
    if args.phase >= 2:
        roster.reverse()
    guard = require_idle_gpu(args.cache)
    device = torch.device("cuda:0")
    model, view = api.load_model_views(method, weights, device, ds, **options)
    parameters = sum(p.numel() for p in model.parameters())
    timings = []
    with torch.inference_mode():
        # Warm the same clean BEV entries for both processes and count neither initial
        # model setup nor disk cache population as steady-state prediction latency.
        for entry in roster:
            view.observation(by_anchor[entry["anchor"]])
        for entry in roster[:WARMUP]:
            measure_one(view, by_anchor[entry["anchor"]], model, device, api)
        torch.cuda.reset_peak_memory_stats(device)
        resident = torch.cuda.memory_allocated(device)
        for index, entry in enumerate(roster):
            if index % 25 == 0:
                enforce(snapshot(args.cache), guard)
            result = measure_one(view, by_anchor[entry["anchor"]], model, device, api)
            timings.append(dict(phase=args.phase, method=method, **entry, **result))
    save_csv(args.output / f"phase_{args.phase}.csv", timings)
    write_json(args.output / f"phase_{args.phase}.json", dict(
        method=method, parameters=parameters, pytorch=str(torch.__version__),
        cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
        torch_threads=torch.get_num_threads(), torch_interop_threads=torch.get_num_interop_threads(),
        environment_threads={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        autocast_dtype=str(torch.get_autocast_dtype("cuda")), weight_sha256=sha(weights),
        model_resident_bytes=resident, peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(device)))


def main(args):
    from v24_profile_frozen_step import require_idle_gpu, verify_release
    require_idle_gpu(args.cache)
    verify_release(args.release)
    frozen = check_completion(args)
    if args.phase is not None:
        run_phase(args)
        return
    _, freeze, manifest = paths(args, "M1")
    with (manifest / "inputs.jsonl").open(encoding="utf8") as f:
        rows = [row for line in f if (row := json.loads(line))["split"] == "val"]
    anchors = scene_sample(rows, read(manifest / "split.json")["val"])
    if len(rows) != 5698 or len(anchors) != 150:
        raise ValueError("Expected all 5,698 validation anchors and all 150 official scenes")
    args.output.mkdir(parents=True, exist_ok=False)
    save_csv(args.output / "windows.csv", anchors)
    protocol = dict(seed=SEED, batch_size=1, intervention="clean", split="val", task="future",
                    full_validation_windows=len(rows), measured_scenes=len(anchors),
                    warmup_per_phase=WARMUP, process_order=list(ORDER), warm_bev_cache=True,
                    release_manifest_sha256=sha(args.release / "MANIFEST.sha256"),
                    benchmark_sha256=sha(Path(__file__)), evaluation_freeze_sha256=sha(freeze),
                    windows_sha256=sha(args.output / "windows.csv"),
                    precision="Same automatic GPU autocast as official v23_full_bev_eval.py",
                    sampling="Minimum SHA-256 of seed/scene/anchor for each official scene",
                    inference="Single clean future forward for offsets +2,+6,+10. Model-only synchronized host wall measures GPU-ready input to GPU logits. End-to-end measures four cached LiDAR views and timestamps as applicable, stack, H2D, forward and probabilities on CPU; excludes truth/scoring and cold preprocessing.")
    write_json(args.output / "protocol.json", protocol)
    results, receipts = [], []
    for phase, method in enumerate(ORDER):
        # Separate processes keep the other model's weights and allocator out of
        # the memory measurement. AB then BA balances model and traversal order.
        with (args.output / f"phase_{phase}.log").open("xb") as log:
            subprocess.run([sys.executable, "-Bu", str(Path(__file__).resolve()), *sys.argv[1:],
                            "--phase", str(phase)], stdin=subprocess.DEVNULL, stdout=log,
                           stderr=subprocess.STDOUT, timeout=600, check=True)
        with (args.output / f"phase_{phase}.csv").open(encoding="utf8") as stream:
            results.extend(dict(r, phase=int(r["phase"])) for r in csv.DictReader(stream))
        receipts.append(read(args.output / f"phase_{phase}.json"))
    check_paired(results, anchors)
    save_csv(args.output / "latency.csv", results)
    summary = {}
    for method in ("M1", "T1"):
        measurements = [r for r in results if r["method"] == method]
        runs = [r for r in receipts if r["method"] == method]
        if len({(r["parameters"], r["weight_sha256"], r["gpu"], r["pytorch"], r["autocast_dtype"]) for r in runs}) != 1:
            raise ValueError("Model or platform identity differs between repeated trials")
        stats = {}
        for field in ("input_prepare_ms", "input_to_cpu_prediction_ms", "device_ready_forward_ms"):
            ms = np.asarray([float(r[field]) for r in measurements])
            if not np.isfinite(ms).all() or not np.all(ms > 0):
                raise ValueError(f"Invalid timing for {method}: {field}")
            stats[field] = dict(mean=float(ms.mean()),p50=float(np.percentile(ms,50)),
                                p95=float(np.percentile(ms,95)),windows_s=1000/float(ms.mean()))
        summary[method] = dict(parameters=runs[0]["parameters"], best_epoch=frozen["checkpoint_proof"][f"{method}/{SEED}"]["best_epoch"],
                               max_peak_allocated_bytes=max(r["peak_allocated_bytes"] for r in runs),
                               max_peak_reserved_bytes=max(r["peak_reserved_bytes"] for r in runs),
                               anchor_count=len(anchors), samples=len(measurements), time=stats,
                               weight_sha256=runs[0]["weight_sha256"], runs=runs)
    write_json(args.output / "summary.json", dict(
        methods=summary, best_sha256={k: v["weight_sha256"] for k,v in summary.items()},
        raw_sha256=sha(args.output/"latency.csv"), protocol_sha256=sha(args.output/"protocol.json")))
    render_report(args.output / "report.md", summary)


def render_report(path, methods):
    lines = ["# M1 与 T1 的 Batch=1 未来占据推理成本", "",
             "取官方 Val 的每个场景一个预先确定的锚点。M1 和 T1 均从已冻结的最佳权重加载，在独立进程中执行两遍，每遍先预热 12 次。四个进程依次运行 M1、T1、T1、M1。", "",
             "|模型|最佳轮次|参数量|锚点数|计时次数|峰值分配 MiB|峰值保留 MiB|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for model, d in methods.items():
        lines.append(f"|{model}|{d['best_epoch']}|{d['parameters']:,}|{d['anchor_count']}|{d['samples']}|"
                     f"{d['max_peak_allocated_bytes']/2**20:.2f}|{d['max_peak_reserved_bytes']/2**20:.2f}|")
    lines.extend(["", "显存为预热后单进程 PyTorch allocator 峰值，包含该模型权重和输入，覆盖两个计时路径。整卡驱动开销和其他进程显存另计。", "",
                  "|模型|计时范围|均值 ms|中位数 ms|P95 ms|窗口/秒|", "|---|---|---:|---:|---:|---:|"])
    for model, d in methods.items():
        for key, label in (("input_prepare_ms","热缓存 CPU 准备"), ("device_ready_forward_ms","GPU 输入至未来 logits，同步墙钟"),
                           ("input_to_cpu_prediction_ms","热缓存输入至主机预测概率，含组批和双向传输")):
            t = d["time"][key]
            lines.append(f"|{model}|{label}|{t['mean']:.3f}|{t['p50']:.3f}|{t['p95']:.3f}|{t['windows_s']:.2f}|")
    lines.extend(["", "各计时路径覆盖 +2、+6、+10 扫的单次未来预测。未来预测和当前缺损恢复的双头时延由冻结评分器在全部 5,698 个 Val 窗口上单独给出。时间单位为毫秒，吞吐按均值倒数计算。场景间等权，每个场景内固定取一个锚点。", "",
                  "[计时协议](protocol.json) · [锚点清单](windows.csv) · [逐窗实测](latency.csv) · [权重与汇总](summary.json)"])
    with path.open("x", encoding="utf8") as stream:
        stream.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("release","run","data","cache","deploy","output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--phase", type=int, choices=range(len(ORDER)), help=argparse.SUPPRESS)
    parsed = parser.parse_args()
    for field in ("release","run","data","cache","deploy"):
        setattr(parsed, field, getattr(parsed,field).resolve(strict=True))
    parsed.output=parsed.output.resolve()
    main(parsed)
