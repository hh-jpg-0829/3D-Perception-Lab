"""Measure GPU task overlap without taking ownership of the frozen training queue."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from time import monotonic, sleep, time


GIB = 1024 ** 3
MIB = 1024 ** 2
CGROUP = Path("/sys/fs/cgroup")


def fields(path):
    return dict(line.split() for line in path.read_text().splitlines())


def read_json(path):
    return json.loads(path.read_bytes()) if path.is_file() else {}


def emit(stream, event, **values):
    record = {"time": time(), "event": event, **values}
    print(json.dumps(record, allow_nan=False), file=stream, flush=True)


def snapshot(volume):
    raw = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.total,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True, timeout=5,
    ).splitlines()
    if len(raw) != 1:
        raise ValueError("This probe requires exactly one GPU")
    total, used, gpu_util = map(int, raw[0].split(","))
    mem = fields(CGROUP / "memory.stat")
    charged = int((CGROUP / "memory.current").read_text())
    limit = int((CGROUP / "memory.max").read_text())
    inactive_file = int(mem["inactive_file"])
    meminfo = next(line for line in Path("/proc/meminfo").read_text().splitlines()
                   if line.startswith("MemAvailable:"))
    available = min(int(meminfo.split()[1]) * 1024, limit - max(0, charged - inactive_file))
    disk = shutil.disk_usage(volume)
    cpu = fields(CGROUP / "cpu.stat")
    return dict(
        gpu_capacity_mib=total, gpu_used_mib=used, gpu_util_pct=gpu_util,
        memory_charge_bytes=charged, memory_limit_bytes=limit, inactive_file_bytes=inactive_file,
        effective_ram_available_bytes=available, disk_fraction=disk.used / disk.total,
        shm_available_bytes=shutil.disk_usage("/dev/shm").free,
        cpu_used_usec=int(cpu["usage_usec"]), cpu_periods=int(cpu["nr_periods"]),
        cpu_throttled_periods=int(cpu["nr_throttled"]),
        cpu_pressure=(CGROUP / "cpu.pressure").read_text().splitlines()[0],
        io_pressure=(CGROUP / "io.pressure").read_text().splitlines()[0],
        oom_kill=int(fields(CGROUP / "memory.events")["oom_kill"]),
    )


def enforce(sample, reference, min_shm_bytes=0):
    if sample["gpu_used_mib"] >= .80 * sample["gpu_capacity_mib"]:
        raise RuntimeError("GPU memory safety ceiling reached (80%)")
    if sample["effective_ram_available_bytes"] < 20 * GIB:
        raise RuntimeError("Effective RAM reserve below 20 GiB")
    if sample["disk_fraction"] >= .90:
        raise RuntimeError("Persistent volume reached 90% occupancy")
    if sample["shm_available_bytes"] < min_shm_bytes:
        raise RuntimeError("Insufficient /dev/shm for new DataLoader workers")
    if sample["oom_kill"] != reference["oom_kill"]:
        raise RuntimeError("Cgroup OOM counter advanced")


def active_step(args):
    state = read_json(args.queue / "queue_status.json")
    return state.get("state"), state.get("step")


def require_lane(args, reference):
    if args.mode == "shadow":
        if active_step(args) != ("running", "train_M4"):
            raise RuntimeError("Shadow requires the existing M4 job")
    else:
        if not (args.deploy / "exit_code").is_file():
            raise RuntimeError("Exclusive comparison requires the formal deployment to release the GPU")
        if reference["gpu_used_mib"] > 256:
            raise RuntimeError("GPU already occupied before exclusive comparison")


def training_choice(queue):
    choice = read_json(queue / "training_choice.json")
    if choice.get("batch") != choice.get("effective_batch") or choice.get("gradient_accumulation") != 1:
        raise ValueError("Unexpected frozen training choice")
    return choice


def cli_for_worker(args, choice, phase, group, barrier):
    return list(map(str, [
        sys.executable, "-Bu", Path(__file__).with_name("v23_full_parallel_worker.py"),
        "--release", args.release, "--manifest", args.manifest, "--root", args.root,
        "--cache", args.cache, "--kernel", args.kernel, "--gate", args.gate, "--group", group,
        "--output", phase / group, "--batch-size", choice["batch"], "--workers", choice["workers"],
        "--seed", choice["seed"], "--learning-rate", choice["learning_rate"], "--epoch", args.epoch,
        "--start-step", args.start_step, "--steps", args.steps, "--warmup", args.warmup,
        "--barrier", barrier, "--cuda-events",
    ]))


def stop_new_processes(children):
    for _, child, _ in children:
        if child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    for _, child, _ in children:
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()


def last_production_tick(args):
    tick = read_json(args.queue / "train_M4/progress.json")
    return {k: tick[k] for k in ("epoch", "global_step", "epoch_windows", "timestamp") if k in tick}


def run_phase(args, choice, name, groups, stream):
    phase = args.output / name
    phase.mkdir()
    barrier = phase / "go"
    started = monotonic()
    baseline = snapshot(args.cache)
    require_lane(args, baseline)
    enforce(baseline, baseline, len(groups) * choice["batch"] * (choice["workers"] + 1) * 6 * MIB)
    children = []
    try:
        for group in groups:
            command = cli_for_worker(args, choice, phase, group, barrier)
            out = (phase / (group + ".log")).open("xb")
            child = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
            children.append((group, child, out))
            emit(stream, "launch", phase=name, group=group, pid=child.pid, gpu=0, argv=command)
        while any(child.poll() is None for _, child, _ in children):
            if monotonic() - started > 600:
                raise RuntimeError("Probe reached its ten-minute safety timeout")
            sample = snapshot(args.cache)
            enforce(sample, baseline)
            for group, child, _ in children:
                if child.poll() not in (None, 0):
                    raise RuntimeError(f"{group} exited with code {child.returncode}")
            if args.mode == "shadow":
                if active_step(args) != ("running", "train_M4"):
                    raise RuntimeError("M4 left the production lane")
                sample["production"] = last_production_tick(args)
            emit(stream, "sample", phase=name, **sample)
            if not barrier.exists() and all((phase / group / "ready").is_file() for group in groups):
                barrier.touch(exist_ok=False)
                emit(stream, "release", phase=name)
            sleep(2)
        for group, child, _ in children:
            emit(stream, "exit", phase=name, group=group, pid=child.pid, code=child.returncode)
            if child.returncode != 0:
                raise RuntimeError(f"{group} exited with code {child.returncode}")
        workers = {group: read_json(phase / group / "metrics.json") for group in groups}
        if not all(workers.values()):
            raise RuntimeError("Missing successful probe metrics")
        return workers
    except BaseException as exc:
        emit(stream, "guard_stop", phase=name, reason=str(exc),
             spawned_processes=[child.pid for _, child, _ in children])
        stop_new_processes(children)
        raise
    finally:
        for _, _, out in children:
            out.close()


def decide(results):
    if "pair" not in results:
        return {"schedule": "serial", "reason": "A shadow observation does not qualify a new training schedule"}
    groups = ("M1", "M4")
    solo = {group: results["solo_" + group][group] for group in groups}
    paired = results["pair"]
    if any(
        solo[group][key] != paired[group][key]
        for group in groups
        for key in ("window_ids_sha256", "windows", "batch_size", "workers", "seed", "learning_rate")
    ):
        raise ValueError("Compared phases used different windows or training settings")
    single_seconds = sum(row["duration_s"] for row in solo.values())
    pair_start = min(row["measured_at"] for row in paired.values())
    pair_end = max(row["finished_at"] for row in paired.values())
    paired_seconds = pair_end - pair_start
    gain = single_seconds / paired_seconds - 1
    retention = {group: paired[group]["windows_per_second"] / solo[group]["windows_per_second"]
                 for group in groups}
    # The opt-in threshold favors reproducible time savings and protects the slower lane.
    use_pair = gain >= .10 and min(retention.values()) >= .90
    return dict(schedule="pair" if use_pair else "serial", makespan_gain=gain,
                serial_seconds=single_seconds, paired_seconds=paired_seconds,
                paired_windows_per_second=sum(row["windows"] for row in paired.values()) / paired_seconds,
                throughput_retention=retention, minimum_gain=.10, minimum_per_task_retention=.90)


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    choice = training_choice(args.queue)
    phases = (("shadow", ("M1",)),) if args.mode == "shadow" else (
        ("solo_M1", ("M1",)), ("solo_M4", ("M4",)), ("pair", ("M1", "M4")),
    )
    with (args.output / "dispatch.jsonl").open("x", encoding="utf8") as log:
        emit(log, "begin", mode=args.mode, at=datetime.now().astimezone().isoformat())
        result = {phase: run_phase(args, choice, phase, groups, log) for phase, groups in phases}
        decision = decide(result)
        emit(log, "decision", **decision)
        emit(log, "complete", phases=list(result))
    (args.output / "result.json").write_text(
        json.dumps({"phases": result, "decision": decision}, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("release", "manifest", "root", "cache", "kernel", "gate", "queue", "deploy", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--mode", choices=("shadow", "controlled"), required=True)
    parser.add_argument("--epoch", type=int, default=4)
    parser.add_argument("--start-step", type=int, default=200)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=20)
    options = parser.parse_args()
    if min(options.epoch, options.start_step) < 0 or min(options.steps, options.warmup) < 1:
        parser.error("Invalid fixed window range")
    main(options)
