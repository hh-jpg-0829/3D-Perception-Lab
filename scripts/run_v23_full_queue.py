"""Run four CNN smoke tests, select a common profiled batch and train one seed sequentially."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
from time import monotonic, sleep

from train_v23_full import disk_guard, exclusive_run, read_admission, sha, write_json


GROUPS = ("M1", "M4", "M5", "M7")
SCRIPT = Path(__file__).with_name("train_v23_full.py")


def memory_status():
    root = Path("/sys/fs/cgroup")
    if not (root/"memory.max").is_file():
        return {}
    limit = (root/"memory.max").read_text().strip()
    if not limit.isdecimal():
        return {}
    current = int((root/"memory.current").read_text())
    stat = dict(line.split() for line in (root/"memory.stat").read_text().splitlines())
    return {"current_bytes":current,"working_bytes":max(0,current-int(stat.get("inactive_file",0))),
            "limit_bytes":int(limit)}


def best_worker(profiles):
    ok = [(worker, row) for worker, rows in profiles.items() for row in rows
          if row["status"]=="ok" and row["batch"]==4]
    if not ok:
        raise RuntimeError("No viable worker configuration for M7 at batch 4")
    return max(ok, key=lambda pair:(pair[1]["windows_per_second"],-pair[0]))[0]


def common_batch(profiles):
    """Maximise the slowest group's fraction of its best observed throughput."""
    speeds = {}
    for group in GROUPS:
        speeds[group] = {r["batch"]:r["windows_per_second"] for r in profiles[group]
                         if r["status"]=="ok" and (not r.get("gpu_total_bytes") or
                             r["peak_reserved_bytes"] < .90*r["gpu_total_bytes"])}
    common = set.intersection(*(set(v) for v in speeds.values()))
    if not common:
        raise RuntimeError("No feasible common profiled batch size for all groups")
    scores = {bs:min(speeds[g][bs]/max(speeds[g].values()) for g in GROUPS) for bs in common}
    return max(scores,key=lambda bs:(scores[bs],-bs))


def next_worker_trial(previous, requested, profiles, peaks, memory, shm_free):
    """Use timed loader wait and measured cgroup working sets before adding workers."""
    row=next((r for r in profiles[previous] if r.get("status")=="ok"),None)
    if not row:
        return dict(try_workers=False,reason="preceding probe unavailable")
    elapsed=row["batch"]*row["timed_steps"]/row["windows_per_second"]
    wait=row["dataloader_wait_s"]/elapsed
    if wait<=.25:
        return dict(try_workers=False,reason="loader wait at or below 25%",loader_wait_fraction=wait)
    if previous>2:
        initial=next((r for r in profiles[2] if r.get("status")=="ok"),None)
        if not initial or row["windows_per_second"]<=initial["windows_per_second"]:
            return dict(try_workers=False,reason="four workers did not improve measured throughput",loader_wait_fraction=wait)
    need_shm=(requested+1)*4*6*1024**2
    if not memory or not peaks.get(0) or not peaks.get(previous):
        return dict(try_workers=False,reason="cgroup peak/limit unavailable",loader_wait_fraction=wait)
    base=peaks[0]
    # Include at least 512 MiB per additional worker even if file-cache eviction
    # makes consecutive measured working sets appear identical.
    marginal=max((peaks[previous]-base)/previous,512*1024**2)
    estimate=max(peaks[previous],memory["working_bytes"])+(requested-previous)*marginal
    fits=estimate<.85*memory["limit_bytes"] and shm_free>=need_shm
    return dict(try_workers=bool(fits),reason="I/O wait with memory headroom" if fits else "insufficient memory headroom",
                loader_wait_fraction=wait,required_shared_bytes=need_shm,estimated_working_bytes=int(estimate))


def run_step(args, name, mode, group, workers, batch=4, smoke=None, worker_probe=False):
    directory = args.run_root/name
    cmd = [sys.executable,"-B",str(SCRIPT),"--manifest",str(args.manifest),"--gate",str(args.gate),
           "--cache-root",str(args.cache_root),"--data-root",str(args.data_root),"--run-dir",str(directory),
           "--kernel",str(args.kernel),"--group",group,"--mode",mode,"--device",args.device,
           "--workers",str(workers),"--batch-size",str(batch),"--probe-steps",str(args.probe_steps),
           "--seed",str(args.seed),"--epochs",str(args.epochs),"--checkpoint-steps",str(args.checkpoint_steps)]
    if smoke:
        cmd += ["--smoke-run",str(smoke)]
    if worker_probe:
        cmd.append("--probe-worker")
    if directory.exists():
        cmd.append("--resume")
    marker = directory/"queue_complete.json"
    recipe = [w for w in cmd if w != "--resume"]
    if marker.is_file():
        previous = json.loads(marker.read_bytes())
        if previous["command"] != recipe or any(sha(directory/k)!=v for k,v in previous["outputs"].items()):
            raise ValueError(f"Previously completed step changed: {name}")
        return directory
    disk_guard(args.cache_root,args.run_root)
    line = dict(step=name,state="running",command=recipe,timestamp=datetime.now(timezone.utc).isoformat())
    write_json(args.run_root/"queue_status.json",line)
    print(json.dumps(line),flush=True)
    log = args.run_root/(name+".log")
    peak = 0
    next_report = monotonic()
    with log.open("ab") as output:
        process = subprocess.Popen(cmd,stdout=output,stderr=subprocess.STDOUT)
        try:
            while process.poll() is None:
                mem = memory_status()
                peak = max(peak,mem.get("working_bytes",0))
                if mem and mem["working_bytes"] > .93*mem["limit_bytes"]:
                    raise MemoryError(f"Working set exceeds 93% of cgroup limit: {mem}")
                if monotonic()>=next_report:
                    current = dict(line,memory=mem,peak_working_bytes=peak,timestamp=datetime.now(timezone.utc).isoformat())
                    progress = directory/"progress.json"
                    if progress.is_file():
                        current["training_progress"] = json.loads(progress.read_bytes())
                    write_json(args.run_root/"queue_status.json",current)
                    next_report=monotonic()+60
                sleep(3)
        except BaseException:
            if process.poll() is None:
                if os.name == "posix":
                    process.send_signal(signal.SIGINT)
                else:
                    process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise
    if process.returncode != 0:
        raise RuntimeError(f"{name} stopped with exit {process.returncode}; see {log}")
    files = ("batch_probe.json","probe_done.json") if mode=="probe" else ("epochs.json","latest.pt","best.pt")
    result = dict(command=recipe,outputs={k:sha(directory/k) for k in files},
                  peak_cgroup_working_bytes=peak,latest_timestamp=datetime.now(timezone.utc).isoformat())
    write_json(marker,result)
    return directory


def queue(args):
    run=args.run_root
    # Identity blocks accidental reuse of completed trials across manifests, configurations or code versions.
    folder = SCRIPT.resolve().parents[1]/"src"/"perception_lab"/"world_model"
    sources = [SCRIPT,Path(__file__),*(folder/name for name in
               ("mini_model.py","mini_geometry.py","full_training_data.py","full_box_labels.py","mini_data.py",
                "wm21_observation.py","wm21_observation.cpp"))]
    identity = dict(manifest=read_admission(args.manifest,args.gate,kernel=args.kernel,data_root=args.data_root),
                    sha256={p.name:sha(p) for p in sources},
                    gate=sha(args.gate),kernel=sha(args.kernel),config={k:str(v) for k,v in vars(args).items()})
    identity_file = run/"queue_protocol.json"
    if identity_file.exists():
        if json.loads(identity_file.read_bytes())!=identity:
            raise ValueError("Queue identity changed; use a new output directory")
    else:
        write_json(identity_file,identity)
    initial_workers=2
    if os.name=="posix" and Path("/dev/shm").exists() and shutil.disk_usage("/dev/shm").free < 72*1024**2:
        initial_workers=0
    smoke={group:run_step(args,"smoke_"+group,"smoke",group,initial_workers) for group in GROUPS}
    worker_data={}
    peaks={}
    decisions={}
    for workers in (2,0,4,8):
        if workers>2:
            shm_free=shutil.disk_usage("/dev/shm").free if os.name=="posix" and Path("/dev/shm").is_dir() else 0
            decision_path=run/f"worker_{workers}_decision.json"
            if decision_path.exists():
                decision=json.loads(decision_path.read_bytes())
            else:
                decision=next_worker_trial(workers//2,workers,worker_data,peaks,memory_status(),shm_free)
                write_json(decision_path,decision)
            decisions[workers]=decision
            if not decision["try_workers"]:
                break
        trial=run_step(args,f"workers_{workers}","probe","M7",workers,worker_probe=True)
        worker_data[workers]=json.loads((trial/"batch_probe.json").read_bytes())
        peaks[workers]=json.loads((trial/"queue_complete.json").read_bytes())["peak_cgroup_working_bytes"]
    workers=best_worker(worker_data)
    profiles={}
    for group in GROUPS:
        trial=run_step(args,"profile_"+group,"probe",group,workers)
        profiles[group]=json.loads((trial/"batch_probe.json").read_bytes())
    batch=common_batch(profiles)
    write_json(run/"training_choice.json",dict(batch=batch,workers=workers,reference_batch=4,
               effective_batch=batch,learning_rate=.001,gradient_accumulation=1,epochs=args.epochs,
               groups=GROUPS,seed=args.seed,worker_trials=worker_data,optional_worker_decisions=decisions,
               measured_cgroup_working_set_peaks=peaks,group_trials=profiles,
               rule="common batch maximizing worst-group relative throughput; <90% peak reserved VRAM; smaller ties"))
    for group in GROUPS:
        run_step(args,"train_"+group,"train",group,workers,batch=batch,smoke=smoke[group])
    write_json(run/"queue_status.json",dict(state="completed",groups=GROUPS,seed=args.seed,epochs=args.epochs))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("data-root","manifest","gate","cache-root","run-root","kernel"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--seed",type=int,default=20261204)
    parser.add_argument("--epochs",type=int,default=10)
    parser.add_argument("--probe-steps",type=int,default=5)
    parser.add_argument("--checkpoint-steps",type=int,default=100)
    args=parser.parse_args()
    args.cache_root.mkdir(exist_ok=True,parents=True)
    args.run_root.mkdir(exist_ok=True,parents=True)
    with exclusive_run(args.run_root):
        try:
            queue(args)
        except BaseException as exc:
            write_json(args.run_root/"queue_error.json",dict(error=type(exc).__name__,message=str(exc),
                      timestamp=datetime.now(timezone.utc).isoformat()))
            raise


if __name__=="__main__":
    main()
