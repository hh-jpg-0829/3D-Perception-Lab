"""Train or profile the frozen four-group CNN on nuScenes Full train/development scenes."""
import argparse
from contextlib import contextmanager
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
from time import perf_counter, time
from uuid import uuid4

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from perception_lab.world_model.mini_model import MiniWorldModel, model_loss
from perception_lab.world_model.full_gate_identity import source_hashes
from v23_full_admission import read_admission

MEMBERS = ("inputs.jsonl", "targets.jsonl", "sensors.jsonl", "split.json", "audit.json")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def legacy_gate_identity(manifest, gate):
    """Check archived strict gate reports; the training CLI requires a secondary admission."""
    data = json.loads(gate.read_bytes())
    if data.get("passed") is not True or data.get("dataset_version") != "v1.0-trainval":
        raise ValueError("Full-data supervision gate has not passed")
    hashes = {name: sha(manifest / name) for name in MEMBERS}
    if data.get("manifest_sha256") != hashes["inputs.jsonl"] or hashes != data.get("files_sha256"):
        raise ValueError("Full gate and manifest fingerprints differ")
    audit = json.loads((manifest / "audit.json").read_bytes())
    if audit.get("dataset") != "v1.0-trainval" or audit.get("payload_size_verified") is not True:
        raise ValueError("Full trainval file verification is required")
    if data.get("sources_sha256") != source_hashes():
        raise ValueError("Full supervision source fingerprint differs")
    return hashes


def atomic_write(path, writer):
    temp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        with temp.open("xb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def write_json(path, value):
    atomic_write(path, lambda f: f.write(json.dumps(value, indent=2, allow_nan=False).encode()))


@contextmanager
def exclusive_run(directory):
    lock = (directory / ".run.lock").open("a+b")
    try:
        if os.name == "nt":
            import msvcrt
            if lock.tell() == 0:
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        lock.close()


def training_source_hashes():
    model_dir = ROOT / "src/perception_lab/world_model"
    paths = [Path(__file__), *(model_dir / name for name in (
        "full_training_data.py", "full_box_labels.py", "mini_data.py", "mini_geometry.py",
        "mini_model.py", "wm21_observation.py", "wm21_observation.cpp",
    ))]
    return {path.name: sha(path) for path in paths}


def resources(path, device):
    disk = shutil.disk_usage(path)
    result = dict(disk_fraction=disk.used / disk.total, disk_free_bytes=disk.free)
    try:
        import psutil
        result.update(cpu_percent=psutil.cpu_percent(), ram_used_bytes=psutil.virtual_memory().used,
                      process_rss_bytes=psutil.Process().memory_info().rss)
    except ImportError:
        pass
    for label, filename in (("cgroup_current_bytes","memory.current"),("cgroup_limit_bytes","memory.max"),
                            ("cgroup_peak_bytes","memory.peak")):
        file = Path("/sys/fs/cgroup") / filename
        if os.name != "nt" and file.is_file():
            value = file.read_text().strip()
            if value.isdecimal():
                result[label] = int(value)
    if device.type == "cuda":
        result.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                      gpu_total_bytes=torch.cuda.get_device_properties(device).total_memory)
        try:
            result["gpu_utilization_percent"] = torch.cuda.utilization(device)
        except (RuntimeError, ModuleNotFoundError, ImportError, AttributeError):
            pass
    return result


_warned_volumes = set()


def disk_guard(*paths):
    for path in paths:
        used = shutil.disk_usage(path)
        if used.used / used.total >= .90:
            raise RuntimeError(f"Disk at {used.used/used.total:.2%}, suspending cache-producing batches on {path}")
        if used.used / used.total >= .85 and path not in _warned_volumes:
            _warned_volumes.add(path)
            print(f"Disk at {used.used/used.total:.2%} on {path}", flush=True)


def rng_state():
    np_state = np.random.get_state()
    return dict(python=random.getstate(),
                numpy=[np_state[0], np_state[1].tolist(), *np_state[2:]],
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state["python"])
    method, keys, *tail = state["numpy"]
    np.random.set_state((method, np.asarray(keys, dtype=np.uint32), *tail))
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def train_order(size, seed, epoch):
    return np.random.default_rng(seed + epoch).permutation(size).tolist()


def loader(dataset, indices, batch_size, workers, seed):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(Subset(dataset, indices), batch_size=batch_size, num_workers=workers,
                      generator=generator, pin_memory=False, shuffle=False,
                      prefetch_factor=1 if workers else None)


def to_device(inputs, device):
    return {key: tensor.to(device) for key, tensor in inputs.items()}


def forward_loss(model, batch, device):
    observations, damaged, truth, sector, _ = batch
    observations = to_device(observations, device)
    truth = to_device(truth, device)
    sector = sector.to(device).bool()
    recovery_in = dict(observations)
    recovery_in["lidar"] = torch.cat((observations["lidar"][:, :3], damaged.to(device)[:, None]), dim=1)
    with torch.autocast(device.type, enabled=device.type == "cuda"):
        future = model(observations, task="future")
        posterior = model(recovery_in, task="posterior")
        loss = model_loss(future, truth, task="future") + model_loss(posterior, truth, task="posterior", sector=sector)
    if not torch.isfinite(loss).item():
        raise FloatingPointError("Non-finite loss")
    return loss, posterior, future, truth, sector


def add_counts(counts, posterior, future, targets, sector):
    scores = torch.cat((posterior["occ"], future["occ"]), dim=1) >= 0
    motion = torch.cat((posterior["dynamic"], future["dynamic"]), dim=1) >= 0
    occ, free = targets["occ"].bool(), targets["free"].bool()
    domain = torch.ones_like(occ)
    domain[:, 0] = sector
    known = (occ | free) & domain
    dyn_domain = known & targets["annotated"][:, :, None, None].bool() & targets["box_valid"].bool()
    dyn = targets["dynamic"].bool() & occ
    masks = {"occ": (scores, occ, known), "free": (~scores, free, known), "dynamic": (motion, dyn, dyn_domain),
             "whole_echo": (scores, occ, domain)}
    for name, (prediction, reference, support) in masks.items():
        vals = torch.stack([(v & support).sum(dim=(0,2,3)) for v in
                            (prediction & reference, prediction & ~reference, ~prediction & reference)])
        counts[name] += vals.cpu().numpy()


def validation(model, batches, device, guard=lambda: None):
    counts = {name: np.zeros((3,4), np.int64) for name in ("occ","free","dynamic","whole_echo")}
    total = 0.
    size = 0
    model.eval()
    with torch.inference_mode():
        iterator = iter(batches)
        for _ in range(len(batches)):
            guard()
            batch = next(iterator)
            loss, posterior, future, targets, sector = forward_loss(model, batch, device)
            n = len(sector)
            total += loss.item() * n
            size += n
            add_counts(counts, posterior, future, targets, sector)
    if not size:
        raise ValueError("Empty development set")
    metrics = {}
    for name, (tp, fp, fn) in counts.items():
        mult = 2 if name == "dynamic" else 1
        metrics[name] = [float(mult*t / (mult*t+p+n)) if mult*t+p+n else None for t,p,n in zip(tp,fp,fn)]
    if any(v is None for v in metrics["occ"]) or np.any(counts["free"][0]+counts["free"][2] == 0):
        raise ValueError("Development supervision has missing occupied/free labels")
    if np.any(counts["free"][0] + counts["free"][1] == 0):
        raise RuntimeError("All-occupied prediction on known development cells in a horizon")
    return dict(loss=total / size, windows=size, selection_score=float(np.mean(metrics["occ"])),
                known_occ_iou=metrics["occ"], known_free_iou=metrics["free"], dynamic_f1=metrics["dynamic"],
                echo_iou=metrics["whole_echo"], counts={k:v.tolist() for k,v in counts.items()},
                offsets=[0,2,6,10], coverage="offset 0 damaged sector; future offsets full grid")


def optimizer_state(model, args, device):
    opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type=="cuda")
    return opt, scaler


def profile(args, dataset, device):
    sizes = [4] if args.probe_worker else [4,8,16,32,64] + ([128] if args.probe_128 else [])
    result_path = args.run_dir / "batch_probe.json"
    results = json.loads(result_path.read_bytes()) if args.resume and result_path.is_file() else []
    for bs in sizes:
        if any(r["batch"]==bs for r in results):
            continue
        if len(dataset) < bs * (args.probe_steps + 1):
            results.append(dict(batch=bs, status="insufficient_train_windows"))
            continue
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        if os.name != "nt" and args.workers and Path("/dev/shm").is_dir():
            # Largest uncompressed Full sample includes four lidar/radar sweeps,
            # image tensors, targets and current damage. Each worker prefetches one.
            required = bs * (args.workers+1) * 6 * 1024**2
            if shutil.disk_usage("/dev/shm").free < required:
                results.append(dict(batch=bs,status="insufficient_shared_memory",required_shm_bytes=required))
                continue
        model = MiniWorldModel(args.group).to(device)
        opt, scaler = optimizer_state(model,args,device)
        try:
            ids = train_order(len(dataset), args.seed, 0)[:bs*(args.probe_steps+1)]
            if args.probe_worker:
                # Match cache state across separately timed DataLoader configurations.
                for batch in loader(dataset,ids,bs,args.workers,args.seed):
                    disk_guard(args.cache_root,args.run_dir)
                    del batch
            it = iter(loader(dataset,ids,bs,args.workers,args.seed))
            data_seconds = 0.
            elapsed = 0.
            for step in range(args.probe_steps+1):
                disk_guard(args.cache_root, args.run_dir)
                start = perf_counter()
                batch = next(it)
                wait = perf_counter() - start
                opt.zero_grad(set_to_none=True)
                loss, *_ = forward_loss(model,batch,device)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                del loss, _, batch
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                if step:
                    data_seconds += wait
                    elapsed += perf_counter() - start
            results.append(dict(batch=bs,status="ok",windows_per_second=bs*args.probe_steps/elapsed,
                                dataloader_wait_s=data_seconds, timed_steps=args.probe_steps, **resources(args.cache_root,device)))
        except torch.OutOfMemoryError:
            results.append(dict(batch=bs,status="oom"))
        finally:
            if 'it' in locals():
                del it
            del model,opt,scaler
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        write_json(args.run_dir / "batch_probe.json",results)
    write_json(args.run_dir / "batch_probe.json",results)


def run_training(model, train, dev, args, device, identity):
    path = args.run_dir / "latest.pt"
    opt, scaler = optimizer_state(model,args,device)
    state = dict(identity=identity, run_id=args.run_dir.name, epoch=0,cursor=0,global_step=0,
                 scheduler={"type":"constant","learning_rate":args.learning_rate}, seed=args.seed,
                 epoch_loss_sum=0., best_score=-1., history=[], completed=False)

    def save():
        state.update(model=model.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),rng=rng_state())
        atomic_write(path,lambda stream:torch.save(state,stream))

    if args.resume and path.is_file():
        loaded = torch.load(path,map_location="cpu",weights_only=True)
        if loaded["identity"] != identity or loaded["run_id"] != args.run_dir.name:
            raise ValueError("Checkpoint configuration, source, or run ID differs")
        state = loaded
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        restore_rng(state["rng"])
        if state["completed"]:
            write_json(args.run_dir/"epochs.json",state["history"])
            return
    elif path.exists():
        raise FileExistsError(f"{path} exists; use --resume")
    else:
        save()

    for epoch in range(state["epoch"], args.epochs):
        ids = train_order(len(train),args.seed,epoch)
        start = perf_counter()
        last_checkpoint = start
        initial_cursor = state["cursor"]
        wait = 0.
        batches = iter(loader(train,ids[state["cursor"]:],args.batch_size,args.workers,args.seed+epoch))
        model.train()
        while state["cursor"] < len(train):
            try:
                disk_guard(args.run_dir,args.cache_root)
            except RuntimeError:
                save()
                raise
            t = perf_counter()
            batch = next(batches)
            wait += perf_counter()-t
            opt.zero_grad(set_to_none=True)
            loss, _, _, targets, _ = forward_loss(model,batch,device)
            if not targets["free"].any():
                raise ValueError("Free labels absent in training batch")
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            n = len(targets["occ"])
            state["cursor"] += n
            state["global_step"] += 1
            state["epoch_loss_sum"] += loss.item() * n
            if state["global_step"] % args.checkpoint_steps == 0 or perf_counter()-last_checkpoint >= 900:
                save()
                last_checkpoint = perf_counter()
                progress=dict(epoch=epoch+1,global_step=state["global_step"],epoch_windows=state["cursor"],
                              total_windows=len(train),mean_train_loss=state["epoch_loss_sum"]/state["cursor"],
                              last_validation=state["history"][-1]["development"] if state["history"] else None,
                              timestamp=time(),**resources(args.cache_root,device))
                write_json(args.run_dir/"progress.json",progress)
                print(json.dumps(progress),flush=True)
        train_time = perf_counter()-start
        del batches
        save()
        score = validation(model,loader(dev,range(len(dev)),args.batch_size,args.workers,args.seed),device,
                           guard=lambda:disk_guard(args.cache_root,args.run_dir))
        duration = perf_counter()-start
        record = dict(epoch=epoch+1,global_step=state["global_step"],train_loss=state["epoch_loss_sum"]/len(train),
                      development=score,seconds_this_process=duration,dataloader_wait_s=wait,
                      train_seconds_this_process=train_time, train_windows_this_process=len(train)-initial_cursor,
                      windows_per_second_this_process=(len(train)-initial_cursor)/train_time,
                      learning_rate=opt.param_groups[0]["lr"],timestamp=time(),**resources(args.cache_root,device))
        if score["selection_score"] > state["best_score"]:
            state["best_score"] = score["selection_score"]
            atomic_write(args.run_dir/"best.pt", lambda stream:torch.save(model.state_dict(),stream))
        state["history"].append(record)
        state.update(epoch=epoch+1, cursor=0,epoch_loss_sum=0.,completed=epoch+1==args.epochs)
        save()
        write_json(args.run_dir/"epochs.json",state["history"])
        print(json.dumps(record),flush=True)


def verified_smoke(directory, identity):
    protocol = json.loads((directory / "protocol.json").read_bytes())
    old_config, new_config = protocol["config"], identity["config"]
    if old_config["mode"] != "smoke" or any(old_config[k] != new_config[k] for k in
            ("group", "device", "data_root", "manifest", "learning_rate")):
        raise ValueError("Smoke run used different inputs, model or execution settings")
    for k in ("manifest", "sources", "kernel", "gate", "torch_version"):
        if protocol[k] != identity[k]:
            raise ValueError("Smoke run fingerprint differs")
    saved = torch.load(directory / "latest.pt", map_location="cpu", weights_only=True)
    if (saved["identity"] != protocol or not saved["completed"] or saved["epoch"] != 1
            or saved["global_step"] < 1 or not saved["history"]):
        raise ValueError("Incomplete or mismatched Full smoke checkpoint")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","gate","cache-root","data-root","run-dir"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--group", choices=["M1","M4","M5","M7"],required=True)
    p.add_argument("--mode", choices=["smoke","probe","train"],required=True)
    p.add_argument("--seed", type=int, default=20261204)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", choices=("cpu","cuda"),default="cuda")
    p.add_argument("--kernel", type=Path, required=True)
    p.add_argument("--smoke-run", type=Path, help="Completed matching Full smoke run required for formal training")
    p.add_argument("--epochs", type=int,default=10)
    p.add_argument("--batch-size", type=int,default=4)
    p.add_argument("--learning-rate", type=float,default=.001)
    p.add_argument("--probe-steps",type=int,default=5)
    p.add_argument("--probe-128",action="store_true")
    p.add_argument("--probe-worker",action="store_true",help="Time batch 4 only when comparing worker counts")
    p.add_argument("--checkpoint-steps",type=int,default=100)
    p.add_argument("--resume",action="store_true")
    args = p.parse_args()
    if args.mode == "train" and args.smoke_run is None:
        p.error("Formal training requires --smoke-run")
    if (min(args.epochs,args.batch_size,args.checkpoint_steps,args.probe_steps)<1 or args.workers<0
            or not math.isfinite(args.learning_rate) or args.learning_rate<=0):
        p.error("Invalid training budget")
    manifest_hash = read_admission(args.manifest,args.gate,kernel=args.kernel,data_root=args.data_root)
    from perception_lab.world_model.full_training_data import FullDataset
    device = torch.device(args.device)
    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.cache_root.mkdir(exist_ok=True,parents=True)
    args.run_dir.mkdir(exist_ok=args.resume,parents=True)
    with exclusive_run(args.run_dir):
        disk_guard(args.cache_root,args.run_dir)
        identity = dict(config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k != "resume"},
                        manifest=manifest_hash, sources=training_source_hashes(),
                        kernel=sha(args.kernel) if args.kernel else None,
                        gate=sha(args.gate),torch_version=str(torch.__version__),effective_batch=args.batch_size,
                        gradient_accumulation=1)
        if args.mode=="train":
            verified_smoke(args.smoke_run,identity)
        protocol_file = args.run_dir/"protocol.json"
        if args.resume and protocol_file.exists():
            if identity != json.loads(protocol_file.read_bytes()):
                raise ValueError("Saved run configuration or source changed")
        else:
            write_json(protocol_file,identity)
        train = FullDataset(args.data_root,args.manifest,"train",args.cache_root,args.group,args.seed,kernel=args.kernel)
        train.prepare_labels()
        if args.mode == "probe":
            profile(args,train,device)
            write_json(args.run_dir/"probe_done.json",{"protocol_sha256":sha(args.run_dir/"protocol.json"),
                       "result_sha256":sha(args.run_dir/"batch_probe.json")})
            return
        dev = FullDataset(args.data_root,args.manifest,"dev",args.cache_root,args.group,args.seed,kernel=args.kernel)
        dev.prepare_labels()
        if not len(train) or not len(dev):
            raise ValueError("Train and development splits must be nonempty")
        if args.mode=="smoke":
            args.epochs=1
            train=Subset(train, range(min(len(train), 2*args.batch_size)))
            dev=Subset(dev, range(min(len(dev), 2*args.batch_size)))
        run_training(MiniWorldModel(args.group).to(device),train,dev,args,device,identity)


if __name__=="__main__":
    main()
