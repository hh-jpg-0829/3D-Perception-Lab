"""Train paired nuScenes-mini BEV models, then score their locked checkpoints.

Inputs and clean labels are cached separately. Posterior inference opens only
past observations and the damaged anchor. Keyframe exports feed 3-D scoring.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from perception_lab.world_model.mini_model import GROUPS, MiniWorldModel, model_loss
from perception_lab.world_model.wm21_observation import load_traversal


HORIZONS = (0, 2, 6, 10)
BASELINES = ("persistence", "all_occupied", "all_empty")
SIZE = 160
ANGLES = np.degrees(np.arctan2((np.arange(SIZE)[None, :] + .5) * .25 - 20,
                                (np.arange(SIZE)[:, None] + .5) * .25))


def sector_mask(center):
    angle = ANGLES - center
    return (angle >= -15.0) & (angle < 15.0)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")


def array_digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).view("uint8")).hexdigest()


def store_lidar(path, lidar):
    data = np.asarray(lidar)
    hit = data[:, 0].astype(bool)
    # The last two channels (density, height) vanish outside hit cells.
    if np.any(data[:, 3:][~np.broadcast_to(hit[:, None], data[:, 3:].shape)]):
        raise ValueError("LiDAR density/height outside a return")
    np.savez(path, state=np.packbits(data[:, :2].astype(bool), axis=-1),
             values=data.transpose(0, 2, 3, 1)[hit][:, 3:].astype("float16"))


def read_lidar(path):
    with np.load(path, allow_pickle=False) as f:
        state = np.unpackbits(f["state"], axis=-1, count=SIZE)
        out = np.zeros((len(state), 5, SIZE, SIZE), "float32")
        out[:, :2] = state
        out[:, 2] = ~(state[:, 0].astype(bool) | state[:, 1].astype(bool))
        out.transpose(0, 2, 3, 1)[state[:, 0].astype(bool), 3:] = f["values"]
    return out


@dataclass(frozen=True)
class Anchor:
    scene: str
    i: int
    split: str
    complete: bool
    keyframe: bool
    center: float
    timestamps: tuple


def prepare(data, split, root, seed, smoke=False):
    """Serialize shared inputs once for all folds/seeds; share identical camera sweeps."""
    root.mkdir(parents=True, exist_ok=False)
    img_dir = root/"images"
    img_dir.mkdir()
    seen_images = set()
    rows = []
    timings = []
    rng = np.random.default_rng(seed)
    for fold, names in split.items():
        for name in names:
            complete = set(data.windows(name))
            keyframes = set(data.recovery_anchors(name))
            indices = sorted(complete | (keyframes if fold == "test" else set()))
            if smoke:
                indices = sorted(complete)[:20]
            for i in indices:
                prepare_start = perf_counter()
                center = float(rng.uniform(-12, 12)) if fold == "train" else 0.0
                stamps = tuple(int(data.timestamp(name, i+h)) if i+h < len(data.scenes[name].lidar)
                               else -1 for h in HORIZONS)
                rec = Anchor(name, i, fold, i in complete, i in keyframes, center, stamps)
                rows.append(rec)
                base = root/name/f"{i:06d}"
                base.mkdir(parents=True)
                clean_start = perf_counter()
                inp = data.inputs(name, i, allow_partial=not rec.complete)
                clean_ms = 1000*(perf_counter()-clean_start)
                observed = np.asarray(inp["lidar"])
                store_lidar(base/"past.npz", observed[:-1])
                store_lidar(base/"clean_anchor.npz", observed[-1:])
                damaged_start = perf_counter()
                damaged = data.lidar_frame(name, i, i, sector_center=center)
                damaged_ms = 1000*(perf_counter()-damaged_start)
                store_lidar(base/"damaged_anchor.npz", damaged[None])
                radar = np.asarray(inp["radar"]).transpose(0, 2, 3, 1)
                valid_radar = radar[..., 0] > 0
                np.savez(base/"radar.npz", hits=np.packbits(valid_radar, axis=-1),
                         values=radar[valid_radar][:, 1:].astype("float16"))
                images = []
                for im in inp["image"]:
                    key = array_digest(im)
                    if key not in seen_images:
                        np.save(img_dir/(key+".npy"), im, allow_pickle=False)
                        seen_images.add(key)
                    images.append(key)
                np.savez(base/"camera.npz", images=images, intrinsics=inp["intrinsics"],
                         anchor_from_camera=inp["anchor_from_camera"], camera_valid=inp["camera_valid"])
                label_start = perf_counter()
                targets = data.targets(name, i, allow_partial=not rec.complete)
                label_ms = 1000*(perf_counter()-label_start)
                values = {k: np.packbits(targets[k], axis=-1) for k in
                          ("occ", "free", "dynamic", "static", "box_valid")}
                np.savez(base/"targets.npz", **values, annotated=targets["annotated"])
                timings.append(dict(split=fold,scene=name,anchor=i,raw_clean_history_ms=clean_ms,
                                    rebuild_damaged_anchor_ms=damaged_ms,targets_ms=label_ms,
                                    whole_cache_creation_ms=1000*(perf_counter()-prepare_start)))
            print(f"cached {fold} {name}: {len(indices)} anchors", flush=True)
    write_json(root/"index.json", [r.__dict__ for r in rows])
    if timings:
        with (root/"preprocess_timing.csv").open("x",newline="",encoding="utf8") as file:
            writer = csv.DictWriter(file,fieldnames=list(timings[0]))
            writer.writeheader()
            writer.writerows(timings)
    return rows


def obs_at(cache, a, group, task):
    base = cache/a.scene/f"{a.i:06d}"
    anchor = "clean_anchor.npz" if task == "future" else "damaged_anchor.npz"
    x = {"lidar": np.concatenate([read_lidar(base/"past.npz"), read_lidar(base/anchor)])}
    if group in ("M4", "M7"):
        with np.load(base/"camera.npz", allow_pickle=False) as f:
            x.update({k: f[k].astype("float32") for k in ("intrinsics", "anchor_from_camera")})
            x["camera_valid"] = f["camera_valid"].astype(bool)
            x["image"] = np.stack([np.load(cache/"images"/(str(key)+".npy"), allow_pickle=False)
                                   for key in f["images"]])
    if group in ("M5", "M7"):
        with np.load(base/"radar.npz", allow_pickle=False) as f:
            present = np.unpackbits(f["hits"], axis=-1, count=SIZE).astype(bool)
            radar = np.zeros((*present.shape, 5), dtype="float32")
            radar[..., 0] = present
            radar[present, 1:] = f["values"]
            x["radar"] = np.ascontiguousarray(radar.transpose(0, 3, 1, 2))
    return x


def truth_at(cache, a):
    with np.load(cache/a.scene/f"{a.i:06d}"/"targets.npz", allow_pickle=False) as f:
        return {k: f[k].astype(bool) if k == "annotated" else
                np.unpackbits(f[k], axis=-1, count=SIZE).astype(bool) for k in f.files}


def stack(batch, device):
    return {k: torch.from_numpy(np.stack([x[k] for x in batch])).to(device) for k in batch[0]}


def chunks(items, count):
    for start in range(0, len(items), count):
        yield items[start:start+count]


def probabilities(outputs):
    return {k: (v if k.endswith("_gate") else v.sigmoid()).detach().float().cpu().numpy()
            for k, v in outputs.items()}


def bin_counts(guess, truth, valid):
    return (int(np.sum(guess & truth & valid)), int(np.sum(guess & ~truth & valid)),
            int(np.sum(~guess & truth & valid)))


def statistics(pred, gt, a, task, timings, variant, seed):
    horizons = (1, 2, 3) if task == "future" else (0,)
    for j, h in enumerate(horizons):
        if a.timestamps[h] < 0:
            continue
        occ = gt["occ"][h]
        known = occ | gt["free"][h]
        domain = sector_mask(a.center) if task == "posterior" else np.ones_like(occ)
        score = pred["occ"][j] >= 0.5
        moving = gt["dynamic"][h]
        stationary = gt["static"][h]
        valid_box = bool(gt["annotated"][h]) & gt["box_valid"][h]
        dyn_score = pred["dynamic"][j] >= 0.5
        masks = {"known_occ": (score, occ, known & domain),
                 "known_free": (~score, gt["free"][h], known & domain),
                 "whole_echo": (score, occ, domain),
                 "moving_box_occ": (score, occ, known & domain & valid_box & moving),
                 "static_box_occ": (score, occ, known & domain & valid_box & stationary),
                 "dynamic_head": (dyn_score, occ & moving, known & domain & valid_box)}
        for name, (prediction, target, valid) in masks.items():
            tp, fp, fn = bin_counts(prediction, target, valid)
            yield {"method":variant, "seed":seed, "scene":a.scene, "anchor":a.i,
                   "keyframe":int(a.keyframe), "complete":int(a.complete), "task":task,
                   "sweep_offset":HORIZONS[h], "elapsed_seconds":(a.timestamps[h]-a.timestamps[0])/1e6,
                   "domain":name, "evaluated_cells":int(valid.sum()), "tp":tp, "fp":fp, "fn":fn,
                   "iou":tp/(tp+fp+fn) if tp+fp+fn else None, "model_ms":timings,
                   "camera_gate_mean":float(pred["camera_gate"].mean()),
                   "radar_gate_mean":float(pred["radar_gate"].mean())}


def ratios(tp, fp, fn):
    def divide(a, b):
        return a/b if b else None
    return {"precision":divide(tp, tp+fp), "recall":divide(tp, tp+fn),
            "iou":divide(tp,tp+fp+fn),"f1":divide(2*tp,2*tp+fp+fn)}


class Evaluation:
    def __init__(self, path=None):
        self.sums = defaultdict(lambda: np.zeros(4, dtype=np.int64))
        self.per_frame = defaultdict(list)
        self.file = path.open("x", newline="", encoding="utf8") if path else None
        self.writer = None

    def add(self, row):
        if self.file:
            if self.writer is None:
                self.writer = csv.DictWriter(self.file, fieldnames=list(row))
                self.writer.writeheader()
            self.writer.writerow(row)
        for scene in (row["scene"], "ALL"):
            key = (scene, row["task"], row["sweep_offset"], row["domain"])
            self.sums[key] += [row["tp"],row["fp"],row["fn"],1]
            if row["iou"] is not None:
                self.per_frame[key].append(row["iou"])

    def close(self):
        if self.file:
            self.file.close()
        summary = []
        for key, counts in self.sums.items():
            scene, task, step, domain = key
            tp, fp, fn, frames = map(int, counts)
            values = self.per_frame[key]
            summary.append({"scene":scene,"task":task,"sweep_offset":step,"domain":domain,
                            "frames":frames,"tp":tp,"fp":fp,"fn":fn, **ratios(tp,fp,fn),
                            "macro_iou":float(np.mean(values)) if values else None,
                            "defined_frame_ious":len(values)})
        return summary


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def check_memory(device):
    if device.type == "cuda" and torch.cuda.max_memory_reserved(device) >= int(9.5 * 1024**3):
        raise RuntimeError("Peak CUDA reserved memory reached the 9.5 GiB budget")


def export_posterior(out, variant, seed, a, pred):
    folder = out/"predictions"/variant/f"seed_{seed}"/a.scene
    folder.mkdir(parents=True, exist_ok=True)
    filename = folder/f"{a.i:06d}.npz"
    with filename.open("xb") as f:
        np.savez_compressed(f, **{"posterior_"+k: v[0].astype("float16") for k,v in pred.items()})


def baseline_prediction(name, anchor_hits, horizons):
    """All fixed baselines share the same frame shapes, horizons and score masks."""
    if name == "persistence":
        occupancy = np.repeat(anchor_hits, horizons, axis=1)
    elif name in ("all_occupied", "all_empty"):
        shape = (len(anchor_hits), horizons, *anchor_hits.shape[-2:])
        occupancy = np.full(shape, name == "all_occupied", dtype=np.float32)
    else:
        raise ValueError(f"Unknown fixed baseline: {name}")
    return dict(occ=occupancy, dynamic=np.zeros_like(occupancy), uncertainty=np.zeros_like(occupancy),
                camera_gate=np.zeros_like(anchor_hits), radar_gate=np.zeros_like(anchor_hits))


@torch.inference_mode()
def evaluate(model, group, seed, rows, cache, out, device, batch_size, *,
             intervention="clean", final=False, baseline=False):
    if baseline is True:
        baseline = "persistence"
    variant = baseline or (group if intervention == "clean" else group+"_"+intervention)
    if model is not None:
        model.eval()
    metric = Evaluation(out/"metrics"/f"{variant}_{seed}_frames.csv" if final else None)
    latency = defaultdict(list)
    for task in ("future", "posterior"):
        eligible = [a for a in rows if a.complete or (task == "posterior" and a.keyframe)]
        for batch in chunks(eligible, batch_size):
            total_start = perf_counter()
            items = [obs_at(cache, a, group, task) for a in batch]
            inp = stack(items, device)
            synchronize(device)
            start = perf_counter()
            if baseline:
                nh = 3 if task == "future" else 1
                frames = inp["lidar"][:, -1, :1].float().cpu().numpy()
                pred = baseline_prediction(baseline, frames, nh)
            else:
                with torch.autocast(device_type=device.type, enabled=device.type=="cuda"):
                    result = model(inp, task=task, intervention=intervention)
                pred = probabilities(result)
            synchronize(device)
            seconds = perf_counter()-start
            ms = 1000*seconds/len(batch)
            latency[(task,"model_and_d2h")].extend([ms]*len(batch))
            full_ms = 1000*(perf_counter()-total_start)/len(batch)
            latency[(task,"cache_to_prediction")].extend([full_ms]*len(batch))
            for k, a in enumerate(batch):
                individual = {name:v[k] for name,v in pred.items()}
                if final and task=="posterior" and a.keyframe and not baseline:
                    export_posterior(out,variant,seed,a,individual)
                # Targets remain outside the prediction call and are loaded after it.
                truth = truth_at(cache, a)
                for row in statistics(individual,truth,a,task,ms,variant,seed):
                    metric.add(row)
    summary = metric.close()
    timing = {task+"_"+scope:{"samples":len(times),"mean_ms":float(np.mean(times)),
                              "median_ms":float(np.median(times)),"p95_ms":float(np.percentile(times,95))}
              for (task,scope),times in latency.items()}
    if final:
        write_json(out/"metrics"/f"{variant}_{seed}_summary.json",{"method":variant,"seed":seed,
                   "occupancy_threshold":0.5,"dynamic_threshold":0.5,"rows":summary,"time":timing,
                   "timing_batch_size":batch_size,"raw_input_preparation_excluded":True})
    selected = [r["iou"] for r in summary if r["scene"]=="ALL" and r["domain"]=="known_occ"
                and r["iou"] is not None]
    return float(np.mean(selected)) if selected else 0.


def train_one(group, seed, config, train, val, cache, out, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    model = MiniWorldModel(group).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(config["learning_rate"]))
    scaler = torch.amp.GradScaler(device.type, enabled=device.type=="cuda")
    directory = out/"fit"/group/f"seed_{seed}"
    directory.mkdir(parents=True, exist_ok=False)
    best = -1.
    epochs = int(config["epochs"])
    bs = int(config["batch_size"])
    elapsed = perf_counter()
    with (directory/"epochs.csv").open("x", encoding="utf8", newline="") as f:
        log = csv.DictWriter(f, fieldnames=["epoch","loss","lr","validation_iou","epoch_seconds",
                                            "peak_allocated_bytes","peak_reserved_bytes"])
        log.writeheader()
        for epoch in range(epochs):
            model.train()
            total = 0.
            tick = perf_counter()
            order = np.random.default_rng(seed+epoch).permutation(len(train))
            for ids in chunks(order,bs):
                anchors = [train[i] for i in ids]
                observations = stack([obs_at(cache,a,group,"future") for a in anchors],device)
                truth = stack([truth_at(cache,a) for a in anchors],device)
                damaged_latest = np.stack([read_lidar(cache/a.scene/f"{a.i:06d}"/"damaged_anchor.npz")[0]
                                           for a in anchors])
                posterior_in = dict(observations)
                posterior_in["lidar"] = torch.cat((observations["lidar"][:,:3],
                                      torch.from_numpy(damaged_latest).to(device)[:,None]),dim=1)
                sector = torch.from_numpy(np.stack([sector_mask(a.center) for a in anchors])).to(device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=device.type=="cuda"):
                    future = model(observations,task="future")
                    recovered = model(posterior_in,task="posterior")
                    loss = model_loss(future,truth,task="future") + model_loss(recovered,truth,
                                               task="posterior",sector=sector)
                if not loss.detach().isfinite().item():
                    raise RuntimeError(f"Non-finite loss {group} seed={seed}, epoch={epoch}")
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                check_memory(device)
                total += loss.detach().item()*len(ids)
            score = evaluate(model,group,seed,val,cache,out,device,bs)
            row = {"epoch":epoch+1,"loss":total/len(train),"lr":opt.param_groups[0]["lr"],
                   "validation_iou":score,"epoch_seconds":perf_counter()-tick,
                   "peak_allocated_bytes":torch.cuda.max_memory_allocated(device) if device.type=="cuda" else 0,
                   "peak_reserved_bytes":torch.cuda.max_memory_reserved(device) if device.type=="cuda" else 0}
            log.writerow(row)
            f.flush()
            print(group,seed,row,flush=True)
            if score > best:
                best, best_epoch = score, epoch+1
                torch.save(model.state_dict(), directory/"best.pt")
    state = directory/"best.pt"
    write_json(directory/"frozen.json",{"group":group,"seed":seed,"best_epoch":best_epoch,
               "validation_mean_known_iou":best,"selection":"validation mean horizon/sector known IoU, earliest tie",
               "parameters":sum(p.numel() for p in model.parameters()),"epochs":epochs,"device":str(device),
               "training_and_validation_seconds":perf_counter()-elapsed,
               "peak_allocated_bytes":torch.cuda.max_memory_allocated(device) if device.type=="cuda" else 0,
               "peak_reserved_bytes":torch.cuda.max_memory_reserved(device) if device.type=="cuda" else 0,
               "weights_sha256":digest(state),"occupancy_threshold":0.5,"dynamic_threshold":0.5})
    return state


def forecast_figure(rows, cache, out, checkpoints, device):
    """Select a scene by labelled dynamics, before viewing model scores."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    candidates = [a for a in rows if a.complete and a.keyframe]
    if not candidates:
        return None
    def movement_support(a):
        gt = truth_at(cache,a)
        return int((gt["occ"][0] & gt["dynamic"][0]).sum())
    a = max(candidates,key=lambda x:(movement_support(x),-x.i))
    truth = truth_at(cache, a)
    first = checkpoints[0][1]
    names = ["Damaged / persist", *GROUPS, "Reference"]
    fig, axes = plt.subplots(4, 6, figsize=(15,10), constrained_layout=True)
    observed = obs_at(cache,a,"M1","posterior")["lidar"][-1,0]
    current = obs_at(cache,a,"M1","future")["lidar"][-1,0]
    arrays = [[observed,current,np.zeros_like(current),None]]
    for group in GROUPS:
        path = out/"fit"/group/f"seed_{first}"/"best.pt"
        model = MiniWorldModel(group).to(device).eval()
        model.load_state_dict(torch.load(path,map_location=device,weights_only=True))
        with torch.inference_mode(), torch.autocast(device_type=device.type,enabled=device.type=="cuda"):
            post = probabilities(model(stack([obs_at(cache,a,group,"posterior")],device),task="posterior"))
            fore = probabilities(model(stack([obs_at(cache,a,group,"future")],device),task="future"))
        # Rows compare anchor restoration, +0.5 s occupancy, annotated anchor motion,
        # and aggregate auxiliary-modality gate (C and R each in [0,1]).
        arrays.append([post["occ"][0,0],fore["occ"][0,2],post["dynamic"][0,0],
                       (post["camera_gate"][0,0]+post["radar_gate"][0,0])/max(1,int(group in ("M4","M7"))+int(group in ("M5","M7")))])
    arrays.append([truth["occ"][0],truth["occ"][3],truth["dynamic"][0]&truth["occ"][0],None])
    labels = ("Restored t","Forecast +0.5 s","Moving returns t","Mean C/R gate t")
    for j, column in enumerate(arrays):
        axes[0,j].set_title(names[j],fontsize=10)
        for i, array in enumerate(column):
            ax = axes[i,j]
            if array is None:
                ax.text(.5,.5,"N/A",transform=ax.transAxes,ha="center",va="center")
            else:
                # Left vehicle side = positive y, shown at left; forward = increasing x.
                plotted = ax.imshow(array[:,::-1], origin="lower",extent=(20,-20,0,40),
                                    vmin=0,vmax=1,cmap="viridis")
                if i==0:
                    ax.plot([-10.72,0,10.72],[40,0,40],"--",color="white",lw=.6)
            if j==0:
                ax.set_ylabel(labels[i]+"\nforward (m)")
            if i==3 and array is not None:
                ax.set_xlabel("left +y (m)")
            ax.set_xticks([-20,0,20] if i==3 else [])
            ax.set_yticks([0,20,40] if j==0 else [])
    fig.colorbar(plotted,ax=list(axes.ravel()),shrink=.65,
                 label="Probability / gate weight (input and reference are binary)")
    fig.suptitle(f"nuScenes-mini | {a.scene} sweep {a.i} | 30° sector | seed {first}")
    directory = out/"figures"
    directory.mkdir(exist_ok=True)
    fig.savefig(directory/"mm_wm_bev_compare.png",dpi=145)
    plt.close(fig)
    write_json(directory/"mm_wm_bev_compare.json",{"scene":a.scene,"anchor":a.i,"seed":first,
               "selection":"largest count of moving measured returns in complete keyframes; earliest index tie",
               "camera_radar_gate":"mean across enabled auxiliary modalities; zero on unsupported cells"})


def paired_results(out, seeds):
    metrics = out/"metrics"
    rows = {}
    for path in sorted(metrics.glob("*_summary.json")):
        report = json.loads(path.read_bytes())
        for r in report["rows"]:
            key = (report["method"],report["seed"],r["scene"],r["task"],r["sweep_offset"],r["domain"])
            rows[key] = r
    with (metrics/"paired_bev.csv").open("x",newline="",encoding="utf8") as file:
        names = ["method","seed","scene","task","sweep_offset","domain","reference","frames",
                 "tp","fp","fn","micro_iou","macro_iou","precision","recall","f1",
                 "delta_micro_iou_pp","delta_recall_pp","delta_f1_pp"]
        writer = csv.DictWriter(file,fieldnames=names)
        writer.writeheader()
        for (method,seed,scene,task,step,domain),r in rows.items():
            if method in BASELINES or method == "M1":
                reference = "persistence"
            else:
                reference = "M7" if method.startswith("M7_") else "M1"
            base = rows[reference,0 if reference=="persistence" else seed,scene,task,step,domain]
            if base["frames"]!=r["frames"]:
                raise ValueError(f"Different evaluation supports: {method} and {reference}")
            def change(name):
                return None if r[name] is None or base[name] is None else 100*(r[name]-base[name])
            writer.writerow(dict(method=method,seed=seed,scene=scene,task=task,sweep_offset=step,domain=domain,
                reference=reference,frames=r["frames"],tp=r["tp"],fp=r["fp"],fn=r["fn"],
                micro_iou=r["iou"],macro_iou=r["macro_iou"],precision=r["precision"],
                recall=r["recall"],f1=r["f1"],delta_micro_iou_pp=change("iou"),
                delta_recall_pp=change("recall"),delta_f1_pp=change("f1")))
    with (metrics/"seed_summary.csv").open("x",newline="",encoding="utf8") as file:
        writer = csv.DictWriter(file,fieldnames=["method","scene","task","sweep_offset","domain","metric",
                                                "defined_seeds","mean","sample_sd"])
        writer.writeheader()
        for (method,seed,scene,task,step,domain),r in rows.items():
            if seed != seeds[0]:
                continue
            for metric in ("iou","macro_iou","precision","recall","f1"):
                values = [rows[method,s,scene,task,step,domain][metric] for s in seeds]
                values = [v for v in values if v is not None]
                writer.writerow(dict(method=method,scene=scene,task=task,sweep_offset=step,domain=domain,
                            metric=metric,defined_seeds=len(values),mean=float(np.mean(values)) if values else None,
                            sample_sd=float(np.std(values,ddof=1)) if len(values)>1 else None))


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--config",required=True,type=Path)
    parser.add_argument("--kernel",type=Path,help="existing WM21 DDA library")
    parser.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    parser.add_argument("--smoke",action="store_true",help="train 1 M7 step on a 20-window single-scene probe")
    return parser.parse_args()


def main(args):
    from perception_lab.world_model.mini_data import MiniData
    config = json.loads(args.config.read_bytes())
    if config.get("experiment_version") == "v2.3-fix":
        receipt = json.loads((args.config.parent / "pretraining_checks.json").read_bytes())
        if receipt.get("passed") is not True or receipt.get("config_sha256") != digest(args.config):
            raise ValueError("Missing or mismatched V2.3 pretraining gate for this frozen configuration")
    device = torch.device(args.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA not available in requested environment")
    args.output.mkdir(parents=True,exist_ok=True)
    if not args.kernel:
        from wm21_observation import build_native
        library = build_native(args.output.resolve()/"network_native")
    else:
        library = args.kernel
    data = MiniData(args.data_root,kernel=load_traversal(library))
    data.verify_files()
    split = config["split"]
    if (not isinstance(split,dict) or [len(split[k]) for k in ("train","val","test")] != [6,2,2]
            or len({n for k in ("train","val","test") for n in split[k]})!=10):
        raise ValueError("Expected fixed 6/2/2 disjoint scene split")
    out = args.output
    out.mkdir(parents=True,exist_ok=True)
    (out/"metrics").mkdir(exist_ok=False)
    cache = out/"mini_network_cache"
    tick = perf_counter()
    samples = prepare(data,{"train":split["train"][:1]} if args.smoke else split,
                      cache,int(config["seeds"][0]),args.smoke)
    prep_seconds = perf_counter()-tick
    if args.smoke:
        if len(samples)!=20:
            raise RuntimeError(f"Smoke requires 20 full windows in one scene, found {len(samples)}")
        model = MiniWorldModel("M7").to(device)
        batch = stack([obs_at(cache,samples[0],"M7","posterior")],device)
        with torch.autocast(device_type=device.type,enabled=device.type=="cuda"):
            result = model(batch,task="posterior")
            loss = model_loss(result,stack([truth_at(cache,samples[0])],device),task="posterior")
        loss.backward()
        opt = torch.optim.AdamW(model.parameters(),lr=.001)
        opt.step()
        check_memory(device)
        for task in ("future","posterior"):
            for a in samples:
                with torch.inference_mode():
                    pred = model(stack([obs_at(cache,a,"M7",task)],device),task=task)
                if not all(t.isfinite().all() for t in pred.values()):
                    raise RuntimeError("Non-finite smoke prediction")
        write_json(out/"network_smoke.json",{"windows":20,"scene":samples[0].scene,
                    "posterior_gradient_step_loss":float(loss.detach()),"finite_heads":True,"device":str(device)})
        return
    train = [a for a in samples if a.split=="train" and a.complete]
    val = [a for a in samples if a.split=="val" and a.complete]
    test = [a for a in samples if a.split=="test"]
    if not all((train,val,test)) or int(config["epochs"])<1:
        raise ValueError("Empty split or training budget")
    seeds = list(config["seeds"])
    if len(seeds)!=2 or len(set(seeds))!=2:
        raise ValueError("Expected two distinct training seeds")
    sources = [Path(__file__),ROOT/"src/perception_lab/world_model/mini_model.py",
               ROOT/"src/perception_lab/world_model/mini_data.py",ROOT/"src/perception_lab/world_model/mini_geometry.py"]
    write_json(out/"network_protocol.json",{"dataset":"nuScenes v1.0-mini","split":split,"seeds":seeds,
               "groups":GROUPS,"train_anchors":len(train),"val_anchors":len(val),"test_anchors":len(test),
               "cache_build_seconds":prep_seconds,"config_sha256":digest(args.config),
               "inputs_sha256":{p.name:digest(p) for p in [*sources,library]},"torch":torch.__version__,
               "gpu":torch.cuda.get_device_name(device) if device.type=="cuda" else None,
               "causal_time":"latest measurement timestamp no later than each historical sweep",
               "aggregation":"per-seed micro counts, report 2 seeds individually",
               "uncertainty":"estimated absolute occupancy probability error at known cells",
               "dynamic_target":"measured return in annotated moving footprint on exact keyframe"})
    checkpoints = []
    for g in GROUPS:
        for seed in seeds:
            state = train_one(g,seed,config,train,val,cache,out,device)
            checkpoints.append((g,seed,state))
    # Score only after all eight configurations have selected and locked their validation weights.
    for name in BASELINES:
        evaluate(None,"M1",0,test,cache,out,device,config["batch_size"],final=True,baseline=name)
    for g,seed,path in checkpoints:
        model = MiniWorldModel(g).to(device)
        frozen = json.loads((path.parent/"frozen.json").read_bytes())
        if digest(path)!=frozen["weights_sha256"]:
            raise ValueError(f"Checkpoint digest changed {path}")
        model.load_state_dict(torch.load(path,map_location=device,weights_only=True))
        conditions = ("clean","radar_zero","camera_off") if g=="M7" else ("clean",)
        for condition in conditions:
            evaluate(model,g,seed,test,cache,out,device,config["batch_size"],final=True,intervention=condition)
            check_memory(device)
    paired_results(out,seeds)
    forecast_figure(test,cache,out,checkpoints,device)
    write_json(out/"network_complete.json",{"models":len(checkpoints),"test_scenes":split["test"],
                "checkpoints":{str(p.relative_to(out)):digest(p) for _,_,p in checkpoints}})


if __name__=="__main__":
    main(cli())
