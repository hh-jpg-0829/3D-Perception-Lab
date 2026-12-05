"""Evaluate frozen LiDAR-WM-Lite results on the held-out-for-WM sequence."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from wm_train import ROOT, build_model, digest, probabilities, save_csv, save_json, verified_split
from wm_freeze import SCORING_SOURCES, canonical_sha256, verify_sources


def simple_prediction(name, history, horizons, votes):
    if name == "persistence":
        prediction = history[:, -1]
    elif name == "fusion":
        prediction = np.count_nonzero(history, axis=1) >= votes
    else:
        raise ValueError(name)
    return np.repeat(prediction[:, None], horizons, axis=1)


def divide(num, den):
    return float(num / den) if den else None


def score_counts(tp, fp, fn):
    return dict(iou=divide(tp, tp+fp+fn), precision=divide(tp, tp+fp), recall=divide(tp,tp+fn))


def summarize(name, seed, pred, test):
    truth, dynamic = test["future"], test["dynamic"]
    new = dynamic & ~test["history"][:, -1, None]
    counts = dict(tp=pred & truth, fp=pred & ~truth, fn=~pred & truth,
                  dynamic_total=dynamic, dynamic_hits=pred & dynamic,
                  new_dynamic_total=new, new_dynamic_hits=pred & new)
    counts = {key: mask.sum(axis=(2,3)) for key, mask in counts.items()}
    overall, frames = [], []
    for i, horizon in enumerate(test["horizons"]):
        group = {key: int(value[:, i].sum()) for key, value in counts.items()}
        per_frame = []
        for n, frame in enumerate(test["frame"]):
            local = {key: int(value[n, i]) for key, value in counts.items()}
            per_frame.append(dict(model=name, seed=seed, frame=int(frame), sequence=str(test["sequence"][n]),
                                  horizon=int(horizon), **local, **score_counts(local["tp"],local["fp"],local["fn"])))
        frames.extend(per_frame)
        defined = [r["iou"] for r in per_frame if r["iou"] is not None]
        overall.append(dict(model=name, seed=seed, horizon=int(horizon), samples=len(test["frame"]),
                            empty_union_samples=len(per_frame)-len(defined), **group,
                            **score_counts(group["tp"],group["fp"],group["fn"]),
                            macro_iou=float(np.mean(defined)) if defined else None,
                            dynamic_recall=divide(group["dynamic_hits"],group["dynamic_total"]),
                            new_dynamic_recall=divide(group["new_dynamic_hits"],group["new_dynamic_total"])))
    return overall, frames


def timed(function, history, cfg, device):
    indexes = np.linspace(0, len(history)-1, min(cfg["timing_samples"],len(history)), dtype=int)
    for i in indexes[:cfg["timing_warmup"]]:
        function(history[i:i+1])
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    values = []
    for i in indexes:
        start = perf_counter()
        function(history[i:i+1])
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        values.append((perf_counter()-start)*1000)
    return dict(frames=len(values), mean_ms=float(np.mean(values)), median_ms=float(np.median(values)),
                p95_ms=float(np.percentile(values, 95)),
                peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type == "cuda" else None,
                peak_reserved_mib=torch.cuda.max_memory_reserved(device)/2**20 if device.type == "cuda" else None)


def restoration(test, prediction, geometry):
    """Known missing sector control in the preceding LiDAR frame's BEV coordinates."""
    # Target for horizon one is the following real scan transformed back to the
    # anchor. All predictors use observations at the anchor or earlier.
    idx = test["horizons"].tolist().index(1)
    truth = test["future"][:, idx]
    x0, y0 = geometry["x"][0], geometry["y"][0]
    cell = geometry["resolution"]
    # Cache contract: first spatial axis is x; second is y.
    x = x0 + (np.arange(truth.shape[1]) + .5) * cell
    y = y0 + (np.arange(truth.shape[2]) + .5) * cell
    angles = np.arctan2(y[None,:], x[:,None])
    aggregate, frames = [], []
    for center in (-30, 0, 30):
        wedge = np.abs(np.angle(np.exp(1j * (angles-np.deg2rad(center))))) < np.deg2rad(15)
        want = truth[:, wedge]
        for name, values in {"corrupted": None, **prediction}.items():
            supplied = np.zeros_like(want) if values is None else values[:, idx, wedge]
            tp = np.sum(supplied & want, axis=1)
            fp = np.sum(supplied & ~want, axis=1)
            fn = np.sum(~supplied & want, axis=1)
            total = dict(tp=int(tp.sum()), fp=int(fp.sum()), fn=int(fn.sum()))
            aggregate.append(dict(model=name, sector_center_deg=center, sector_width_deg=30,
                                  frames=len(want), **total, **score_counts(**total)))
            frames.extend(dict(model=name, sector_center_deg=center, frame=int(f),
                               tp=int(t), fp=int(p), fn=int(n))
                          for f,t,p,n in zip(test["frame"],tp,fp,fn,strict=True))
    return aggregate, frames


def preflight(training, root):
    """Verify the preregistered scorer, settings and all model states before opening any split."""
    frozen = json.loads((training/"frozen.json").read_bytes())
    if "scoring_sources" not in frozen:
        raise ValueError("Historical freeze predates scorer preregistration. Replay with its archived "
                         "handoff/source/scripts/wm_evaluate.py and record the original limitations.")
    verify_sources(root, frozen["scoring_sources"], SCORING_SOURCES)
    if frozen["smoke"]:
        raise ValueError("Use frozen full training checkpoints for evaluation.")
    plan_path = training/"plan.json"
    if digest(plan_path) != frozen["training_plan_sha256"]:
        raise ValueError("Training plan changed after the score freeze.")
    plan = json.loads(plan_path.read_bytes())
    if (any(frozen.get(key) != value for key, value in plan.items())
            or canonical_sha256(frozen["config"]) != frozen["config_sha256"]
            or canonical_sha256(frozen["checkpoints"]) != frozen["checkpoints_sha256"]):
        raise ValueError("Frozen scoring settings differ from the training or checkpoint record.")
    cfg = frozen["config"]
    expected = {(name, seed) for name in cfg["models"] for seed in cfg["seeds"]}
    models = {}
    for item in frozen["checkpoints"]:
        name, seed = key = item["model"], item["seed"]
        if key not in expected or key in models:
            raise ValueError(f"Unexpected or duplicate model/seed: {key}")
        directory = training/f"{name}_{seed}"
        weights = directory/"weights.pt"
        if (json.loads((directory/"checkpoint.json").read_bytes()) != item
                or digest(weights) != item["checkpoint_sha256"]):
            raise ValueError(f"Checkpoint differs from its frozen identity: {key}")
        thresholds = item["thresholds"]
        if (len(thresholds) != len(frozen["horizons"])
                or any(t not in cfg["threshold_grid"] for t in thresholds)):
            raise ValueError(f"Invalid per-horizon thresholds for {key}")
        model = build_model(name, frozen["history"], len(frozen["horizons"]))
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        if sum(p.numel() for p in model.parameters()) != item["parameters"]:
            raise ValueError(f"Checkpoint model dimensions disagree with the frozen record: {key}")
        models[key] = model.eval()
    if set(models) != expected:
        raise ValueError("Frozen checkpoint inventory is incomplete.")
    return frozen, models


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--training", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    args = cli.parse_args()
    frozen, models = preflight(args.training, ROOT)
    for key, value in frozen["data_hashes"].items():
        if digest(args.data/f"{key}.npz") != value:
            cli.error(f"{key} inputs changed after training")
    audit_path = args.data/"report.json"
    if digest(audit_path) != frozen["data_audit_sha256"]:
        cli.error("The independent data manifest changed since training")
    audit = json.loads(audit_path.read_bytes())
    test, test_hash = verified_split(args.data,"test",audit["evidence_sha256"])
    sequences = sorted(set(test["sequence"].tolist()))
    if set(sequences) & set(frozen["train_sequences"] + frozen["val_sequences"]) or test["horizons"].tolist()!=frozen["horizons"]:
        cli.error("Evaluation split violates the frozen protocol")
    device = torch.device(args.device)
    torch.set_num_threads(2)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            cli.error("CUDA was requested but is unavailable")
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = frozen["config"]
    history, targets = test["history"], len(test["horizons"])
    all_rows, frame_rows, perf, primary = [], [], [], {}
    predict_np = {}
    for name in ("persistence", "fusion"):
        predict_np[name] = simple_prediction(name, history, targets, cfg["fusion_votes"])
        perf.append(dict(model=name, seed=0, device="cpu", **timed(
            lambda arr: simple_prediction(name,arr,targets,cfg["fusion_votes"]),history,cfg,torch.device("cpu"))))
    for item in frozen["checkpoints"]:
        name, seed = item["model"], item["seed"]
        model = models.pop((name,seed)).to(device)
        p = probabilities(model,torch.from_numpy(history).to(device),cfg["batch_size"])
        thresholds = np.asarray(item["thresholds"],dtype=np.float32)[None,:,None,None]
        predict_np[name,seed] = p >= thresholds
        threshold_gpu = torch.from_numpy(thresholds).to(device)
        def single(arr):
            with torch.inference_mode():
                return (model(torch.from_numpy(arr).to(device).float()).sigmoid() >= threshold_gpu).cpu()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        perf.append(dict(model=name, seed=seed, device=str(device), **timed(single,history,cfg,device)))
        del model, p, threshold_gpu
    for key, pred in predict_np.items():
        name, seed = key if isinstance(key,tuple) else (key,0)
        totals, per_frame = summarize(name,seed,pred,test)
        all_rows.extend(totals)
        frame_rows.extend(per_frame)
        if seed in (0,cfg["seeds"][0]):
            primary[name] = pred
        print(f"{name} {seed}: " + ", ".join(f"+{r['horizon']} IoU {r['iou']:.5f}" for r in totals),flush=True)
    save_csv(args.output/"metrics.csv",all_rows)
    save_csv(args.output/"frame_metrics.csv",frame_rows)
    save_csv(args.output/"latency.csv",perf)
    np.savez_compressed(args.output/"test_predictions.npz", future=test["future"],dynamic=test["dynamic"],
                        current=history[:,-1], frame=test["frame"], sequence=test["sequence"],
                        horizons=test["horizons"], **{f"pred_{k}":v for k,v in primary.items()})
    geometry = frozen["grid"]
    recovered, per_frame = restoration(test,primary,geometry)
    save_csv(args.output/"restoration.csv",recovered)
    save_csv(args.output/"restoration_frames.csv",per_frame)
    save_json(args.output/"receipt.json",dict(argv=sys.argv, sequences=sequences, test_samples=len(history),
              test_sha256=test_hash, freeze_sha256=digest(args.training/"frozen.json"),
              source_sha256=digest(Path(__file__)), primary_seed=cfg["seeds"][0], thresholds="from frozen validation only",
              latency_scope="one cached BEV batch; learned H2D, network, threshold, D2H; CPU baselines NumPy",
              geometry_for_sector=geometry, range_modes="predicted occupancy restored inside known masked wedge only"))


if __name__ == "__main__":
    main()
