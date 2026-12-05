"""Train and freeze LiDAR-WM-Lite forecasters on aligned BEV histories."""
import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from wm_freeze import SCORING_SOURCES, canonical_sha256, digest, source_manifest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from perception_lab.world_model.models import build_model


def save_json(path, value):
    with path.open("x", encoding="utf8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def save_csv(path, rows):
    with path.open("x", encoding="utf8", newline="") as stream:
        out = csv.DictWriter(stream, list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def load_split(path):
    with np.load(path, allow_pickle=False) as data:
        result = {key: data[key] for key in ("history", "future", "dynamic", "sequence", "frame", "horizons")}
    history, future, dynamic = (result[k] for k in ("history", "future", "dynamic"))
    if (history.ndim != 4 or future.ndim != 4 or history.shape[0] != future.shape[0]
            or history.shape[-2:] != future.shape[-2:] or dynamic.shape != future.shape
            or any(x.dtype != np.bool_ for x in (history, future, dynamic))
            or np.any(dynamic & ~future) or len(future) == 0):
        raise ValueError(f"Invalid BEV split {path}")
    if (len(result["sequence"]) != len(future) or len(result["frame"]) != len(future)
            or len(result["horizons"]) != future.shape[1]
            or len(set(zip(result["sequence"], result["frame"], strict=True))) != len(future)
            or "00" in result["sequence"]):
        raise ValueError(f"Unexpected sample identity in {path}")
    return result


def verified_split(directory, split, expected):
    path = directory/f"{split}.npz"
    checksum = digest(path)
    if checksum != expected[path.name]:
        raise ValueError(f"Cached inputs differ from audited inputs: {path}")
    return load_split(path), checksum


def probabilities(model, tensor, batch_size):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(x.float()).sigmoid().cpu().numpy() for x in tensor.split(batch_size)])


def select_thresholds(predicted, truth, thresholds):
    """Per-horizon thresholds selected only on the validation split."""
    score = []
    for threshold in thresholds:
        foreground = predicted >= threshold
        tp = np.count_nonzero(foreground & truth, axis=(0, 2, 3))
        union = np.count_nonzero(foreground | truth, axis=(0, 2, 3))
        score.append(tp / np.maximum(union, 1))
    score = np.asarray(score)
    winner = score.argmax(axis=0)
    return np.asarray(thresholds)[winner].tolist(), score[winner, np.arange(len(winner))].tolist()


def train_one(name, seed, train, val, cfg, device, target, smoke):
    torch.manual_seed(seed)
    model = build_model(name, train["history"].shape[1], train["future"].shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    train_size = min(32, len(train["history"])) if smoke else len(train["history"])
    validation_size = min(16, len(val["history"])) if smoke else len(val["history"])
    x = torch.from_numpy(train["history"][:train_size]).to(device)
    y = torch.from_numpy(train["future"][:train_size]).to(device)
    validation = torch.from_numpy(val["history"][:validation_size]).to(device)
    weight = torch.tensor(cfg["positive_weight"], device=device)
    generator = torch.Generator().manual_seed(seed)
    rows, best = [], None
    started = perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, (3 if smoke else cfg["epochs"]) + 1):
        epoch_start = perf_counter()
        model.train()
        running_loss = torch.zeros((), device=device)
        for indexes in torch.randperm(len(x), generator=generator).split(cfg["batch_size"]):
            indexes = indexes.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[indexes].float())
            loss = F.binary_cross_entropy_with_logits(logits, y[indexes].float(), pos_weight=weight)
            loss.backward()
            optimizer.step()
            running_loss += loss.detach() * len(indexes)
        if not torch.isfinite(running_loss).item():
            raise FloatingPointError(f"Nonfinite loss in {name} seed {seed} epoch {epoch}")
        p = probabilities(model, validation, cfg["batch_size"])
        thresholds, scores = select_thresholds(p, val["future"][:validation_size], cfg["threshold_grid"])
        objective = float(np.mean(scores))
        if best is None or objective > best["val_mean_iou"]:
            best = dict(epoch=epoch, thresholds=thresholds, val_iou=scores, val_mean_iou=objective)
            state = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
        row = dict(model=name, seed=seed, epoch=epoch, train_bce=float(running_loss.item() / len(x)),
                   val_mean_iou=objective, val_iou=" ".join(map(str, scores)),
                   thresholds=" ".join(map(str, thresholds)), elapsed_s=perf_counter()-epoch_start)
        rows.append(row)
        print(f"{name} seed={seed} epoch={epoch} BCE={row['train_bce']:.5f} val={objective:.5f} s={row['elapsed_s']:.2f}", flush=True)
    checkpoint = target / "weights.pt"
    torch.save(state, checkpoint)
    save_csv(target / "epochs.csv", rows)
    result = dict(model=name, seed=seed, train_samples=train_size, val_samples=validation_size,
                  train_wall_s=perf_counter()-started, parameters=sum(p.numel() for p in model.parameters()),
                  peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type == "cuda" else 0.0,
                  peak_reserved_mib=torch.cuda.max_memory_reserved(device)/2**20 if device.type == "cuda" else 0.0,
                  checkpoint_sha256=digest(checkpoint), **best)
    save_json(target / "checkpoint.json", result)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--config", type=Path, default=ROOT/"configs/lidar_wm_training.json")
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = cli.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        cli.error("CUDA was requested but is unavailable")
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(args.config.read_text())
    # The evaluation split is not loaded or scored here.
    audit_path = args.data/"report.json"
    audit = json.loads(audit_path.read_bytes())
    splits = ("train", "validation")
    (train, train_hash), (val, val_hash) = [verified_split(args.data,split,audit["evidence_sha256"]) for split in splits]
    train_sequences = sorted(set(train["sequence"].tolist()))
    val_sequences = sorted(set(val["sequence"].tolist()))
    if set(train_sequences) & set(val_sequences) or not np.array_equal(train["horizons"], val["horizons"]):
        raise ValueError("Training and validation sequence/target protocols overlap or disagree")
    plan = dict(config=cfg, smoke=args.smoke, train_sequences=train_sequences, val_sequences=val_sequences,
                horizons=train["horizons"].tolist(), history=train["history"].shape[1], torch=torch.__version__,
                cuda=torch.version.cuda, device=str(device), argv=sys.argv,
                gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                data_hashes=dict(zip(splits,(train_hash,val_hash),strict=True)),
                data_audit_sha256=digest(audit_path), grid=audit["grid"],
                sources={p.name:digest(p) for p in (Path(__file__), ROOT/"src/perception_lab/world_model/models.py")},
                scoring_sources=source_manifest(ROOT, SCORING_SOURCES), config_sha256=canonical_sha256(cfg),
                threshold_rule="per-horizon maximum validation micro IoU; prefer first threshold in a tie",
                checkpoint_rule="maximum mean of three validation IoUs, prefer earliest epoch")
    save_json(args.output/"plan.json", plan)
    results = []
    for name in cfg["models"]:
        for seed in cfg["smoke_seeds"] if args.smoke else cfg["seeds"]:
            target = args.output/f"{name}_{seed}"
            target.mkdir()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            results.append(train_one(name, seed, train, val, cfg, device, target, args.smoke))
    save_json(args.output/"frozen.json", dict(
        **plan, checkpoints=results, checkpoints_sha256=canonical_sha256(results),
        training_plan_sha256=digest(args.output/"plan.json")))


if __name__ == "__main__":
    main()
