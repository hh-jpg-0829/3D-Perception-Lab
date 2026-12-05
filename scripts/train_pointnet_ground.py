"""Run the frozen SemanticKITTI PointNet pilot in a separate torch-capable interpreter."""

import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from perception_lab.evaluation.ground_metrics import distribution, ground_counts, ground_scores
from perception_lab.learning.ground_data import overfit_rows, split_frames
from perception_lab.learning.pointnet import GroundDataset, GroundPointNet, ground_loss


ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def append_csv(path, rows):
    if not rows:
        return
    new_file = not path.exists()
    with path.open("a", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def memory_peak(device):
    if device.type != "cuda":
        return {"peak_allocated_mib": None, "peak_reserved_mib": None}
    return {"peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20}


def begin_measure(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    return perf_counter()


def elapsed(start, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter() - start


def smoke_and_overfit(dataset, config, device, out):
    """Use only a fixed subset of the first training scan, discard this model afterwards."""
    item = dataset[0]
    sample = overfit_rows(item["targets"].numpy(), config["sample_points"], dataset.config["seed"])
    x = item["features"][sample][None].to(device)
    y = item["targets"][sample][None].to(device)
    model = GroundPointNet().to(device)
    optim = torch.optim.Adam(model.parameters(), lr=config["lr"])
    initial = ground_loss(model(x), y).item()
    count_pos, count_neg = int((y == 1).sum()), int((y == 0).sum())
    if min(count_pos, count_neg) < 8:
        raise ValueError("Smoke sample needs at least eight points from each class")
    start = begin_measure(device)
    overfit_curve = []
    for step in range(1, config["steps"] + 1):
        optim.zero_grad(set_to_none=True)
        pred = model(x)
        loss = ground_loss(pred, y)
        loss.backward()
        if step == 1:
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf")).item()
            if not math.isfinite(grad) or grad <= 0:
                raise FloatingPointError("Invalid first backward pass")
            before = [p.detach().clone() for p in model.parameters()]
        optim.step()
        if step == 1:
            changed = max(float((new.detach() - old).abs().max())
                          for old, new in zip(before, model.parameters(), strict=True))
            if changed <= 0:
                raise ValueError("First optimizer update did not change parameters")
            write_json(out / "smoke.json", {"points": len(sample), "shape": list(pred.shape),
                       "initial_bce": initial, "gradient_l2": grad, "max_parameter_change": changed,
                       "trainable_parameters": sum(p.numel() for p in model.parameters()),
                       "device": str(device), **memory_peak(device)})
        if step == 1 or step % 10 == 0:
            overfit_curve.append({"step": step, "train_bce_before_update": loss.item()})
    with torch.inference_mode():
        pred = model(x)
        final_loss = ground_loss(pred, y).item()
        counts = ground_counts((pred[0] >= 0).cpu().numpy(), item["semantic_ids"][sample].numpy(),
                               dataset.config["ground_definition"])
    iou = ground_scores(counts["tp"], counts["fp"], counts["fn"])["iou"]
    passed = final_loss <= initial * config["max_loss_ratio"] and iou >= config["min_iou"]
    append_csv(out / "overfit_loss.csv", overfit_curve)
    write_json(out / "overfit.json", {"sequence": item["sequence"], "frame": item["frame"],
               "source_rows": item["rows"][sample].tolist(), "positive": count_pos, "negative": count_neg,
               "iterations": config["steps"], "initial_bce": initial, "final_bce": final_loss,
               "iou": iou, "counts": counts, "elapsed_s": elapsed(start, device),
               "passed": passed, "criterion": config, **memory_peak(device)})
    if not passed:
        raise RuntimeError("Fixed training sample failed the predeclared overfit criterion")


@torch.inference_mode()
def evaluate(model, dataset, config, device, split, predictions=None):
    """Use full scans for global max pooling, one prediction per original ROI row."""
    model.eval()
    rows = []
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    threshold_logit = math.log(config["threshold"] / (1 - config["threshold"]))
    for item in loader:
        started = perf_counter()
        x = item["features"].to(device)
        y = item["targets"].to(device)
        logits = model(x)
        valid = y >= 0
        loss_sum = (torch.nn.functional.binary_cross_entropy_with_logits(
            logits[valid], y[valid], reduction="sum").item() if bool(valid.any()) else 0.)
        prediction = (logits[0] >= threshold_logit).cpu().numpy()
        raw_rows = item["rows"][0].numpy()
        ids = item["semantic_ids"][0].numpy()
        key = item["sequence"][0], int(item["frame"][0])
        counts = ground_counts(prediction, ids, config["ground_definition"])
        if sum(counts.values()) != len(raw_rows) or not np.all(np.diff(raw_rows) > 0):
            raise ValueError(f"Prediction count or raw-row alignment failed on {key}")
        scores = ground_scores(counts["tp"], counts["fp"], counts["fn"])
        row = {"split": split, "sequence": key[0], "frame": key[1], "roi_points": len(raw_rows),
               **counts, **scores, "bce_sum": loss_sum,
               "eval_ms_excluding_load_save": 1000 * elapsed(started, device)}
        rows.append(row)
        if predictions is not None:
            np.savez_compressed(predictions / f"{key[0]}_{key[1]:06}.npz",
                                raw_rows=raw_rows.astype(np.int32),
                                predicted_ground_little_bits=np.packbits(prediction, bitorder="little"))
    totals = {k: sum(r[k] for r in rows) for k in ("tp", "fp", "fn", "tn", "ignored")}
    labelled = sum(totals[k] for k in ("tp", "fp", "fn", "tn"))
    return rows, {"frames": len(rows), "failed_frames": 0, "roi_points": sum(totals.values()),
                  "counts": totals, "bce": sum(r["bce_sum"] for r in rows) / labelled,
                  "micro": ground_scores(totals["tp"], totals["fp"], totals["fn"]),
                  "always_ground_micro": ground_scores(totals["tp"] + totals["fn"],
                                                       totals["fp"] + totals["tn"], 0),
                  "per_frame": {k: distribution(r[k] for r in rows)
                                for k in ("precision", "recall", "iou", "eval_ms_excluding_load_save")}}


def write_evaluation(model, args, config, device, splits, names):
    pred_dir = args.output_dir / "predictions"
    pred_dir.mkdir()
    for name in names:
        start = begin_measure(device)
        data = GroundDataset(args.data_root, splits[name], config)
        rows, metrics = evaluate(model, data, config, device, name, pred_dir)
        metrics.update({"wall_s_including_load_save": elapsed(start, device), **memory_peak(device)})
        append_csv(args.output_dir / "per_frame.csv", rows)
        write_json(args.output_dir / (name + ".json"), metrics)
        print(f"{name}: {metrics['micro']}", flush=True)


def train(args):
    config = json.loads(args.config.read_text(encoding="utf8"))
    splits = split_frames(config)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available in this interpreter")
    torch.set_num_threads(args.threads)
    torch.manual_seed(config["seed"])
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    source_files = [args.config.resolve(), Path(__file__).resolve(),
                    *(ROOT / "src/perception_lab/learning").glob("*.py"),
                    ROOT / "src/perception_lab/pointcloud/kitti.py",
                    ROOT / "src/perception_lab/pointcloud/processing.py",
                    ROOT / "src/perception_lab/evaluation/ground_metrics.py"]
    write_json(out / "run_config.json", {"start_utc": datetime.now(timezone.utc).isoformat(),
               "argv": sys.argv, "executable": sys.executable, "torch": str(torch.__version__),
               "numpy": np.__version__, "device": str(device), "cuda_build": torch.version.cuda,
               "cuda_available": torch.cuda.is_available(),
               "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
               "gpu_capacity_mib": (torch.cuda.get_device_properties(device).total_memory / 2**20
                                    if device.type == "cuda" else None),
               "threads": args.threads, "config": config, "protocol": "best validation micro-IoU, earliest tie",
               "sha256": {str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): sha256(p)
                          for p in source_files}})
    for name, keys in splits.items():
        append_csv(out / "frame_split.csv",
                   [{"split": name, "sequence": seq, "frame": f} for seq, f in keys])
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, weights_only=True, map_location=device)
        if checkpoint["config"] != config:
            raise ValueError("Evaluation config differs from stored checkpoint config")
        model = GroundPointNet().to(device)
        model.load_state_dict(checkpoint["model_state"])
        write_json(out / "replay.json", {"checkpoint": str(args.checkpoint.resolve()),
                   "sha256": sha256(args.checkpoint), "epoch": checkpoint["epoch"]})
        write_evaluation(model, args, config, device, splits, [args.evaluation_split])
        return
    smoke = GroundDataset(args.data_root, splits["train"][:1], config)
    smoke_and_overfit(smoke, config["overfit"], device, out)
    if args.preflight_only:
        return
    torch.manual_seed(config["seed"])
    model = GroundPointNet().to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, config["epochs"], eta_min=config["final_lr"])
    train_data = GroundDataset(args.data_root, splits["train"], config, config["sample_points"])
    val_data = GroundDataset(args.data_root, splits["validation"], config)
    generator = torch.Generator().manual_seed(config["seed"])
    loader = DataLoader(train_data, batch_size=config["batch_size"], shuffle=True, num_workers=0,
                        generator=generator)
    best_iou = -1.
    for epoch in range(1, config["epochs"] + 1):
        train_data.epoch = epoch
        start = begin_measure(device)
        model.train()
        loss_sum = 0.
        labelled = 0
        positives = 0
        lr = optim.param_groups[0]["lr"]
        for item in loader:
            x = item["features"].to(device)
            y = item["targets"].to(device)
            optim.zero_grad(set_to_none=True)
            loss = ground_loss(model(x), y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch}")
            loss.backward()
            optim.step()
            count = int((y >= 0).sum())
            loss_sum += loss.item() * count
            labelled += count
            positives += int((y == 1).sum())
        train_s = elapsed(start, device)
        train_memory = memory_peak(device)
        start = begin_measure(device)
        _, metrics = evaluate(model, val_data, config, device, "validation")
        val_s = elapsed(start, device)
        score = metrics["micro"]["iou"]
        entry = {"epoch": epoch, "lr": lr, "train_bce": loss_sum / labelled,
                 "train_labelled": labelled, "train_ground": positives, "train_other": labelled - positives,
                 "validation_bce": metrics["bce"], "validation_micro_iou": score,
                 "train_s": train_s, "validation_s": val_s, **train_memory,
                 **{"validation_" + k: v for k, v in memory_peak(device).items()}}
        append_csv(out / "epochs.csv", [entry])
        if score > best_iou:
            best_iou = score
            torch.save({"model_state": model.state_dict(), "epoch": epoch,
                        "validation_micro_iou": score, "config": config}, out / "best.pt")
        schedule.step()
        print(f"epoch={epoch} train_bce={entry['train_bce']:.5f} val_iou={score:.5f}", flush=True)
    checkpoint = torch.load(out / "best.pt", weights_only=True, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    write_json(out / "selection.json", {"epoch": checkpoint["epoch"], "validation_micro_iou": best_iou,
               "threshold": config["threshold"], "checkpoint_sha256": sha256(out / "best.pt"),
               "frozen_utc_before_test": datetime.now(timezone.utc).isoformat()})
    write_evaluation(model, args, config, device, splits, ("validation", "test"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/v3_pointnet_ground.json")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--threads", type=int, default=4)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--preflight-only", action="store_true", help="Stop after smoke and overfit.")
    modes.add_argument("--checkpoint", type=Path, help="Evaluate an existing pilot checkpoint without training.")
    parser.add_argument("--evaluation-split", choices=["validation", "test"], default="validation",
                        help="Split for checkpoint replay (default: validation).")
    train(parser.parse_args())
