"""Replay and extend the original WM architectures before changing representations."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from wm_evaluate import restoration, simple_prediction, summarize, timed
from wm_train import ROOT, build_model, digest, save_csv, save_json, select_thresholds, verified_split


def read_json(path):
    return json.loads(path.read_bytes())


def source_hashes():
    paths = (Path(__file__), ROOT / "scripts/wm_train.py", ROOT / "scripts/wm_evaluate.py",
             ROOT / "src/perception_lab/world_model/models.py")
    return {path.name: digest(path) for path in paths}


def original_protocol(run):
    freeze = read_json(run / "train/fit/frozen.json")
    audit = run / "data/report.json"
    sources = source_hashes()
    if (digest(audit) != freeze["data_audit_sha256"]
            or any(sources[name] != sha for name, sha in freeze["sources"].items())):
        raise ValueError("The V1 data receipt or training source differs from its freeze")
    return freeze, read_json(audit)


@torch.inference_mode()
def evaluate_bce(model, x, y, weight, batch_size, collect=False):
    model.eval()
    total = torch.zeros((), device=x.device)
    probabilities = []
    for inputs, target in zip(x.split(batch_size), y.split(batch_size), strict=True):
        logits = model(inputs.float())
        total += F.binary_cross_entropy_with_logits(logits, target.float(), pos_weight=weight) * len(inputs)
        if collect:
            probabilities.append(logits.sigmoid().cpu().numpy())
    return float(total.item() / len(x)), np.concatenate(probabilities) if collect else None


def train_one(entry, cfg, train, val, directory, frozen_dir):
    name, seed = entry["model"], entry["seed"]
    torch.manual_seed(seed)
    model = build_model(name, train["history"].shape[1], train["future"].shape[1]).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    x, y = (torch.from_numpy(train[key]).cuda() for key in ("history", "future"))
    vx, vy = (torch.from_numpy(val[key]).cuda() for key in ("history", "future"))
    weight = torch.tensor(cfg["positive_weight"], device=x.device)
    generator = torch.Generator().manual_seed(seed)
    with (frozen_dir / f"{name}_{seed}/epochs.csv").open(newline="", encoding="utf8") as handle:
        original_rows = list(csv.DictReader(handle))
    if len(original_rows) != cfg["epochs"]:
        raise ValueError("Unexpected V1 epoch inventory")
    rows, replay = [], []
    best = None
    started = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, 41):
        before = perf_counter()
        model.train()
        loss_sum = torch.zeros((), device=x.device)
        for indexes in torch.randperm(len(x), generator=generator).split(cfg["batch_size"]):
            indexes = indexes.to(x.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[indexes].float())
            loss = F.binary_cross_entropy_with_logits(logits, y[indexes].float(), pos_weight=weight)
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * len(indexes)
        train_bce = float(loss_sum.item() / len(x))
        val_bce, probs = evaluate_bce(model, vx, vy, weight, cfg["batch_size"], collect=True)
        eval_train_bce, _ = evaluate_bce(model, x, y, weight, cfg["batch_size"])
        if not np.isfinite([train_bce, val_bce, eval_train_bce]).all():
            raise FloatingPointError(f"Nonfinite loss for {name}/{seed}/{epoch}")
        thresholds, ious = select_thresholds(probs, val["future"], cfg["threshold_grid"])
        objective = float(np.mean(ious))
        if best is None or objective > best["val_mean_iou"]:
            best = dict(epoch=epoch, thresholds=thresholds, val_iou=ious, val_mean_iou=objective)
            state = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
        row = dict(model=name, seed=seed, epoch=epoch, train_bce=train_bce, eval_train_bce=eval_train_bce,
                   val_bce=val_bce, val_mean_iou=objective, val_iou=" ".join(map(str, ious)),
                   thresholds=" ".join(map(str, thresholds)), learning_rate=optimizer.param_groups[0]["lr"],
                   elapsed_s=perf_counter() - before)
        rows.append(row)
        if epoch <= len(original_rows):
            previous = original_rows[epoch - 1]
            prev_iou = [float(v) for v in previous["val_iou"].split()]
            replay.append(dict(model=name, seed=seed, epoch=epoch,
                               training_bce_abs_diff=abs(train_bce - float(previous["train_bce"])),
                               val_mean_iou_abs_diff=abs(objective - float(previous["val_mean_iou"])),
                               val_max_horizon_abs_diff=float(np.max(np.abs(np.array(ious) - prev_iou))),
                               thresholds_match=thresholds == [float(v) for v in previous["thresholds"].split()]))
        print(f"{name} {seed} e{epoch:02d} train/eval/val BCE {train_bce:.5f}/{eval_train_bce:.5f}/{val_bce:.5f}"
              f" | 07 IoU {objective:.5f} | lr {row['learning_rate']:.4f}", flush=True)
        if epoch - best["epoch"] >= 8:
            break
    path = directory / "weights.pt"
    torch.save(state, path)
    save_csv(directory / "epochs.csv", rows)
    result = dict(model=name, seed=seed, epochs_run=len(rows), stop_reason="patience_8" if len(rows) < 40 else "epoch_cap",
                  final_learning_rate=rows[-1]["learning_rate"], checkpoint_sha256=digest(path),
                  train_wall_s=perf_counter() - started,
                  peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20, **best)
    save_json(directory / "checkpoint.json", result)
    return result, replay


def fit(run, output):
    freeze, audit = original_protocol(run)
    train, train_sha = verified_split(run / "data", "train", audit["evidence_sha256"])
    val, val_sha = verified_split(run / "data", "validation", audit["evidence_sha256"])
    if (set(train["sequence"]) != {"04", "05", "08", "09"} or set(val["sequence"]) != {"07"}
            or {"train": train_sha, "validation": val_sha} != freeze["data_hashes"]):
        raise ValueError("Unexpected sequence roles or cache hashes")
    output.mkdir(parents=True, exist_ok=False)
    cfg = freeze["config"]
    sources = source_hashes()
    results, replay_rows = [], []
    for entry in freeze["checkpoints"]:
        destination = output / f"{entry['model']}_{entry['seed']}"
        destination.mkdir()
        torch.cuda.empty_cache()
        result, replay = train_one(entry, cfg, train, val, destination, run / "train/fit")
        results.append(result)
        replay_rows.extend(replay)
    save_csv(output / "replay_vs_v1.csv", replay_rows)
    save_json(output / "frozen.json", dict(
        checkpoints=results, sources=sources, max_epochs=40, patience=8, threshold_grid=cfg["threshold_grid"],
        learning_rate=cfg["learning_rate"], torch=torch.__version__, gpu=torch.cuda.get_device_name(),
        v1_freeze_sha256=digest(run / "train/fit/frozen.json"),
        data_hashes={"train": train_sha, "validation": val_sha},
        checkpoint_rule="strictly greater mean of +1/+3/+5 validation micro-IoU; first tie; patience 8",
        # The fit subprocess never opens the 01 cache or any files from 00.
        evaluation_role="01: development diagnosis, scored only in separate subprocess after freezing"))


def static_score(prediction, truth, eligible):
    return ((prediction & truth & eligible).sum(axis=(0, 2, 3)),
            (prediction & ~truth & eligible).sum(axis=(0, 2, 3)),
            (~prediction & truth & eligible).sum(axis=(0, 2, 3)))


def score(run, fit_dir, output):
    freeze, audit = original_protocol(run)
    extended = read_json(fit_dir / "frozen.json")
    if (extended["sources"] != source_hashes() or extended["data_hashes"] != freeze["data_hashes"]
            or extended["v1_freeze_sha256"] != digest(run / "train/fit/frozen.json")):
        raise ValueError("Extended diagnostic freeze is incompatible")
    cfg = freeze["config"]
    test, test_sha = verified_split(run / "data", "test", audit["evidence_sha256"])
    if set(test["sequence"]) != {"01"} or test["horizons"].tolist() != freeze["horizons"]:
        raise ValueError("Only the existing whitelist with 01 is allowed")
    with np.load(run / "data/test.npz", allow_pickle=False) as archive:
        static = ~(test["dynamic"] | archive["history_dynamic"].any(axis=1)[:, None])
    history = test["history"]
    x = torch.from_numpy(history).cuda()
    n_horizons = len(freeze["horizons"])
    output.mkdir(parents=True, exist_ok=False)
    methods, frames, sectors, sector_frames, latency = [], [], [], [], []

    def record(version, name, seed, prediction):
        totals, local = summarize(name, seed, prediction, test)
        for row, (tp, fp, fn) in zip(totals, zip(*static_score(prediction, test["future"], static)), strict=True):
            row.update(version=version, static_tp=int(tp), static_fp=int(fp), static_fn=int(fn),
                       static_iou=float(tp / (tp + fp + fn)) if tp + fp + fn else None)
        methods.extend(totals)
        frames.extend(dict(version=version, **row) for row in local)
        aggregate, local = restoration(test, {name: prediction}, freeze["grid"])
        sectors.extend(dict(version=version, seed=seed, **row) for row in aggregate if row["model"] != "corrupted")
        sector_frames.extend(dict(version=version, seed=seed, **row) for row in local if row["model"] != "corrupted")

    for name in ("persistence", "fusion"):
        record("baseline", name, 0, simple_prediction(name, history, n_horizons, cfg["fusion_votes"]))
        duration = timed(lambda h: simple_prediction(name, h, n_horizons, cfg["fusion_votes"]),
                         history, cfg, torch.device("cpu"))
        latency.append(dict(version="baseline", model=name, seed=0, **duration))

    pictures = {}
    for version, directory, entries in (("v1_epoch12", run / "train/fit", freeze["checkpoints"]),
                                        ("extended", fit_dir, extended["checkpoints"])):
        for entry in entries:
            name, seed = entry["model"], entry["seed"]
            path = directory / f"{name}_{seed}/weights.pt"
            if digest(path) != entry["checkpoint_sha256"]:
                raise ValueError(f"Weight checksum differs: {path}")
            model = build_model(name, history.shape[1], n_horizons).cuda().eval()
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            thresholds = torch.tensor(entry["thresholds"], dtype=torch.float32, device="cuda")[None, :, None, None]
            with torch.inference_mode():
                prediction = np.concatenate([(model(batch.float()).sigmoid() >= thresholds).cpu().numpy()
                                             for batch in x.split(cfg["batch_size"])])
            record(version, name, seed, prediction)
            if seed == cfg["seeds"][0]:
                pictures[f"{version}_{name}"] = prediction

            @torch.inference_mode()
            def single(h):
                return (model(torch.from_numpy(h).cuda().float()).sigmoid() >= thresholds).cpu()

            torch.cuda.empty_cache()
            duration = timed(single, history, cfg, torch.device("cuda"))
            latency.append(dict(version=version, model=name, seed=seed, **duration))
            del model, thresholds
    save_csv(output / "metrics.csv", methods)
    save_csv(output / "frame_metrics.csv", frames)
    save_csv(output / "restoration.csv", sectors)
    save_csv(output / "restoration_frames.csv", sector_frames)
    save_csv(output / "latency.csv", latency)
    np.savez_compressed(output / "primary_predictions.npz", current=history[:, -1], truth=test["future"],
                        dynamic=test["dynamic"], frame=test["frame"], horizons=test["horizons"], **pictures)
    save_json(output / "receipt.json", dict(
        test_sha256=test_sha, sources=source_hashes(), checkpoints_sha256=digest(fit_dir / "frozen.json"),
        windows=len(history), sequence="01", role="development diagnosis after freezing, no model selection",
        static_mask="exclude any moving-labeled cell in any history input or in the horizon target",
        latency_scope="cached BEV single window, CUDA timing includes upload and download; no rasterization",
        primary_seed=cfg["seeds"][0]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("fit", "score"))
    parser.add_argument("--v1-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fit", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        parser.error("The existing CUDA environment is required")
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    if args.operation == "fit":
        fit(args.v1_run, args.output)
    elif args.fit is not None:
        score(args.v1_run, args.fit, args.output)
    else:
        parser.error("score requires --fit")
