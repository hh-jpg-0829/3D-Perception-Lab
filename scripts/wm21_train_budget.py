"""Re-run the frozen models, preserving epoch 12 and the best of the same trajectory."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from wm_train import ROOT, build_model, digest, save_csv, save_json, select_thresholds, verified_split


CONFIG = ROOT / "configs/wm21_training.json"
SCORE_PATHS = ("scripts/wm21_score.py", "configs/wm21_evaluation.json")


def read_json(path):
    return json.loads(path.read_bytes())


def retrieve_splits(run, cfg):
    """Only training and validation files are eligible for this function."""
    audit = read_json(run / "data/report.json")
    frozen = read_json(run / "train/fit/frozen.json")
    if frozen["data_audit_sha256"] != digest(run / "data/report.json"):
        raise ValueError("Historical data audit hash mismatch")
    arrays = {}
    for split, sequences in cfg["split"].items():
        if split not in ("train", "validation"):
            raise ValueError("Unexpected split in training")
        data, checksum = verified_split(run / "data", split, audit["evidence_sha256"])
        if sorted(set(data["sequence"])) != sequences or checksum != frozen["data_hashes"][split]:
            raise ValueError("Split does not match the frozen sequence protocol")
        arrays[split] = data
    return arrays, frozen["data_hashes"]


def source_receipt(extra=()):
    paths = ("scripts/wm_train.py", "scripts/wm21_train_budget.py", "scripts/wm_freeze.py",
             "src/perception_lab/__init__.py", "src/perception_lab/world_model/__init__.py",
             "src/perception_lab/world_model/models.py", "configs/wm21_training.json",
             *SCORE_PATHS, *extra)
    return {p: digest(ROOT / p) for p in paths}


def snapshot_sources(output, sources):
    for relative, checksum in sources.items():
        destination = output / "sources" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        content = (ROOT / relative).read_bytes()
        with destination.open("xb") as file:
            file.write(content)
        if digest(destination) != checksum:
            raise RuntimeError("Source changed during registration")


def save_state(model, path):
    with path.open("xb") as file:
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, file)
    return digest(path)


@torch.inference_mode()
def validation(model, x, y, batch, positive):
    model.eval()
    total = torch.zeros((), device=x.device)
    probabilities = []
    for inputs, truth in zip(x.split(batch), y.split(batch), strict=True):
        logits = model(inputs.float())
        loss = F.binary_cross_entropy_with_logits(logits, truth.float(), pos_weight=positive)
        total += loss * len(inputs)
        probabilities.append(logits.sigmoid().cpu().numpy())
    return total.item() / len(x), np.concatenate(probabilities)


def run_one(model_name, seed, cfg, arrays, out, preregistration_sha):
    torch.manual_seed(seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    train, val = arrays["train"], arrays["validation"]
    x, y, vx, vy = [torch.from_numpy(data[key]).cuda()
                     for data in (train, val) for key in ("history", "future")]
    model = build_model(model_name, x.shape[1], y.shape[1]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    rng = torch.Generator().manual_seed(seed)
    positive = torch.tensor(cfg["positive_weight"], device=x.device)
    rows, saved = [], {}
    batch = cfg["batch_size"]
    begin = perf_counter()
    for epoch in range(1, cfg["max_epochs"] + 1):
        tick = perf_counter()
        model.train()
        running = torch.zeros((), device=x.device)
        for idx in torch.randperm(len(x), generator=rng).split(batch):
            idx = idx.to(x.device)
            opt.zero_grad(set_to_none=True)
            logits = model(x[idx].float())
            loss = F.binary_cross_entropy_with_logits(logits, y[idx].float(), pos_weight=positive)
            loss.backward()
            opt.step()
            running += loss.detach() * len(idx)
        bce, prob = validation(model, vx, vy, batch, positive)
        thresholds, ious = select_thresholds(prob, val["future"], cfg["threshold_grid"])
        value = float(np.mean(ious))
        record = dict(epoch=epoch, thresholds=thresholds, val_iou=ious, val_mean_iou=value)
        train_bce = running.item() / len(x)
        if not np.all(np.isfinite([value, train_bce, bce])):
            raise FloatingPointError("Nonfinite training or validation statistic")
        if "best" not in saved or value > saved["best"]["val_mean_iou"]:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            saved["best"] = dict(record)
        if epoch == 12:
            saved["epoch12"] = dict(record, sha256=save_state(model, out / "epoch12.pt"))
        rows.append(dict(epoch=epoch, train_bce=train_bce, val_bce=bce,
                         val_iou_1=ious[0], val_iou_3=ious[1], val_iou_5=ious[2],
                         thresholds=json.dumps(thresholds), learning_rate=opt.param_groups[0]["lr"],
                         elapsed_s=perf_counter() - tick))
        if epoch >= 12 and epoch - saved["best"]["epoch"] >= cfg["patience"]:
            break
    model.load_state_dict(best_state, strict=True)
    saved["best"]["sha256"] = save_state(model, out / "best.pt")
    result = dict(model=model_name, variant=model_name, architecture=model_name, seed=seed,
                  preregistration_sha256=preregistration_sha, input="binary", epochs=saved,
                  epochs_run=len(rows), train_wall_s=perf_counter()-begin,
                  parameters=sum(p.numel() for p in model.parameters()), train_samples=len(x),
                  val_samples=len(vx), peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    save_csv(out / "epochs.csv", rows)
    save_json(out / "checkpoint.json", result)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--v1-run", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    cfg = read_json(CONFIG)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    sources = source_receipt()
    arrays, data_hashes = retrieve_splits(args.v1_run, cfg)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    snapshot_sources(output, sources)
    plan = dict(config=cfg, sources=sources, data=data_hashes, device=torch.cuda.get_device_name(),
                torch=str(torch.__version__), cuda=torch.version.cuda, argv=sys.argv,
                train_sequences=cfg["split"]["train"], validation_sequences=["07"],
                threshold_sequences=["07"], stage="budget", max_epochs=cfg["max_epochs"])
    save_json(output / "preregistration.json", plan)
    registration_hash = digest(output / "preregistration.json")
    checkpoints = {}
    for name in cfg["budget_models"]:
        for seed in cfg["seeds"]:
            out = output / f"{name}_{seed}"
            out.mkdir()
            result = run_one(name, seed, cfg, arrays, out, registration_hash)
            print(f"{name}/{seed}: {result['epochs_run']} epochs, best {result['epochs']['best']['epoch']}", flush=True)
            checkpoints[(out.relative_to(output) / "checkpoint.json").as_posix()] = digest(out / "checkpoint.json")
    if source_receipt() != sources:
        raise RuntimeError("Registered sources changed during training")
    save_json(output / "frozen.json", dict(preregistration_sha256=registration_hash, checkpoints=checkpoints))


if __name__ == "__main__":
    main()
