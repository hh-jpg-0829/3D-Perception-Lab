"""Train preregistered V2.1 auxiliary, observability and attention ablations on 04/05/08/09."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from wm21_train_budget import CONFIG, read_json, retrieve_splits, save_state, snapshot_sources, source_receipt
from wm_train import ROOT, digest, save_csv, save_json, select_thresholds
from perception_lab.world_model.wm21_models import ATTENTION_DYN, BINARY_DYN, OBSERVATION, input_kind, make_forecaster


EXTRA = ("scripts/wm21_train_variants.py", "src/perception_lab/world_model/wm21_models.py")


def assemble_split(data, free=None):
    """Input uses chronological scans only. Future geometry and semantic masks enter targets only."""
    pack = {key: torch.from_numpy(data[key]).cuda() for key in ("history", "future", "dynamic")}
    if free is not None:
        for key in ("sequence", "frame"):
            if not np.array_equal(data[key], free[key]):
                raise ValueError("Observability and binary sample identities differ")
        for key in ("history", "future"):
            f = free[key + "_free"]
            if f.dtype != np.bool_ or f.shape != data[key].shape or (f & data[key]).any():
                raise ValueError("Occupied and free masks must be disjoint and share the binary grid")
            pack[key + "_free"] = torch.from_numpy(f).cuda()
    return pack


def inputs(pack, idx, variant):
    occupied = pack["history"][idx]
    if input_kind(variant) == "tristate":
        free = pack["history_free"][idx]
        return torch.stack((occupied, free, ~(occupied | free)), dim=2).float()
    return occupied.unsqueeze(2).float()


def loss_parts(outputs, truth, moving, free, cfg, variant):
    logits = outputs["occupancy"]
    point_loss = F.binary_cross_entropy_with_logits(logits, truth.float(),
                         pos_weight=logits.new_tensor(cfg["positive_weight"]), reduction="none")
    if variant in OBSERVATION:
        known = truth | free
        occupancy = (point_loss * known).sum() / known.sum().clamp_min(1)
    else:
        occupancy = point_loss.mean()
    parts = {"occupancy": occupancy}
    total = occupancy
    if "dynamic" in outputs:
        d = F.binary_cross_entropy_with_logits(outputs["dynamic"], moving.float(),
                         pos_weight=logits.new_tensor(cfg["dynamic_positive_weight"]))
        parts["dynamic"] = d
        total = total + cfg["dynamic_loss_weights"][variant[-3:]] * d
    if "observable" in outputs:
        v = F.binary_cross_entropy_with_logits(outputs["observable"], known.float())
        parts["observable"] = v
        total = total + cfg["observability_loss_weight"] * v
    return {"total": total, **parts}


def forward_batch(model, pack, idx, variant, cfg):
    result = model(inputs(pack, idx, variant))
    free = pack["future_free"][idx] if variant in OBSERVATION else None
    return result, loss_parts(result, pack["future"][idx], pack["dynamic"][idx], free, cfg, variant)


def accumulate(totals, pieces, n):
    for key, v in pieces.items():
        totals[key] = totals.get(key, 0) + v.detach() * n


def means(totals, size):
    return {k: v.item() / size for k, v in totals.items()}


@torch.inference_mode()
def validation(model, pack, variant, cfg, dynamic=False):
    model.eval()
    totals, probabilities = {}, []
    for start in range(0, len(pack["history"]), cfg["batch_size"]):
        idx = slice(start, start + cfg["batch_size"])
        pred, parts = forward_batch(model, pack, idx, variant, cfg)
        collect = "dynamic" if dynamic else "occupancy"
        p = pred[collect].sigmoid()
        probabilities.append(p.cpu().numpy())
        accumulate(totals, parts, len(p))
    return means(totals, len(pack["history"])), np.concatenate(probabilities)


def calibrate_dynamic(probabilities, target, thresholds, precision_floor):
    """Use validation only; an undefined or unachievable fixed-precision point is null."""
    operating, fixed, detail = [], [], []
    for h in range(target.shape[1]):
        truth = target[:, h]
        positive = int(np.count_nonzero(truth))
        options = []
        for t in thresholds:
            p = probabilities[:, h] >= t
            tp = int(np.count_nonzero(p & truth))
            pp = int(np.count_nonzero(p))
            options.append(dict(threshold=t, tp=tp, fp=pp-tp, fn=positive-tp,
                                precision=tp/pp if pp else None, recall=tp/positive if positive else None,
                                f1=2*tp/(pp+positive) if pp+positive else None))
        # The first (lowest) grid threshold breaks equal validation F1 ties.
        best = max(options, key=lambda row: row["f1"] if row["f1"] is not None else -1)
        candidates = [r for r in options if r["precision"] is not None and r["precision"] >= precision_floor
                      and r["recall"] is not None]
        fixed.append(max(candidates, key=lambda row: row["recall"])["threshold"] if candidates else None)
        operating.append(best["threshold"])
        detail.extend(dict(horizon=(1, 3, 5)[h], **row) for row in options)
    return operating, fixed, detail


def train_variant(variant, seed, cfg, packs, val, out, reg_hash):
    torch.manual_seed(seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = make_forecaster(variant).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    generator = torch.Generator().manual_seed(seed)
    train, validation_pack = packs["train"], packs["validation"]
    n = len(train["history"])
    epochs, best = [], None
    start = perf_counter()
    for epoch in range(1, cfg["max_epochs"] + 1):
        tic = perf_counter()
        model.train()
        total = {}
        for idx in torch.randperm(n, generator=generator).split(cfg["batch_size"]):
            idx = idx.cuda()
            opt.zero_grad(set_to_none=True)
            _, parts = forward_batch(model, train, idx, variant, cfg)
            parts["total"].backward()
            opt.step()
            accumulate(total, parts, len(idx))
        train_losses = means(total, n)
        val_losses, p = validation(model, validation_pack, variant, cfg)
        levels, ious = select_thresholds(p, val["future"], cfg["threshold_grid"])
        objective = float(np.mean(ious))
        if not np.isfinite([objective, *val_losses.values(), *train_losses.values()]).all():
            raise FloatingPointError(f"Nonfinite value for {variant}/{seed} at epoch {epoch}")
        if best is None or objective > best["val_mean_iou"]:
            best = dict(epoch=epoch, thresholds=levels, val_iou=ious, val_mean_iou=objective)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        epochs.append(dict(epoch=epoch,
                           **{"train_" + k + "_bce": v for k, v in train_losses.items()},
                           **{"val_" + k + "_bce": v for k, v in val_losses.items()},
                           val_iou_1=ious[0], val_iou_3=ious[1], val_iou_5=ious[2],
                           thresholds=json.dumps(levels), learning_rate=opt.param_groups[0]["lr"],
                           elapsed_s=perf_counter()-tic))
        if epoch - best["epoch"] >= cfg["patience"]:
            break
    model.load_state_dict(best_state, strict=True)
    best["sha256"] = save_state(model, out / "best.pt")
    dt = ft = None
    if variant in (*BINARY_DYN, *ATTENTION_DYN):
        _, probs = validation(model, validation_pack, variant, cfg, dynamic=True)
        dt, ft, certificate = calibrate_dynamic(probs, val["dynamic"], cfg["dynamic_threshold_grid"],
                                              cfg["fixed_precision"])
        save_csv(out / "dynamic_calibration_07.csv", certificate)
    save_csv(out / "epochs.csv", epochs)
    receipt = dict(variant=variant, model=variant, architecture=variant, seed=seed, input=input_kind(variant),
                   preregistration_sha256=reg_hash, epochs={"best":best}, epochs_run=len(epochs),
                   train_wall_s=perf_counter()-start, train_samples=n, val_samples=len(val["future"]),
                   peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                   peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                   parameters=sum(p.numel() for p in model.parameters()),
                   dynamic_thresholds=dt, fixed_precision_thresholds=ft)
    save_json(out / "checkpoint.json", receipt)
    return receipt


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", choices=("dynamic", "observation", "spacetime"), required=True)
    cli.add_argument("--v1-run", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--observation", type=Path)
    args = cli.parse_args()
    if args.output.name != args.stage or (args.stage=="observation") != bool(args.observation):
        cli.error("stage, output folder name and observation inputs disagree")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cfg = read_json(CONFIG)
    arrays, hashes = retrieve_splits(args.v1_run, cfg)
    extra = EXTRA + (("configs/wm21_attention_ablation.json",) if args.stage == "spacetime" else ())
    sources = source_receipt(extra)
    variants = list(cfg[args.stage + "_models"])
    if args.stage == "spacetime":
        variants += read_json(ROOT / "configs/wm21_attention_ablation.json")["additional_variants"]
    obs, obs_hashes, obs_sources = {}, {}, {}
    if args.observation:
        registration_file = args.observation / "preregistered.json"
        prereg = read_json(registration_file)
        obs_sources = prereg["sources"]
        if not obs_sources or any(digest(ROOT / p) != h for p,h in obs_sources.items()):
            raise ValueError("Ray preprocessing sources have changed")
        for split in arrays:
            path = args.observation / (split + ".npz")
            receipt = read_json(args.observation / (split + "_receipt.json"))
            obs_hashes[split] = digest(path)
            if (receipt["sha256"] != obs_hashes[split] or receipt["split"] != split
                    or receipt["original_cache_sha256"] != hashes[split]
                    or receipt["preregistration_sha256"] != digest(registration_file)
                    or receipt["occupied_bitwise_equal"] is not True):
                raise ValueError("Observability hash mismatch")
            with np.load(path, allow_pickle=False) as f:
                obs[split] = {k: f[k] for k in ("sequence", "frame", "history_free", "future_free")}
    packs = {k: assemble_split(v, obs.get(k)) for k, v in arrays.items()}
    args.output.mkdir(parents=True, exist_ok=False)
    snapshot_sources(args.output, {**sources, **obs_sources})
    plan = dict(stage=args.stage, config=cfg, variants=variants, data=hashes, sources=sources,
                train_sequences=cfg["split"]["train"], validation_sequences=cfg["split"]["validation"],
                observation=obs_hashes, observation_sources=obs_sources,
                torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), argv=sys.argv)
    path = args.output / "preregistration.json"
    save_json(path, plan)
    reg_hash = digest(path)
    checkpoints = {}
    for variant in plan["variants"]:
        for seed in cfg["seeds"]:
            out = args.output / f"{variant}_{seed}"
            out.mkdir()
            entry = train_variant(variant, seed, cfg, packs, arrays["validation"], out, reg_hash)
            print(f"{variant}/{seed}: {entry['epochs_run']} epochs, best {entry['epochs']['best']['epoch']}", flush=True)
            checkpoints[(out.relative_to(args.output) / "checkpoint.json").as_posix()] = digest(out / "checkpoint.json")
    if source_receipt(extra) != sources:
        raise RuntimeError("Registered sources changed during training")
    save_json(args.output / "frozen.json", dict(preregistration_sha256=reg_hash, checkpoints=checkpoints))


if __name__ == "__main__":
    main()
