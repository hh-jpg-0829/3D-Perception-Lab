"""Score frozen V2.1 model/threshold pairs; read diagnostic targets only after preflight."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
PROTOCOL = "configs/wm21_evaluation.json"


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def check(path, expected):
    if sha(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def read(path):
    return json.loads(path.read_bytes())


def check_stage(stage):
    protocol = read(ROOT / PROTOCOL)
    reg_path = stage / "preregistration.json"
    reg = read(reg_path)
    required = {"scripts/wm21_score.py", PROTOCOL, "src/perception_lab/world_model/models.py"}
    if stage.name != "budget":
        required.add("src/perception_lab/world_model/wm21_models.py")
    if (not required.issubset(reg["sources"]) or
            any(sorted(reg[k]) != protocol[k] for k in ("train_sequences", "validation_sequences"))):
        raise ValueError("Incomplete source or split registration")
    for rel, expected in reg["sources"].items():
        check(ROOT / rel, expected)
    freeze = read(stage / "frozen.json")
    check(reg_path, freeze["preregistration_sha256"])
    frozen = freeze["checkpoints"]
    if not frozen:
        raise ValueError("No frozen checkpoints")
    entries = []
    for rel, expected in sorted(frozen.items()):
        path = stage / rel
        check(path, expected)
        meta = read(path)
        check(reg_path, meta["preregistration_sha256"])
        if meta["seed"] not in protocol["seeds"]:
            raise ValueError("Unregistered seed")
        for tag, info in meta["epochs"].items():
            if tag not in {"best", "epoch12"}:
                raise ValueError(f"Unknown weight group {tag}")
            thresholds = np.asarray(info["thresholds"], dtype=float)
            if thresholds.shape != (3,) or not np.all((thresholds > 0) & (thresholds < 1)):
                raise ValueError("Invalid occupancy thresholds")
            check(path.parent / (tag + ".pt"), info["sha256"])
            # Validate architecture and actual state tensors before loading any targets.
            model_for(stage, meta, path.parent, tag, "cpu")
        entries.append((meta, path.parent))
    return protocol, reg, entries


def model_for(stage, meta, directory, tag, device):
    if stage.name == "budget":
        from perception_lab.world_model.models import build_model
        model = build_model(meta["model"], 4, 3)
    else:
        from perception_lab.world_model.wm21_models import make_forecaster
        model = make_forecaster(meta["variant"])
    state = torch.load(directory / (tag + ".pt"), weights_only=True, map_location="cpu")
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def counts(pred, mask, truth, prefix):
    return {prefix + suffix: value.sum(axis=(-2, -1)) for suffix, value in
            (("tp", pred & truth & mask), ("fp", pred & ~truth & mask), ("fn", ~pred & truth & mask))}


def window_counts(pred, dynamic_pred, fixed, observable_pred, data, obs):
    truth, moving = data["future"], data["dynamic"]
    static = ~(moving | data["history_dynamic"].any(axis=1)[:, None])
    new = moving & ~data["history"][:, -1, None]
    total = {**counts(pred, True, truth, "occ_"), **counts(pred, static, truth, "static_"),
             "moving_hits": (pred & moving).sum((-2,-1)), "moving_total": moving.sum((-2,-1)),
             "new_hits": (pred & new).sum((-2,-1)), "new_total": new.sum((-2,-1))}
    if dynamic_pred is not None:
        total.update(counts(dynamic_pred, True, moving, "dyn_"))
        total["dyn_new_hits"] = (dynamic_pred & new).sum((-2,-1))
        if fixed is not None:
            values, valid = fixed
            total.update(counts(values, True, moving, "fix_"))
            # -1 is reserved for no operating point achieving the precision target on 07.
            for key in ("fix_tp", "fix_fp", "fix_fn"):
                total[key][:, ~valid] = -1
    if obs is not None:
        free = obs["future_free"]
        known = truth | free
        total.update(counts(pred, known, truth, "known_occ_"))
        total.update(counts(~pred, known, free, "known_free_"))
        total["unknown"] = (~known).sum((-2,-1))
        total["unknown_pred_occ"] = (pred & ~known).sum((-2,-1))
        if observable_pred is not None:
            total.update(counts(observable_pred, True, known, "observable_"))
    return total


def threshold(prob, levels):
    return prob >= np.asarray(levels, np.float32)[None, :, None, None]


def as_rows(values, data):
    for n, frame in enumerate(data["frame"]):
        for h, step in enumerate(data["horizons"]):
            yield dict(sequence=str(data["sequence"][n]), anchor=int(frame), target=int(frame+step),
                       horizon=int(step), **{k:int(v[n,h]) for k,v in values.items()})


def write_csv(path, records):
    with path.open("x", newline="", encoding="utf8") as file:
        writer = None
        for row in records:
            if writer is None:
                writer = csv.DictWriter(file, list(row))
                writer.writeheader()
            writer.writerow(row)


def record(dest, pred, dp, fixed, visible, data, obs, cfg):
    dest.mkdir()
    values = window_counts(pred, dp, fixed, visible, data, obs)
    write_csv(dest/"windows.csv", as_rows(values, data))
    masks = {"occupancy":pred}
    if dp is not None:
        masks["dynamic"] = dp
    if visible is not None:
        masks["observable"] = visible
    if fixed is not None:
        masks["fixed"] = fixed[0]
    np.savez_compressed(dest/"masks.npz", **{k:np.packbits(v, axis=-1) for k,v in masks.items()})
    # A complete synthetic current observation is formed at t+1: real outside
    # the sector, predicted inside. All four inputs end at t.
    x = (-8 + .5*(np.arange(96)+.5))[:,None]
    y = (-24 + .5*(np.arange(96)+.5))[None,:]
    angle = np.rad2deg(np.arctan2(y,x))
    records = []
    for width in cfg["recovery_sector_widths_deg"]:
        wedge = np.abs(angle - cfg["recovery_sector_center_deg"]) < width / 2
        for n, (p, t) in enumerate(zip(pred[:,0], data["future"][:,0], strict=True)):
            records.append(dict(anchor=int(data["frame"][n]), target=int(data["frame"][n])+1,
                                width=width, tp=int((p&t&wedge).sum()), fp=int((p&~t&wedge).sum()),
                                fn=int((~p&t&wedge).sum()), observed_outside=int((t&~wedge).sum())))
    write_csv(dest/"sectors.csv", records)


def load_inputs(args, cfg, reg):
    report = args.data/"report.json"
    check(report, cfg["data_report_sha256"])
    evidence = read(report)["evidence_sha256"]
    for s in ("train", "validation"):
        if reg["data"][s] != evidence[s+".npz"]:
            raise ValueError("Training sources disagree with data audit")
    cache = args.data/(args.split+".npz")
    check(cache, evidence[cache.name])
    with np.load(cache, allow_pickle=False) as f:
        data = dict(f)
    sequences = cfg["diagnosis_sequences" if args.split=="test" else "validation_sequences"]
    if (sorted(set(data["sequence"])) != sequences or list(data["horizons"]) != cfg["horizons"]
            or list(data["history_offsets"]) != cfg["history"]):
        raise ValueError("Evaluation samples differ from registered protocol")
    obs = None
    if args.observation:
        receipt = read(args.observation / "receipt.json")
        for key, expected in receipt["sources"].items():
            check(ROOT / key, expected)
        for split, expected in reg.get("observation", {}).items():
            if receipt["hashes"][split+".npz"] != expected:
                raise ValueError("Observation cache differs from training registration")
        if args.stage.name == "observation" and set(reg.get("observation", {})) != {"train","validation"}:
            raise ValueError("Training observation caches were not registered")
        check(args.observation/(args.split+".npz"), receipt["hashes"][args.split+".npz"])
        with np.load(args.observation/(args.split+".npz"), allow_pickle=False) as f:
            obs = dict(f)
        for k in ("frame","sequence"):
            if not np.array_equal(data[k],obs[k]):
                raise ValueError("Observation cache identities disagree")
        for key, fkey in (("history","history_free"),("future","future_free")):
            if (obs[fkey].dtype != np.bool_ or data[key].shape != obs[fkey].shape
                    or np.any(data[key] & obs[fkey])):
                raise ValueError("Invalid free evidence")
    return data, obs


@torch.inference_mode()
def execute(model, arr, device, old):
    result = model(torch.from_numpy(arr).to(device, dtype=torch.float32))
    if old:
        result = {"occupancy":result}
    return {k:v.sigmoid().cpu().numpy() for k,v in result.items() if v is not None}


def run(args):
    cfg, reg, entries = check_stage(args.stage)
    data, obs = load_inputs(args,cfg,reg)
    args.output.mkdir(parents=True, exist_ok=False)
    hist = data["history"]
    if args.stage.name == "budget":
        for name, last in (("persistence",hist[:,-1]),("fusion",hist.sum(axis=1)>=2),
                           ("empty_sector",np.zeros_like(hist[:,-1]))):
            record(args.output/name, np.repeat(last[:,None],3,axis=1),None,None,None,data,obs,cfg)
    resources = []
    for meta, directory in entries:
        old = args.stage.name == "budget"
        if meta["input"] in {"tristate","tri_state"}:
            if obs is None:
                raise ValueError("Missing three-state cache")
            arr = np.stack((hist,obs["history_free"],~(hist|obs["history_free"])),axis=2)
        else:
            arr = hist if old else hist[:,:,None]
        for tag, info in meta["epochs"].items():
            model = model_for(args.stage,meta,directory,tag,args.device)
            def predict(x):
                return execute(model,x,args.device,old)
            names = cfg["timing_windows"]
            idx = np.linspace(0,len(arr)-1,min(names,len(arr)),dtype=int)
            rt = []
            for i in idx[:cfg["warmup_windows"]]:
                predict(arr[i:i+1])
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            for i in idx:
                tic = perf_counter()
                predict(arr[i:i+1])
                rt.append((perf_counter()-tic)*1000)
            resources.append(dict(run=directory.name, weight=tag, device=args.device,
                                  parameters=sum(p.numel() for p in model.parameters()),
                                  windows=len(rt), mean_ms=np.mean(rt), p50_ms=np.median(rt), p95_ms=np.percentile(rt,95),
                                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if args.device=="cuda" else None))
            chunks = [predict(arr[i:i+16]) for i in range(0,len(arr),16)]
            prob = {k:np.concatenate([v[k] for v in chunks]) for k in chunks[0]}
            dp = fixed = visible = None
            if "dynamic" in prob:
                dp = threshold(prob["dynamic"],meta["dynamic_thresholds"])
                levels = meta["fixed_precision_thresholds"]
                fixed = threshold(prob["dynamic"],[2 if v is None else v for v in levels]),np.array([v is not None for v in levels])
            if "observable" in prob:
                visible = prob["observable"] >= .5
            for tkey, tinfo in (meta["epochs"].items() if old else [(tag,info)]):
                pred = threshold(prob["occupancy"], tinfo["thresholds"])
                record(args.output/f"{directory.name}__{tag}__{tkey}",pred,dp,fixed,visible,data,obs,cfg)
            del model, chunks, prob
    write_csv(args.output/"latency.csv",resources)
    (args.output/"receipt.json").write_text(json.dumps(dict(
        stage=args.stage.name, split=args.split, freeze=sha(args.stage/"frozen.json"),
        cache=sha(args.data/(args.split+".npz")), observation=sha(args.observation/(args.split+".npz")) if obs else None,
        scope="cached BEV upload, model logits, sigmoid and all output heads copied to CPU; excludes rasterization and CPU threshold",
        argv=sys.argv),indent=2),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ("stage","data","output"):
        parser.add_argument("--"+flag,type=Path,required=True)
    parser.add_argument("--split",choices=["validation","test"],required=True)
    parser.add_argument("--observation",type=Path)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    torch.set_num_threads(2)
    run(parser.parse_args())
