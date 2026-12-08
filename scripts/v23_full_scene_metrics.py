"""Pool raw BEV confusion counts and bootstrap whole paired driving scenes."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def ratio(counts):
    denominator = counts.sum(axis=-1)
    return np.divide(counts[..., 0], denominator, where=denominator != 0,
                     out=np.full(denominator.shape, np.nan, dtype=float))


def report_number(value):
    return float(value) if np.isfinite(value) else None


def read_counts(path):
    scene_counts = defaultdict(lambda: np.zeros(3, np.int64))
    support = {}
    identity = set()
    with path.open(newline="", encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            scene, anchor, domain = row["scene"], row["anchor"], row["domain"]
            horizon = int(row["sweep_offset"])
            key = scene, anchor, horizon, domain
            if key in support:
                raise ValueError(f"Duplicate frame/domain: {key}")
            tp, fp, fn, n = (int(row[k]) for k in ("tp", "fp", "fn", "evaluated_cells"))
            if min(tp, fp, fn, n) < 0 or tp+fp+fn > n:
                raise ValueError(f"Invalid confusion counts: {key}")
            support[key] = n, tp+fn
            scene_counts[horizon,domain,scene] += tp, fp, fn
            identity.add((row["method"],row["seed"]))
    if len(identity) != 1:
        raise ValueError("One nonempty method/seed table expected")
    return scene_counts, support, list(identity)[0]


def paired_table(candidate_path, reference_path, draws, seed):
    if draws < 2:
        raise ValueError("At least two bootstrap draws required")
    left, support, candidate = read_counts(candidate_path)
    right, other, baseline = read_counts(reference_path)
    if support != other:
        raise ValueError("Frame domains or their reference supports differ")
    scenes = sorted({key[0] for key in support})
    generator = np.random.default_rng(seed)
    sample = generator.integers(0,len(scenes),(draws,len(scenes)))
    rows = []
    for horizon, domain in sorted({(h,d) for _,_,h,d in support}):
        counts = [np.stack([method[horizon,domain,scene] for scene in scenes]) for method in (left,right)]
        by_scene = [ratio(value) for value in counts]
        valid = np.isfinite(by_scene[0]) & np.isfinite(by_scene[1])
        delta = ratio(counts[0][sample].sum(axis=1))-ratio(counts[1][sample].sum(axis=1))
        finite = delta[np.isfinite(delta)]
        micro = [report_number(ratio(value.sum(axis=0))) for value in counts]
        rows.append(dict(offset=horizon,domain=domain,scenes=len(scenes),paired_defined_scenes=int(valid.sum()),
                         candidate_micro_iou=micro[0],reference_micro_iou=micro[1],
                         delta_micro_pp=100*(micro[0]-micro[1]) if None not in micro else None,
                         delta_scene_macro_pp=float(100*(by_scene[0][valid]-by_scene[1][valid]).mean()) if valid.any() else None,
                         micro_delta_pp_ci95=(100*np.percentile(finite,[2.5,97.5])).tolist() if len(finite) and len(scenes)>1 else None,
                         defined_bootstrap_draws=len(finite), candidate_counts=counts[0].sum(axis=0).tolist(),
                         reference_counts=counts[1].sum(axis=0).tolist()))
    return dict(candidate=candidate,reference=baseline,scene_names=scenes,draws=draws,seed=seed,rows=rows)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("candidate","reference","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--seed",type=int,default=20261207)
    parser.add_argument("--draws",type=int,default=10000)
    args=parser.parse_args()
    measured=paired_table(args.candidate,args.reference,args.draws,args.seed)
    measured["input_sha256"]={}
    for name,path in (("candidate",args.candidate),("reference",args.reference)):
        with path.open("rb") as stream:
            measured["input_sha256"][name]=hashlib.file_digest(stream,"sha256").hexdigest()
    with args.output.open("x",encoding="utf8") as stream:
        json.dump(measured,stream,indent=2,allow_nan=False)
