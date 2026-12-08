"""Verify full-resolution supervision and forecast controls before training (train/dev only)."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from mini_v23_gate import RULES, counts, synthetic_shadow
from perception_lab.world_model.full_gate_identity import source_hashes
from perception_lab.world_model.full_training_data import FullDataset
from perception_lab.world_model.mini_data import FUTURE
from perception_lab.world_model.mini_geometry import GRID, RAY_STRIDE, clearance_free, lidar_features
from perception_lab.world_model.wm21_observation import load_traversal


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def audit_split(ds, first=None):
    first = ds.rows[:20] if first is None else first
    if len(first) < 20:
        raise ValueError("At least 20 complete keyframe windows required")
    xx, yy = np.indices(GRID.shape)
    radius = np.hypot((xx+.5)*GRID.resolution+GRID.x[0], (yy+.5)*GRID.resolution+GRID.y[0])
    records = []
    hits, frees = [], {k:[] for k in RULES}
    for row in first:
        token = row["anchor"]
        feat, seen = lidar_features(ds.raw_points(token), ds.transform(token, token), RAY_STRIDE, ds.kernel)
        hit = feat[0].astype(bool)
        hits.append(hit)
        for rule in RULES:
            frees[rule].append(clearance_free(hit, seen, rule))
        np.testing.assert_array_equal(frees[RULES[0]][-1], ds.lidar(token, token)[1])
        records.append({"scene":row["scene"],"token":token,"free":float(feat[1].mean())})
    hits = np.stack(hits)
    results = {}
    for rule, items in frees.items():
        free = np.stack(items)
        results[rule] = {"all":counts(hits,free), "range":{f"{lo}-{hi}":counts(hits,free,(radius>=lo)&(radius<hi))
                            for lo,hi in [(0,10),(10,20),(20,40)]}}
    return {"first_frames":records,"rules":results}


def dev_controls(ds):
    rows = np.arange(GRID.shape[0])[:,None]
    cols = np.arange(GRID.shape[1])[None,:]
    angles = np.rad2deg(np.arctan2(GRID.y[0]+(cols+.5)*GRID.resolution,GRID.x[0]+(rows+.5)*GRID.resolution))
    sector = (angles >= -15) & (angles < 15)
    names = ("persistence","all_occupied","all_empty")
    sums = np.zeros((len(names),4,2,3),np.int64)
    for i,row in enumerate(ds.rows):
        token = row["anchor"]
        current = ds.lidar(token,token)[0].astype(bool)
        for h,item in enumerate(ds.labels[token]["targets"]):
            occ, free = ds.lidar(item["lidar"],token)[:2].astype(bool)
            if h == 0:
                occ, free = occ & sector, free & sector
            known = occ | free
            pred = current if h else ds.lidar(token,token,0.)[0].astype(bool)
            for j,p in enumerate((pred,np.ones_like(pred),np.zeros_like(pred))):
                for k,(g,t) in enumerate(((p,occ),(~p,free))):
                    sums[j,h,k] += [np.sum(g & t), np.sum(g & ~t & known), np.sum(~g & t)]
        if (i+1)%200 == 0:
            print("development baseline windows",i+1,flush=True)
    result = {}
    for j,name in enumerate(names):
        for h,offset in enumerate((0,*FUTURE)):
            for k,measure in enumerate(("occ","free")):
                tp,fp,fn = map(int,sums[j,h,k])
                result[f"{name}/{offset}/{measure}"]={"tp":tp,"fp":fp,"fn":fn,"iou":tp/(tp+fp+fn) if tp+fp+fn else None}
    return result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("root","manifest","cache","kernel","output"):
        cli.add_argument("--"+name,required=True,type=Path)
    cli.add_argument("--mini-smoke",action="store_true",help="Exercise gate on mini. Cannot authorize Full training.")
    args=cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    names=("inputs.jsonl","targets.jsonl","sensors.jsonl","split.json","audit.json")
    files={name:sha(args.manifest/name) for name in names}
    audit=json.loads((args.manifest/"audit.json").read_bytes())
    version="v1.0-mini" if args.mini_smoke else "v1.0-trainval"
    if audit["dataset"] != version or audit.get("payload_size_verified") is not True:
        raise ValueError("A payload-verified manifest with the correct dataset version is required")
    parts=("mini_smoke",) if args.mini_smoke else ("train","dev")
    probe=synthetic_shadow(load_traversal(args.kernel))
    splits={}
    for part in parts:
        ds=FullDataset(args.root,args.manifest,part,args.cache,"M1",20261204,kernel=args.kernel)
        splits[part]=audit_split(ds)
        if part==parts[-1]:
            control=dev_controls(ds)
            windows=len(ds)
        del ds
    observed=[r["free"] for summary in splits.values() for r in summary["first_frames"]]
    passed=(all(probe.values()) and min(observed)>.15 and max(observed)<.75 and
            all(control[f"all_occupied/{h}/occ"]["iou"] is not None and
                control[f"all_occupied/{h}/occ"]["iou"]<.90 for h in (0,*FUTURE)))
    result=dict(passed=bool(passed),dataset_version=version,files_sha256=files,manifest_sha256=files["inputs.jsonl"],
                by_split=splits,shadow=probe,development_controls=control,control_windows=windows,
                thresholds={"clean_current_free_open_interval":[.15,.75],"constant_known_occ_iou_max_exclusive":.90},
                kernel_sha256=sha(args.kernel),sources_sha256=source_hashes())
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open("x",encoding="utf8") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
    print("gate",passed,"version",version,"control windows",windows,flush=True)
    if not passed:
        raise SystemExit(2)


if __name__=="__main__":
    main()
