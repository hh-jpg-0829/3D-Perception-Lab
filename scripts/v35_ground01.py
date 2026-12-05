"""Freeze and run the fixed v3.5 sequence-01 external ground evaluation."""
import argparse
import csv
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_STORED, ZipFile

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/v35_ground01.json"


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    with path.open("x", encoding="utf8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def save_rows(path, rows):
    with path.open("x", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def file_paths(frame):
    base = Path(json.loads(CONFIG.read_bytes())["data"])
    return base/"velodyne"/f"{frame:06}.bin", base/"labels"/f"{frame:06}.label"


def freeze(out, plan):
    archive = Path(plan["archive"])
    factor = archive/"v34_round_20261129_b/factorial/results/assets.csv"
    ingest = archive/"v34_round_20261129_b/ingest/verified.csv"
    mapping = archive/"v33_20261129_124751/robo3d/semantic-kitti.yaml"
    native = ROOT/"outputs/v33_envs/patchwork-141/Lib/site-packages/pypatchworkpp.cp311-win_amd64.pyd"
    files = [CONFIG, Path(__file__), ROOT/"scripts/v35_ground01_scores.py",
             ROOT/"configs/v34_robo3d_development.json", ROOT/"scripts/v34_robo3d.py",
             ROOT/"scripts/v33_robo3d_smoke.py", ROOT/"scripts/v33_ground_eval.py",
             ROOT/"src/perception_lab/learning/v33_pointnet.py", ROOT/"src/perception_lab/learning/pointnet.py",
             ROOT/"src/perception_lab/learning/v34_fast_planes.py", factor, ingest, mapping, native]
    files += [ROOT/"src/perception_lab/pointcloud"/(name+".py")
              for name in ("ground", "plane", "kitti", "processing")]
    assets = []
    for method, weight in plan["network_weights"].items():
        variant = method.split("_")[0]
        rows = [r for r in csv_rows(factor) if r["variant"]==variant and int(r["weight"])==weight]
        if sorted(int(r["seed"]) for r in rows) != plan["train_seeds"]:
            raise ValueError(f"Checkpoint roster mismatch: {method}")
        for row in rows:
            if sha(row["path"]) != row["sha256"]:
                raise ValueError("Archived model hash mismatch")
            assets.append(dict(method=method, variant=variant, seed=int(row["seed"]),
                               path=row["path"], sha256=row["sha256"], parameters=int(row["parameters"])))
    sources = {Path(r["location"]).name:r["sha256"] for r in csv_rows(ingest)
               if r["sequence"]=="01" and Path(r["location"]).suffix in (".bin",".label")}
    expected = {f"{f:06}.{ext}" for f in range(600) for ext in ("bin","label")}
    if sources.keys() != expected:
        raise ValueError("01 frozen ingestion manifest is incomplete")
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/"freeze.json",dict(created_utc=utc(),protocol=plan,assets=assets,scan_label_sha256=sources,
                                      mapping=str(mapping),files={str(p.resolve()):sha(p) for p in files}))
    with (out/"freeze.sha256").open("x") as f:
        f.write(sha(out/"freeze.json")+"\n")
    print("frozen", sha(out/"freeze.json"), flush=True)


def frozen(out):
    if sha(out/"freeze.json") != (out/"freeze.sha256").read_text().strip():
        raise ValueError("Invalid freeze receipt")
    snap = json.loads((out/"freeze.json").read_bytes())
    for path, expected in snap["files"].items():
        if sha(path)!=expected:
            raise ValueError(f"Changed frozen implementation or archive {path}")
    for row in snap["assets"]:
        if sha(row["path"])!=row["sha256"]:
            raise ValueError(f"Changed checkpoint {row['path']}")
    return snap


def cid(condition, seed):
    return f"{condition}_{seed}"


def pack(mask):
    return np.packbits(mask, bitorder="little").tobytes()


def unpack(bits, n):
    if len(bits)!=(n+7)//8:
        raise ValueError("Packed binary mask has incorrect length")
    return np.unpackbits(np.frombuffer(bits, np.uint8), count=n, bitorder="little").astype(bool)


def prepare(out, snap):
    import yaml
    from v34_robo3d import generate
    from perception_lab.pointcloud.kitti import load_kitti_bin, load_semantickitti_label
    from perception_lab.pointcloud.processing import crop_roi_mask
    plan = snap["protocol"]
    mapping = yaml.safe_load(Path(snap["mapping"]).read_bytes())["learning_map"]
    outdir=out/"observations"
    outdir.mkdir()
    rows=[]
    with ZipFile(outdir/"rows.zip","x",ZIP_STORED) as archive:
        for frame in range(600):
            scan_path,label_path=file_paths(frame)
            if any(sha(p)!=snap["scan_label_sha256"][p.name] for p in (scan_path,label_path)):
                raise ValueError(f"01 source hash changed {frame}")
            scan=load_kitti_bin(scan_path)
            ids=load_semantickitti_label(label_path,expected_points=len(scan))
            clean_roi=crop_roi_mask(scan,*plan["roi_closed"])
            for condition,seed in plan["conditions"]:
                keep,_,_=generate(condition,scan,ids,mapping,"01",frame,seed)
                if np.any(np.diff(keep)<=0):
                    raise ValueError("Source rows must preserve scan ordering")
                mask=np.zeros(len(scan),bool)
                mask[keep]=True
                key=f"{cid(condition,seed)}/{frame:06}"
                archive.writestr(key,pack(mask))
                roi=np.flatnonzero(mask&clean_roi).astype("<i4")
                rows.append(dict(sequence="01",frame=frame,condition=condition,perturb_seed=seed,
                                 raw=len(scan),observed=len(keep),roi=len(roi),
                                 roi_sha256=hashlib.sha256(roi.tobytes()).hexdigest()))
    save_rows(outdir/"manifest.csv",rows)
    write_json(outdir/"complete.json",dict(utc=utc(),observations=len(rows),rows_sha256=sha(outdir/"rows.zip")))


def load_models(assets):
    import torch
    from perception_lab.learning.v33_pointnet import make_model
    torch.set_num_threads(1)
    models={}
    with torch.inference_mode():
        for asset in assets:
            ck=torch.load(asset["path"],map_location="cpu",weights_only=True)
            if (ck["variant"],ck["seed"])!=(asset["variant"],asset["seed"]):
                raise ValueError("Model metadata mismatch")
            m=make_model(asset["variant"])
            m.load_state_dict(ck["model_state"],strict=True)
            m=m.eval().to("cuda")
            m(torch.zeros((1,55000,4 if asset["variant"]=="P0" else 6),device="cuda"))
            models[asset["method"],asset["seed"]]=m
        torch.cuda.synchronize()
    return models


def model_inputs(roi, method):
    import torch
    from perception_lab.learning.v33_pointnet import ROI_MIN, ROI_MAX, plane_channels
    from perception_lab.learning.v34_fast_planes import fit_observed_p3_planes
    extra=None
    if method!="P0":
        planes=fit_observed_p3_planes(roi[:,:3],scatter=True)
        extra=plane_channels(roi[:,:3],planes)
    roi[:,:3]=(roi[:,:3]-(ROI_MIN+ROI_MAX)/2)/((ROI_MAX-ROI_MIN)/2)
    inputs=roi if extra is None else np.column_stack((roi,extra))
    return torch.from_numpy(inputs)[None].to("cuda")


def network_mask(model, tensor):
    import torch
    with torch.inference_mode():
        return (model(tensor)[0]>=0).cpu().numpy()


def run(out,snap,family,condition_idx):
    from perception_lab.pointcloud.kitti import load_kitti_bin
    from perception_lab.pointcloud.processing import crop_roi_mask
    import platform
    plan=snap["protocol"]
    condition,seed=plan["conditions"][condition_idx]
    key=cid(condition,seed)
    folder=out/family/key
    folder.mkdir(parents=True,exist_ok=False)
    metadata=dict(started_utc=utc(),argv=sys.argv,python=sys.executable,platform=platform.platform(),numpy=np.__version__)
    methods=list(plan["network_weights"] if family=="network" else plan["geometry"])
    if family=="network":
        import torch
        models=load_models(snap["assets"])
        seeds=plan["train_seeds"]
        metadata.update(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    else:
        from importlib.metadata import version
        from v33_ground_eval import official_estimator,predict
        if version("pypatchworkpp")!="1.4.1":
            raise ValueError("Patchwork++ package version differs")
        estimator=official_estimator()
        seeds=[0]
        metadata["patchworkpp"]=version("pypatchworkpp")
    write_json(folder/"start.json",metadata)
    obs_folder=out/"observations"
    records={int(r["frame"]):r for r in csv_rows(obs_folder/"manifest.csv")
             if r["condition"]==condition and int(r["perturb_seed"])==seed}
    logs=[]
    with ZipFile(obs_folder/"rows.zip") as obs, ZipFile(folder/"predictions.zip","x",ZIP_STORED) as pred:
        for frame in range(600):
            record=records[frame]
            scan_path,_=file_paths(frame)
            keep=unpack(obs.read(f"{key}/{frame:06}"),int(record["raw"]))
            offset=frame%len(methods)
            for method in methods[offset:]+methods[:offset]:
                start=perf_counter()
                scan=load_kitti_bin(scan_path)
                observed=scan if condition=="clean" else scan[keep]
                local=np.flatnonzero(crop_roi_mask(observed,*plan["roi_closed"]))
                roi=observed[local]
                data_ready=perf_counter()
                # Compute scores only in the independent scoring command, after predictions.
                path_error=""
                try:
                    if family=="network":
                        tensor=model_inputs(roi,method)
                    else:
                        mask,_,_=predict(method,observed,roi,local,estimator)
                except Exception as exc:
                    path_error=repr(exc)
                for train_seed in seeds:
                    error=path_error
                    if family=="network" and not error:
                        try:
                            mask=network_mask(models[method,train_seed],tensor)
                        except Exception as exc:
                            error=repr(exc)
                    if error:
                        mask=np.zeros(len(local),bool)
                    stop=perf_counter()
                    if mask.shape!=(len(local),) or mask.dtype!=np.bool_:
                        raise ValueError(f"Invalid predicted mask {method} {frame}")
                    timed=train_seed==seeds[0]
                    logs.append(dict(frame=frame,method=method,train_seed=train_seed,failed=int(bool(error)),error=error,
                                     e2e_ms=(stop-start)*1000 if timed else "",
                                     read_roi_ms=(data_ready-start)*1000 if timed else ""))
                    pred.writestr(f"{frame:06}/{method}/{train_seed}",pack(mask))
                original=local if condition=="clean" else np.flatnonzero(keep)[local]
                if hashlib.sha256(original.astype("<i4").tobytes()).hexdigest()!=record["roi_sha256"]:
                    raise ValueError(f"ROI IDs differ at {method}/{frame}")
            if frame%100==99:
                print(f"{family} {key} {frame+1}/600",flush=True)
    save_rows(folder/"runtime.csv",logs)
    write_json(folder/"complete.json",{**metadata,"ended_utc":utc(),"predictions":len(logs),
                                      "failed":sum(r["failed"] for r in logs)})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["freeze","prepare","geometry","network","score"])
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--condition-index",type=int,choices=range(5))
    args=parser.parse_args()
    if args.action=="freeze":
        freeze(args.out,json.loads(CONFIG.read_bytes()))
        return
    snap=frozen(args.out)
    if args.action=="prepare":
        prepare(args.out,snap)
    elif args.action=="score":
        from v35_ground01_scores import score
        score(args.out,snap)
    else:
        if args.condition_index is None:
            parser.error("Specify the predeclared --condition-index")
        run(args.out,snap,args.action,args.condition_index)


if __name__=="__main__":
    main()
