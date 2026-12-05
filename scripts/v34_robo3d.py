"""Run the two registered Robo3D-inspired row deletions on 04/07 development windows."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from perception_lab.pointcloud.kitti import load_kitti_bin, load_semantickitti_label
from perception_lab.pointcloud.processing import crop_roi_mask


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "configs/v34_robo3d_development.json"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def table(path, rows):
    with path.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def load_table(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def as_bits(indices, n):
    mask = np.zeros(n, dtype=bool)
    mask[indices] = True
    return packed(mask)


def packed(mask):
    return np.packbits(mask, bitorder="little").tobytes()


def unpack(bits, n):
    if len(bits) != (n + 7) // 8:
        raise ValueError("Packed array length does not match original support")
    return np.unpackbits(np.frombuffer(bits, np.uint8), bitorder="little", count=n).astype(bool)


def cases(plan):
    for seq, (first,last) in plan["windows"].items():
        if seq not in ("04","07"):
            raise ValueError("Only registered development drives are eligible")
        for mode in plan["conditions"]:
            for seed in ([0] if mode=="clean" else plan["seeds"]):
                yield seq, range(first,last+1), mode, seed, f"{seq}_{mode}_{seed}"


def generate(mode, scan, labels, mapping, seq, frame, seed):
    from v33_robo3d_smoke import missing_beam_rows, incomplete_echo_rows

    if mode=="clean":
        return np.arange(len(scan)), "", ""
    kind = {"beam_missing":1, "incomplete_echo":2}[mode]
    key = np.random.SeedSequence([seed,int(seq),frame,kind]).generate_state(1)[0]
    rng = np.random.RandomState(key)
    if mode=="beam_missing":
        return missing_beam_rows(scan,rng)
    return incomplete_echo_rows(labels,mapping,rng), "", ""


def measure_patchwork(data, mapping_file, out, plan):
    from importlib.metadata import version
    import yaml
    from v33_ground_eval import official_estimator, predict

    if digest(mapping_file.read_bytes())!=plan["authors"]["mapping_sha256"]:
        raise ValueError("Robo3D mapping differs from the registered author release")
    if version("pypatchworkpp") != plan["authors"]["patchworkpp_version"]:
        raise ValueError("Unexpected official release")
    mapping = yaml.safe_load(mapping_file.read_bytes())["learning_map"]
    for seq, frames, mode, seed, key in cases(plan):
        estimator=official_estimator()
        folder=out/key
        folder.mkdir()
        rows=[]
        base=data/"sequences"/seq
        with ZipFile(folder/"masks.zip","x",ZIP_DEFLATED,compresslevel=1) as archive:
            for idx in frames:
                stem=f"{idx:06}"
                scan=load_kitti_bin(base/"velodyne"/(stem+".bin"))
                label_file=base/"labels"/(stem+".label")
                labels=load_semantickitti_label(label_file,expected_points=len(scan))
                keep,rings,lost=generate(mode,scan,labels,mapping,seq,idx,seed)
                obs=scan[keep]
                local=np.flatnonzero(crop_roi_mask(obs,*plan["roi"]))
                original=keep[local]
                if not np.all(np.diff(keep)>0):
                    raise ValueError("Invalid original row mapping")
                start=perf_counter()
                pred,_,_=predict("patchworkpp",obs,obs[local],local,estimator)
                elapsed=1000*(perf_counter()-start)
                archive.writestr(stem+"/survivors",as_bits(keep,len(scan)))
                archive.writestr(stem+"/roi",as_bits(original,len(scan)))
                archive.writestr(stem+"/patchworkpp",packed(pred))
                rows.append(dict(sequence=seq,frame=idx,condition=mode,perturb_seed=seed,raw=len(scan),
                                 retained=len(obs),roi=len(local),rings=rings,occupied_lost=lost,
                                 scan_sha256=digest(scan.tobytes()),labels_sha256=digest(label_file.read_bytes()),
                                 roi_sha256=digest(original.astype("<i4").tobytes()),segmentation_ms=elapsed))
        table(folder/"manifest.csv",rows)
        print(key,len(rows),flush=True)


def model_paths(selection, plan, name):
    info=json.loads(selection.read_bytes())
    if name=="original":
        weights=[c for c in info["checkpoints"] if c["variant"]=="P0"]
        for c in weights:
            c["path"]=str(selection.parent/c["path"])
    else:
        weights=info["checkpoints"]
    if sorted(c["seed"] for c in weights)!=plan["training_seeds"]:
        raise ValueError(f"Incorrect training seeds in {selection}")
    for c in weights:
        path=Path(c["path"])
        if not path.is_absolute() or digest(path.read_bytes())!=c["sha256"]:
            raise ValueError(f"Invalid frozen checkpoint {path}")
    return weights


def measure_network(data, geometry, selection, group, out, plan):
    import torch
    from perception_lab.learning.v33_pointnet import PointNetSuite

    if (geometry/"protocol.json").read_bytes()!=PROTOCOL.read_bytes():
        raise ValueError("Observation protocol changed")
    weights=model_paths(selection,plan,group)
    torch.set_num_threads(2)
    suite=PointNetSuite([Path(c["path"]) for c in weights])
    (out/"models.json").write_text(json.dumps(dict(group=group,selection_sha256=digest(selection.read_bytes()),
                                  weights=weights,device=torch.cuda.get_device_name(0)),indent=2))
    for seq,frames,mode,seed,key in cases(plan):
        folder=out/key
        folder.mkdir()
        rows=[]
        manifest=load_table(geometry/key/"manifest.csv")
        with ZipFile(geometry/key/"masks.zip") as source, ZipFile(folder/"masks.zip","x",ZIP_DEFLATED,compresslevel=1) as archive:
            for idx,record in zip(frames,manifest,strict=True):
                stem=f"{idx:06}"
                scan=load_kitti_bin(data/"sequences"/seq/"velodyne"/(stem+".bin"))
                if int(record["frame"])!=idx or digest(scan.tobytes())!=record["scan_sha256"]:
                    raise ValueError("Source frame changed")
                keep=np.flatnonzero(unpack(source.read(stem+"/survivors"),len(scan)))
                obs=scan[keep]
                local,masks,timings=suite.predict(obs)
                if as_bits(keep[local],len(scan))!=source.read(stem+"/roi"):
                    raise ValueError("Network ROI is not aligned with the official patchwork run")
                for (_,model_seed),mask in masks.items():
                    archive.writestr(stem+"/"+str(model_seed),packed(mask))
                for (variant,model_seed),cost in timings.items():
                    rows.append(dict(sequence=seq,frame=idx,condition=mode,perturb_seed=seed,
                                     variant=variant,training_seed=model_seed,roi=len(local),**cost))
        table(folder/"timing.csv",rows)
        print(key,len(frames),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family",choices=("geometry","original","candidate"))
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--mapping",type=Path)
    parser.add_argument("--geometry",type=Path)
    parser.add_argument("--selection",type=Path)
    args=parser.parse_args()
    plan=json.loads(PROTOCOL.read_bytes())
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"protocol.json").write_bytes(PROTOCOL.read_bytes())
    start=perf_counter()
    meta=dict(argv=sys.argv,python=sys.executable,started_utc=datetime.now(timezone.utc).isoformat(),
              sources={str(p.relative_to(ROOT)):digest(p.read_bytes()) for p in
                       (PROTOCOL,Path(__file__),ROOT/"scripts/v33_robo3d_smoke.py",ROOT/"scripts/v33_ground_eval.py",
                        ROOT/"src/perception_lab/learning/v33_pointnet.py")})
    (args.output/"invocation.json").write_text(json.dumps(meta,indent=2))
    if args.family=="geometry":
        measure_patchwork(args.data,args.mapping,args.output,plan)
    else:
        measure_network(args.data,args.geometry,args.selection,args.family,args.output,plan)
    meta.update(elapsed_s=perf_counter()-start,completed_utc=datetime.now(timezone.utc).isoformat())
    (args.output/"complete.json").write_text(json.dumps(meta,indent=2))


if __name__=="__main__":
    main()
