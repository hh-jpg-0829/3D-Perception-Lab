"""Extend only the preregistered cross_talk comparison to all 3,769 KITTI Object val scans."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import pickle
import shutil
from time import perf_counter

import numpy as np
from PIL import Image

from v4_detector import (CHECKPOINT, OLD, P40, ROOT, SOURCE, TRAIN, dump_annotations, dump_csv,
                         dump_json, infer, initialize_model, now, paths_for_frame, sha)


MODE = ROOT/"configs/v4_detector_full.json"
METHODS = ("no_processing","sor","ror","range_fill")
CLEAN = "21ca99ed6d0b44fbc3326678a974d9024521d3dc2ba586f2481f5fbb11a88b6b"
VERIFIED = P40/"outputs/v35_20261129/object_transfer/verified.csv"


def read_csv(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def freeze(root, sub, out):
    protocol = json.loads(MODE.read_bytes())
    prior = json.loads((sub/"freeze.json").read_bytes())
    receipt = json.loads((root/"full_freeze/receipt.json").read_text(encoding="utf-8-sig"))
    if receipt["prior_ap_files_present"]:
        raise ValueError("Missing pre-score full-set registration")
    registered = {Path(r["Path"].replace("\\","/")).name:r["Hash"].lower() for r in receipt["files"]}
    for path in (MODE, ROOT/"configs/v4_conditions.json", ROOT/"configs/v4_recovery.json", sub/"freeze.json",
                 VERIFIED, OLD/"frame_ids.txt", OLD/"summary.json"):
        if sha(path) != registered[path.name]:
            raise ValueError(f"Preregistered artifact changed: {path}")
    split = (SOURCE/"data/kitti/ImageSets/val.txt").read_text().splitlines()
    if len(split)!=3769 or split!=(OLD/"frame_ids.txt").read_text().splitlines():
        raise ValueError("Validation scope mismatch")
    source_manifest = {}
    for r in read_csv(VERIFIED):
        source_manifest.setdefault(r["id"], {})[r["kind"]+"_sha256"] = r["sha256"]
    if set(split)!=set(source_manifest) or any(len(v)!=4 for v in source_manifest.values()):
        raise ValueError("Incomplete historic source hashes")
    subset_manifest = read_csv(sub/"manifest.csv")
    for row in subset_manifest:
        if any(row[k]!=v for k,v in source_manifest[row["frame"]].items()):
            raise ValueError("Preliminary scan/image/GT/calib differs from registered source")
        meta = json.loads((sub/"observations"/row["frame"]/"cross_talk.json").read_bytes())
        if meta["seed"]!=protocol["seed_base"]+int(row["frame"]) or meta["condition"]!="cross_talk":
            raise ValueError("Preliminary observation mismatch")
    if sha(OLD/"det_annos.pkl")!=CLEAN:
        raise ValueError("V3.5 clean full-precision predictions changed")
    for k,digest in prior["model_files"].items():
        if sha(Path(k)) != digest:
            raise ValueError(f"Unexpected inference checkpoint/config: {k}")
    files = {Path(k):v for k,v in prior["code"].items()}
    files.update({MODE:sha(MODE),Path(__file__).resolve():sha(Path(__file__))})
    out.mkdir(parents=True,exist_ok=False)
    for src, digest in files.items():
        if sha(src) != digest:
            raise ValueError(f"Original 120-frame implementation changed: {src}")
        dest = out/"source"/src.relative_to(ROOT)
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dest)
    manifest = [dict(frame=stem, **source_manifest[stem]) for stem in split]
    dump_csv(out/"manifest.csv", manifest)
    dump_json(out/"freeze.json", dict(utc=now(), preregistration_utc=receipt["utc"], cfg=protocol, all_ids=split,
              code={str(k):v for k,v in files.items()}, model_files=prior["model_files"], clean_sha256=CLEAN,
              manifest_sha256=sha(out/"manifest.csv"), reuse_120_source_sha256=sha(sub/"freeze.json"),
              reuse_branch_sha256={m:sha(sub/("cross_talk_"+m+".pkl")) for m in METHODS}))
    return manifest, prior["all_ids"]


def prepare(row, pack_dir):
    from pcdet.utils.calibration_kitti import Calibration
    from perception_lab.robustness.v4_pairs import corrupt_scan
    from perception_lab.robustness.v4_recovery import recover_scan
    from hashlib import sha256

    stem = row["frame"]
    paths = paths_for_frame(TRAIN,stem)
    tick = perf_counter()
    raw = paths["velodyne"].read_bytes()
    scan = np.frombuffer(raw,dtype="<f4").reshape(-1,4)
    with Image.open(paths["image_2"]) as im:
        shape = np.array([im.height,im.width],dtype=np.int32)
    calib = Calibration(str(paths["calib"]))
    t1 = perf_counter()
    if (sha256(raw).hexdigest()!=row["velodyne_sha256"] or sha(paths["calib"])!=row["calib_sha256"]
            or sha(paths["image_2"])!=row["image_2_sha256"]):
        raise ValueError(f"Changed inputs {stem}")
    start = perf_counter()
    pair = corrupt_scan(scan,"cross_talk",seed=20261201+int(stem))
    sim_ms = (perf_counter()-start)*1000
    # This frozen crosstalk changes XYZI on selected original rows; the rest are unchanged.
    if (len(pair.deleted_indices) or len(pair.added_indices)
            or not np.array_equal(pair.source_index,np.arange(len(scan)))):
        raise ValueError("Unexpected crosstalk lineage")
    packed = dict(raw_count=np.int64(len(scan)), seed=np.uint32(20261201+int(stem)),
                  changed_rows=pair.changed_indices,changed_xyzi=pair.points[pair.changed_indices],
                  source_index_rule="arange(raw_count)", deleted_indices=pair.deleted_indices,
                  added_indices=pair.added_indices)
    treatments = []
    for method in METHODS:
        start = perf_counter()
        processed = recover_scan(pair.points,method)
        took = (perf_counter()-start)*1000
        idx = processed.input_index
        keep = idx[idx>=0]
        added = processed.points[idx<0]
        if len(keep)>1 and np.any(np.diff(keep)<=0):
            raise ValueError(f"Unexpected observed row ordering {method}")
        if np.any(idx[:len(keep)]<0):
            raise ValueError(f"Expected generated rows after preserved originals {method}")
        mask = np.zeros(len(pair.points),dtype=bool)
        mask[keep] = True
        packed[method+"_keep_little"] = np.packbits(mask,bitorder="little")
        packed[method+"_generated_xyzi"] = added
        treatments.append((method,processed.points,took,len(added)))
    np.savez(pack_dir/(stem+".npz"),**packed)
    return stem, shape, calib, len(scan), (t1-tick)*1000, sim_ms, treatments


def prepared(rows, directory, workers):
    with ThreadPoolExecutor(max_workers=workers) as executor:
        it = iter(rows)
        ready = deque()
        for _ in range(min(len(rows),workers+1)):
            ready.append(executor.submit(prepare,next(it),directory))
        while ready:
            data = ready.popleft().result()
            another = next(it,None)
            if another is not None:
                ready.append(executor.submit(prepare,another,directory))
            yield data


def run(root, workers):
    import torch
    sub = root/"run"
    out = root/"full_run"
    manifest, subset = freeze(root,sub,out)
    ids = [r["frame"] for r in manifest]
    subset = set(subset)
    new = [r for r in manifest if r["frame"] not in subset]
    obs = out/"lineage"
    obs.mkdir()
    pred_dir = out/"per_frame"
    pred_dir.mkdir()
    cfg, dataset, model = initialize_model()
    by_method = {}
    for method in METHODS:
        with (sub/("cross_talk_"+method+".pkl")).open("rb") as stream:
            original = pickle.load(stream)
        by_method[method] = {a["frame_id"]:a for a in original}
        if set(by_method[method])!=subset:
            raise ValueError("Incomplete frozen preliminary sample")
    print(now(), "registered full set",len(ids),"reused",len(subset),"new",len(new),
          "CPU workers",workers,"GPU",torch.cuda.get_device_name(), flush=True)
    ledger = []
    start = perf_counter()
    with torch.inference_mode(), (out/"fresh_frames.csv").open("x",newline="") as logfile:
        writer = None
        for i,(stem,shape,calib,n,read_ms,sim_ms,treatments) in enumerate(prepared(new,obs,workers)):
            frame = {}
            for method,points,recovery_ms,generated in treatments:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                anno, times = infer(points, stem, shape, calib, cfg, dataset, model)
                frame[method] = anno
                by_method[method][stem] = anno
                row = dict(frame=stem,condition="cross_talk",method=method,origin="new_concurrent",status="ok",
                     original_points=n,output_points=len(points),generated=generated,read_ms=read_ms,
                     simulated_corruption_ms=sim_ms,recovery_ms=recovery_ms,**times,e2e_ms=read_ms+recovery_ms+times["detector_ms"],
                     peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
                if writer is None:
                    writer = csv.DictWriter(logfile,fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                ledger.append(row)
            dump_annotations(pred_dir/(stem+".pkl"),frame)
            logfile.flush()
            if i==0 or (i+1)%100==0:
                print(now(),"processed",i+1,"/",len(new),"wall seconds",round(perf_counter()-start,2),flush=True)
    for method, preds in by_method.items():
        if set(preds)!=set(ids):
            raise RuntimeError("Incomplete output branch")
        dump_annotations(out/("cross_talk_"+method+".pkl"), [preds[s] for s in ids])
    # Preserve the immutable whole-clean result; no new inference on clean data.
    shutil.copyfile(OLD/"det_annos.pkl",out/"clean_no_processing.pkl")
    if sha(out/"clean_no_processing.pkl")!=CLEAN:
        raise RuntimeError("V3.5 source copy failed")
    dump_json(out/"complete.json", dict(utc=now(), expected=len(ids), reused_per_branch=len(subset),
              new_per_branch=len(new), fresh_predictions=len(ledger), fresh_wall_s=perf_counter()-start,
              gpu=torch.cuda.get_device_name(), cpu_workers=workers,failed=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--cpu-workers",type=int,default=4,choices=range(1,9))
    args=parser.parse_args()
    run(args.root.resolve(),args.cpu_workers)
