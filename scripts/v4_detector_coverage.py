"""Complete the three remaining pilot conditions on every KITTI Object validation frame."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import shutil
from time import perf_counter

import numpy as np
from PIL import Image
from v4_detector import (ROOT, SOURCE, TRAIN, OLD, dump_annotations, dump_csv, dump_json,
                         infer, initialize_model, paths_for_frame, sha)
from v4_detector_full import METHODS, CLEAN

CONDITIONS = ("beam_missing", "incomplete_echo", "outlier_injection")


def register(parent, target):
    """This supplemental scope is registered after the 120-frame development result."""
    pilot=parent/"run"
    primary=parent/"full_run"
    base=json.loads((pilot/"freeze.json").read_text())
    whole=json.loads((primary/"freeze.json").read_text())
    if sha(primary/"manifest.csv")!=whole["manifest_sha256"] or len(whole["all_ids"])!=3769:
        raise ValueError("Unexpected full validation manifest")
    if set(CONDITIONS)!=set(base["cfg"]["conditions"])-{"clean","cross_talk"}:
        raise ValueError("Supplement must cover every remaining pilot condition")
    spec={**base["cfg"],"conditions":list(CONDITIONS),"sample_count":3769,
          "selection":"All remaining pilot conditions; pilot scores were already available. No tuning.",
          "execution":"Every val ID, 4 frozen treatments. Reuse identical 120 per branch; clean and cross_talk archived separately."}
    source=dict(whole["code"])
    source[str(Path(__file__).resolve())]=sha(Path(__file__))
    source[str(ROOT/"configs/v4_recovery.json")]=sha(ROOT/"configs/v4_recovery.json")
    for name, digest in {**source,**whole["model_files"]}.items():
        if sha(Path(name))!=digest:
            raise ValueError(f"Frozen file changed: {name}")
    target.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(primary/"manifest.csv",target/"manifest.csv")
    pilot_hash={}
    for condition in CONDITIONS:
        for method in METHODS:
            key=condition+"_"+method
            pilot_hash[key]=sha(pilot/(key+".pkl"))
    dump_json(target/"freeze.json",dict(utc=datetime.now(timezone.utc).isoformat(),cfg=spec,
              all_ids=whole["all_ids"],model_files=whole["model_files"],code=source,
              manifest_sha256=whole["manifest_sha256"],pilot_ids=base["all_ids"],
              pilot_predictions=pilot_hash,pilot_protocol_sha256=sha(pilot/"freeze.json"),
              pilot_scores_sha256=sha(parent/"scores/ap_r40.csv"),historical_clean_sha256=CLEAN))
    print("Registered all three remaining pilot conditions, 3769 IDs, 12 branches.",flush=True)


def prepare(job, target, seed_base):
    from pcdet.utils.calibration_kitti import Calibration
    from perception_lab.robustness.v4_pairs import corrupt_scan
    from perception_lab.robustness.v4_recovery import recover_scan
    from hashlib import sha256
    stem=job["frame"]
    paths=paths_for_frame(TRAIN,stem)
    start=perf_counter()
    raw=paths["velodyne"].read_bytes()
    points=np.frombuffer(raw,dtype="<f4").reshape(-1,4)
    with Image.open(paths["image_2"]) as im:
        shape=np.asarray([im.height,im.width],dtype=np.int32)
    calib=Calibration(str(paths["calib"]))
    read_ms=1000*(perf_counter()-start)
    if sha256(raw).hexdigest()!=job["velodyne_sha256"] or any(sha(paths[k])!=job[k+"_sha256"] for k in ("image_2","calib")):
        raise ValueError(f"Input hash changed for {stem}")
    folder=target/"frames"/stem
    folder.mkdir()
    treatments=[]
    metadata={}
    for condition in CONDITIONS:
        before=perf_counter()
        pair=corrupt_scan(points,condition,seed=seed_base+int(stem))
        corrupt_ms=1000*(perf_counter()-before)
        if len(pair.changed_indices):
            raise ValueError("Unexpected modified original rows in a deletion/addition condition")
        original_mask=np.ones(len(points),dtype=bool)
        original_mask[pair.deleted_indices]=False
        origin=pair.source_index
        if not np.array_equal(origin[origin>=0],np.flatnonzero(original_mask)):
            raise ValueError("Unexpected acquisition order")
        packed=dict(observed_original_little=np.packbits(original_mask,bitorder="little"),
                    injected_xyzi=pair.points[pair.added_indices])
        metadata[condition]=pair.metadata
        for method in METHODS:
            before=perf_counter()
            rec=recover_scan(pair.points,method)
            ms=1000*(perf_counter()-before)
            keep=rec.input_index[rec.input_index>=0]
            mask=np.zeros(len(pair.points),dtype=bool)
            mask[keep]=True
            if not np.array_equal(keep,np.flatnonzero(mask)) or not np.array_equal(rec.points[:len(keep)],pair.points[keep]):
                raise ValueError(f"Unexpected recovery ledger ordering for {method}")
            packed[method+"_kept_little"]=np.packbits(mask,bitorder="little")
            packed[method+"_generated_xyzi"]=rec.points[len(keep):]
            treatments.append((condition,method,rec.points,ms,corrupt_ms))
        np.savez(folder/(condition+".npz"),**packed)
    dump_json(folder/"observations.json",metadata)
    return stem,shape,calib,read_ms,treatments


def run(parent,target,workers):
    import torch
    registry=json.loads((target/"freeze.json").read_text())
    for name,h in {**registry["model_files"],**registry["code"]}.items():
        if sha(Path(name))!=h:
            raise ValueError(f"Changed frozen dependency: {name}")
    if sha(target/"manifest.csv")!=registry["manifest_sha256"] or sha(OLD/"det_annos.pkl")!=CLEAN:
        raise ValueError("Changed frozen validation artifacts")
    pilot=parent/"run"
    if sha(pilot/"freeze.json")!=registry["pilot_protocol_sha256"]:
        raise ValueError("Changed pilot protocol")
    with (target/"manifest.csv").open(newline="") as f:
        rows=list(csv.DictReader(f))
    ids=registry["all_ids"]
    if [r["frame"] for r in rows]!=ids:
        raise ValueError("Unexpected frame order")
    subset=set(registry["pilot_ids"])
    predictions={}
    for branch,h in registry["pilot_predictions"].items():
        p=pilot/(branch+".pkl")
        if sha(p)!=h:
            raise ValueError(f"Changed pilot predictions: {branch}")
        with p.open("rb") as stream:
            lookup={item["frame_id"]:item for item in pickle.load(stream)}
        if set(lookup)!=subset:
            raise ValueError("Missing pilot prediction")
        predictions[branch]=lookup
    cfg,dataset,model=initialize_model()
    (target/"frames").mkdir()
    pending=deque()
    queue=iter(row for row in rows if row["frame"] not in subset)
    started=perf_counter()
    def enqueue(pool):
        row=next(queue,None)
        if row is not None:
            pending.append(pool.submit(prepare,row,target,registry["cfg"]["seed_base"]))
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=workers) as pool, (target/"fresh_frames.csv").open("x",newline="") as f:
        for _ in range(workers+1):
            enqueue(pool)
        done=0
        writer=None
        while pending:
            stem,shape,calib,read_ms,treatments=pending.popleft().result()
            enqueue(pool)
            frame={}
            for condition,method,points,ms,corrupt_ms in treatments:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                anno,times=infer(points,stem,shape,calib,cfg,dataset,model)
                key=condition+"_"+method
                frame[key]=anno
                predictions[key][stem]=anno
                row=dict(frame=stem,condition=condition,method=method,read_ms=read_ms,corrupt_ms=corrupt_ms,
                         recovery_ms=ms,**times,e2e_ms=read_ms+ms+times["detector_ms"],
                         peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                         peak_reserved_bytes=torch.cuda.max_memory_reserved(),status="ok")
                if writer is None:
                    writer=csv.DictWriter(f,row.keys())
                    writer.writeheader()
                writer.writerow(row)
            dump_annotations(target/"frames"/stem/"detections.pkl",frame)
            f.flush()
            done+=1
            if done==1 or done%100==0:
                print(f"{done}/{len(ids)-len(subset)} new frames, 12 treatments, {perf_counter()-started:.1f}s",flush=True)
    for key,group in predictions.items():
        if set(group)!=set(ids):
            raise ValueError(f"Incomplete {key}")
        dump_annotations(target/(key+".pkl"),[group[stem] for stem in ids])
    dump_json(target/"completed.json",dict(frames=len(ids),new_frames=done,pilot_reused=len(subset),
              branches=len(predictions),new_predictions=done*len(predictions),wall_s=perf_counter()-started,
              cpu_workers=workers,gpu=torch.cuda.get_device_name(),failed=0))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("register","infer"))
    parser.add_argument("--parent",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--workers",type=int,default=4,choices=range(1,9))
    a=parser.parse_args()
    if a.phase=="register":
        register(a.parent.resolve(),a.output.resolve())
    else:
        run(a.parent.resolve(),a.output.resolve(),a.workers)
