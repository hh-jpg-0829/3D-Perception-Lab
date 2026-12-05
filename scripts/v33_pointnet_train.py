"""Paired-seed P0/P1/P2/P3 ablation using only the frozen 04/07 development cache."""

import argparse
import csv
import ctypes
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from perception_lab.evaluation.ground_metrics import ground_counts, ground_scores
from perception_lab.learning.ground_data import ground_targets, training_rows
from perception_lab.learning.pointnet import ground_loss
from perception_lab.learning.v33_pointnet import USE_PLANE, make_model, yaw_features

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT/"configs/v33_pointnet.json"
PILOT = ROOT/"configs/v3_pointnet_ground.json"


def write_json(path,d):
    path.write_text(json.dumps(d,indent=2,allow_nan=False),encoding="utf8")


def write_csv(path,rows):
    with path.open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def peak_rss_mib():
    if os.name != "nt":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=="darwin" else 1024)
    class Counters(ctypes.Structure):
        _fields_=[("cb",ctypes.c_uint32),("PageFaultCount",ctypes.c_uint32),
                  *((name,ctypes.c_size_t) for name in ("PeakWorkingSetSize","WorkingSetSize",
                  "QuotaPeakPagedPoolUsage","QuotaPagedPoolUsage","QuotaPeakNonPagedPoolUsage",
                  "QuotaNonPagedPoolUsage","PagefileUsage","PeakPagefileUsage"))]
    obj=Counters()
    obj.cb=ctypes.sizeof(obj)
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(obj),obj.cb):
        raise OSError("GetProcessMemoryInfo failed")
    return obj.PeakWorkingSetSize/2**20


class TrainingScans(Dataset):
    def __init__(self,frames,variant,seed,pilot,config):
        self.frames,self.variant,self.seed,self.pilot,self.config=frames,variant,seed,pilot,config
        self.epoch=0

    def __len__(self):
        return len(self.frames)

    def __getitem__(self,i):
        seq,frame,features,ids=self.frames[i]
        rows=training_rows(len(ids),self.pilot["sample_points"],self.seed,self.epoch,(seq,frame))
        x=features[rows,:self.config["model_inputs"][self.variant]]
        if self.variant in ("P1","P3"):
            rng=np.random.default_rng([self.seed,self.epoch,int(seq),frame,2201])
            angle=np.radians(rng.uniform(-self.config["yaw_degrees"],self.config["yaw_degrees"]))
            x=yaw_features(x,angle)
        return torch.from_numpy(x),torch.from_numpy(ground_targets(ids[rows],"expanded"))


@torch.inference_mode()
def evaluate(frames,variant,model,final=False):
    model.eval()
    rows,packed=[],{}
    for seq,frame,features,ids in frames:
        t=perf_counter()
        x=np.ascontiguousarray(features[:,:6 if USE_PLANE[variant] else 4])
        prediction=(model(torch.from_numpy(x)[None].cuda())[0]>=0).cpu().numpy()
        network_ms=1000*(perf_counter()-t)
        row=dict(sequence=seq,frame=frame,roi_points=len(ids),network_ms=network_ms)
        for definition in (("expanded","strict") if final else ("expanded",)):
            counts=ground_counts(prediction,ids,definition)
            row.update({f"{definition}_{k}":v for k,v in counts.items()})
        if final:
            terrain=ids==72
            row.update(terrain=int(terrain.sum()),terrain_tp=int((prediction&terrain).sum()))
            packed[f"{seq}_{frame:06}"]=np.packbits(prediction,bitorder="little")
        rows.append(row)
    return rows,packed


def summary(rows):
    totals={name:sum(r["expanded_"+name] for r in rows) for name in ("tp","fp","fn")}
    return ground_scores(**totals)


def run_one(cache,variant,seed,pilot,protocol,directory):
    directory.mkdir(exist_ok=False)
    torch.manual_seed(seed)
    model=make_model(variant).cuda()
    params=sum(p.numel() for p in model.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=pilot["lr"],weight_decay=pilot["weight_decay"])
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,pilot["epochs"],eta_min=pilot["final_lr"])
    train=TrainingScans(cache["train"],variant,seed,pilot,protocol)
    generator=torch.Generator().manual_seed(seed)
    loader=DataLoader(train,batch_size=pilot["batch_size"],shuffle=True,num_workers=0,generator=generator)
    records=[]; best=-1
    for epoch in range(1,pilot["epochs"]+1):
        train.epoch=epoch
        model.train()
        torch.cuda.reset_peak_memory_stats()
        start=perf_counter(); total=valid=positive=0
        for x,y in loader:
            x,y=x.cuda(),y.cuda()
            opt.zero_grad(set_to_none=True)
            loss=ground_loss(model(x),y)
            loss.backward();opt.step()
            count=int((y>=0).sum())
            valid+=count;positive+=int((y==1).sum());total+=loss.item()*count
        torch.cuda.synchronize()
        train_s=perf_counter()-start
        train_peak=torch.cuda.max_memory_allocated()/2**20
        train_reserved=torch.cuda.max_memory_reserved()/2**20
        torch.cuda.reset_peak_memory_stats()
        start=perf_counter()
        val,_=evaluate(cache["validation"],variant,model)
        score=summary(val)["iou"]
        if not math.isfinite(total) or score is None:
            raise FloatingPointError("Nonfinite training or validation metrics")
        records.append(dict(epoch=epoch,train_bce=total/valid,lr=opt.param_groups[0]["lr"],
                train_valid=valid,train_ground=positive,train_s=train_s,validation_s=perf_counter()-start,
                train_peak_mib=train_peak,train_reserved_mib=train_reserved,
                val_peak_mib=torch.cuda.max_memory_allocated()/2**20,val_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                val_iou=score,process_peak_rss_mib=peak_rss_mib()))
        if score>best:
            best=score
            torch.save(dict(model_state=model.state_dict(),variant=variant,seed=seed,epoch=epoch,
                            parameters=params,validation_iou=score),directory/"best.pt")
        schedule.step()
    write_csv(directory/"epochs.csv",records)
    ck=torch.load(directory/"best.pt",weights_only=True)
    model.load_state_dict(ck["model_state"])
    all_rows=[]
    for split in ("validation","diagnosis"):
        final,packed=evaluate(cache[split],variant,model,True)
        for row in final:row["split"]=split
        all_rows.extend(final)
        np.savez_compressed(directory/f"{split}_masks.npz",**packed)
    write_csv(directory/"per_frame.csv",all_rows)
    measures=dict(variant=variant,seed=seed,parameters=params,best_epoch=ck["epoch"],
        validation_micro_iou=best,diagnosis_micro_iou=summary([r for r in all_rows if r["split"]=="diagnosis"])["iou"],
        train_s=sum(r["train_s"] for r in records),validation_s=sum(r["validation_s"] for r in records),
        peak_train_mib=max(r["train_peak_mib"] for r in records),
        checkpoint_sha256=hashlib.sha256((directory/"best.pt").read_bytes()).hexdigest())
    write_json(directory/"result.json",measures)
    print(json.dumps(measures),flush=True)
    return measures


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    config=json.loads(PROTOCOL.read_text())
    pilot=json.loads(PILOT.read_text())
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    meta=dict(start=datetime.now(timezone.utc).isoformat(),argv=sys.argv,python=sys.executable,
        torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),
        config=config,pilot=pilot,numpy=np.__version__,gpu_capacity_mib=torch.cuda.get_device_properties(0).total_memory/2**20)
    meta["sha256"]={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
          for path in (PROTOCOL,PILOT,Path(__file__),ROOT/"scripts/v33_pointnet_cache.py",
          ROOT/"src/perception_lab/learning/v33_pointnet.py",ROOT/"src/perception_lab/learning/pointnet.py",
          ROOT/"src/perception_lab/learning/ground_data.py",ROOT/"src/perception_lab/pointcloud/ground.py")}
    meta["cache_manifest_sha256"]=hashlib.sha256((args.cache/"manifest.csv").read_bytes()).hexdigest()
    cache={}
    start=perf_counter()
    for split,source in (("train","train"),("validation","validation"),("diagnosis","test")):
        scans=[]
        for seq,(first,last) in pilot["splits"][source].items():
            assert seq in ("04","07")
            for frame in range(first,last+1):
                with np.load(args.cache/f"{seq}_{frame:06}.npz",allow_pickle=False) as f:
                    scans.append((seq,frame,f["features"],f["ids"]))
        cache[split]=scans
    meta["read_cache_s"]=perf_counter()-start
    write_json(args.out/"run.json",meta)
    results=[]
    for seed in config["seeds"]:
        for variant in config["variants"]:
            results.append(run_one(cache,variant,seed,pilot,config,args.out/f"{variant}_{seed}"))
    write_csv(args.out/"summary.csv",results)
    scores={v:np.mean([0.5*(r["validation_micro_iou"]+r["diagnosis_micro_iou"])
                         for r in results if r["variant"]==v]) for v in config["variants"]}
    winner=max(("P1","P2","P3"),key=scores.get)
    checkpoints=[dict(path=f"{r['variant']}_{r['seed']}/best.pt",sha256=r["checkpoint_sha256"],
                      variant=r["variant"],seed=r["seed"]) for r in results if r["variant"] in ("P0",winner)]
    write_json(args.out/"selection.json",dict(candidate=winner,scores=scores,checkpoints=checkpoints,
        stage="04/07 development complete",utc=datetime.now(timezone.utc).isoformat(),source_sha256=meta["sha256"]))


if __name__=="__main__":
    main()
