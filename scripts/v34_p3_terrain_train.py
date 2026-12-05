"""Paired P3 terrain sampling experiment, restricted to the frozen 04/07 development cache."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from perception_lab.learning.ground_data import ground_targets
from perception_lab.learning.pointnet import ground_loss
from perception_lab.learning.terrain_sampling import terrain_training_rows
from perception_lab.learning.v33_pointnet import make_model, yaw_features
from v33_pointnet_train import PILOT, PROTOCOL, ROOT, evaluate, peak_rss_mib, summary, write_csv, write_json


PLAN = ROOT / "configs/v34_p3_terrain_sampling.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_and_load(cache_dir, archive, plan, output):
    previous = json.loads((archive / "run.json").read_bytes())
    for name, digest in previous["sha256"].items():
        if sha(ROOT / name) != digest:
            raise ValueError(f"Frozen P3 source or config changed: {name}")
    if sha(cache_dir / "manifest.csv") != previous["cache_manifest_sha256"]:
        raise ValueError("Development cache manifest mismatch")
    with (cache_dir / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        manifest = {(r["sequence"], int(r["frame"])):r for r in csv.DictReader(stream)}
    cached, hashes = {}, []
    for split in ("train", "validation", "diagnosis"):
        seq, first, last = plan["splits"][split]
        if seq != ("07" if split == "diagnosis" else "04"):
            raise ValueError("Unapproved development sequence")
        cached[split] = []
        for i in range(first,last+1):
            path = cache_dir / f"{seq}_{i:06}.npz"
            meta = manifest[seq,i]
            with np.load(path, allow_pickle=False) as frame:
                x, ids, rows = frame["features"],frame["ids"],frame["rows"]
            if (meta["split"] != split or x.shape != (int(meta["roi_points"]), 6)
                    or x.dtype != np.float32 or ids.shape != (len(x),) or ids.dtype != np.uint16
                    or rows.shape != ids.shape or rows[0]<0 or rows[-1]>=int(meta["raw_points"])
                    or not (np.diff(rows)>0).all() or not np.isfinite(x).all()):
                raise ValueError(f"Cache mismatch: {path.name}")
            cached[split].append((seq,i,x,ids))
            hashes.append(dict(split=split, sequence=seq, frame=i, cache_sha256=sha(path)))
    if len(manifest)!=len(hashes):
        raise ValueError("Unexpected frame entries in development cache manifest")
    write_csv(output/"cache_sha256.csv",hashes)
    return cached


class TrainingFrames(Dataset):
    def __init__(self, frames, seed, weight, count, yaw_limit):
        self.frames, self.seed, self.weight = frames, seed, weight
        self.count, self.yaw_limit = count, yaw_limit
        self.epoch = 0
        self.ledger = []

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        seq, frame, features, ids = self.frames[i]
        rows = terrain_training_rows(ids, self.count, self.seed, self.epoch, (seq,frame), self.weight)
        selected = ids[rows]
        rng = np.random.default_rng([self.seed,self.epoch,int(seq),frame,2201])
        angle = np.radians(rng.uniform(-self.yaw_limit,self.yaw_limit))
        self.ledger.append(dict(sequence=seq,frame=frame,epoch=self.epoch,yaw_rad=angle,
                                sampled=len(rows),terrain=int((selected==72).sum()),
                                ignored=int(((selected==0)|(selected==1)).sum()),
                                roi_row_indices_sha256=hashlib.sha256(rows.astype("<i4").tobytes()).hexdigest()))
        x = yaw_features(features[rows], angle)
        return torch.from_numpy(x), torch.from_numpy(ground_targets(selected, "expanded"))


def train_one(cache, seed, weight, pilot, protocol, out):
    out.mkdir()
    torch.manual_seed(seed)
    model = make_model("P3").cuda()
    optimizer = torch.optim.AdamW(model.parameters(),lr=pilot["lr"],weight_decay=pilot["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,pilot["epochs"],eta_min=pilot["final_lr"])
    scans = TrainingFrames(cache["train"],seed,weight,pilot["sample_points"],protocol["yaw_degrees"])
    loader = DataLoader(scans,batch_size=pilot["batch_size"],shuffle=True,num_workers=0,
                        generator=torch.Generator().manual_seed(seed))
    best = -1.
    records = []
    for epoch in range(1,pilot["epochs"]+1):
        scans.epoch = epoch
        model.train()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        loss_sum = valid = positives = 0
        for x,y in loader:
            x,y = x.cuda(),y.cuda()
            optimizer.zero_grad(set_to_none=True)
            loss = ground_loss(model(x),y)
            loss.backward()
            optimizer.step()
            count = int((y>=0).sum())
            valid += count
            positives += int((y==1).sum())
            loss_sum += loss.item()*count
        torch.cuda.synchronize()
        train_time = perf_counter()-start
        peak = torch.cuda.max_memory_allocated()/2**20
        reserved = torch.cuda.max_memory_reserved()/2**20
        start = perf_counter()
        val,_ = evaluate(cache["validation"],"P3",model)
        iou = summary(val)["iou"]
        if not np.isfinite(loss_sum) or iou is None or not np.isfinite(iou):
            raise FloatingPointError("Undefined training or validation result")
        records.append(dict(epoch=epoch,train_bce=loss_sum/valid,lr=optimizer.param_groups[0]["lr"],
                            train_valid=valid,train_ground=positives,train_s=train_time,
                            validation_s=perf_counter()-start,train_peak_mib=peak,
                            train_reserved_mib=reserved,val_iou=iou,process_peak_rss_mib=peak_rss_mib()))
        if iou>best:
            best = iou
            chosen = dict(model_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                          variant="P3",weight=weight,seed=seed,epoch=epoch,validation_iou=iou,
                          parameters=sum(v.numel() for v in model.parameters()))
        schedule.step()
    torch.save(chosen,out/"best.pt")
    model.load_state_dict(chosen["model_state"])
    write_csv(out/"epochs.csv",records)
    write_csv(out/"sampling.csv",scans.ledger)
    scored = []
    for split in ("validation","diagnosis"):
        rows, packed = evaluate(cache[split],"P3",model,final=True)
        scored.extend(dict(split=split,**row) for row in rows)
        np.savez_compressed(out/f"{split}_masks.npz",**packed)
    write_csv(out/"per_frame.csv",scored)
    result = dict(weight=weight, seed=seed, parameters=chosen["parameters"], best_epoch=chosen["epoch"],
                  best_val_iou=best, train_s=sum(r["train_s"] for r in records),
                  validation_s=sum(r["validation_s"] for r in records),
                  peak_train_mib=max(r["train_peak_mib"] for r in records),
                  checkpoint_sha256=sha(out/"best.pt"))
    write_json(out/"result.json",result)
    return result


def verify_control(archive, replay, seed):
    previous = archive/f"P3_{seed}"
    def load(path):
        return torch.load(path/"best.pt", map_location="cpu", weights_only=True)
    left,right = load(previous),load(replay)
    if left["epoch"]!=right["epoch"] or not all(torch.equal(v,right["model_state"][k])
                                                for k,v in left["model_state"].items()):
        raise ValueError(f"1x checkpoint differs from original P3 seed {seed}")
    frames = 0
    for split in ("validation","diagnosis"):
        with np.load(previous/f"{split}_masks.npz") as a,np.load(replay/f"{split}_masks.npz") as b:
            if set(a.files)!=set(b.files) or any(not np.array_equal(a[k],b[k]) for k in a.files):
                raise ValueError(f"1x predictions differ: {seed}/{split}")
            frames += len(a.files)
    return dict(seed=seed, best_epoch=left["epoch"], identical_weight_tensors=len(left["model_state"]),
                identical_frame_masks=frames, original_checkpoint_sha256=sha(previous/"best.pt"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("cache","baseline","out"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    plan=json.loads(PLAN.read_bytes())
    protocol=json.loads(PROTOCOL.read_bytes())
    pilot=json.loads(PILOT.read_bytes())
    if (plan["seeds"]!=protocol["seeds"] or plan["variant"]!="P3"
            or plan["terrain_weights"]!=[1,2,4] or plan["terrain_id"]!=72):
        raise ValueError("Expected preregistered P3 sampling plan")
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    meta=dict(python=sys.executable,torch=str(torch.__version__),numpy=np.__version__,argv=sys.argv,
              gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,protocol_sha256=sha(PLAN),
              trainer_sha256=sha(Path(__file__)),sampler_sha256=sha(ROOT/"src/perception_lab/learning/terrain_sampling.py"),
              historical_source_sha256=json.loads((args.baseline/"run.json").read_bytes())["sha256"])
    write_json(args.out/"run.json",meta)
    cache=verify_and_load(args.cache,args.baseline,plan,args.out)
    results,controls=[],[]
    for weight in plan["terrain_weights"]:
        for seed in plan["seeds"]:
            folder=args.out/f"w{weight}_{seed}"
            result=train_one(cache,seed,weight,pilot,protocol,folder)
            results.append(result)
            if weight==1:
                controls.append(verify_control(args.baseline,folder,seed))
            print(json.dumps(result),flush=True)
        if weight==1:
            write_csv(args.out/"historical_control.csv",controls)
    write_csv(args.out/"completed.csv",results)


if __name__=="__main__":
    main()
