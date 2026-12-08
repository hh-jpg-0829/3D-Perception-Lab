"""Run T1/T2/T3 after the Full CNN queue using its batch, seed, split, loss and selection rule."""
import argparse
import gc
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch.utils.data import Subset

from train_v23_full import (disk_guard, exclusive_run, read_admission, run_training, sha,
                            verified_smoke, write_json)
from v24_full_inputs import TransformerDataset
from perception_lab.world_model.v24_model import FullTransformer, GROUPS


ROOT=Path(__file__).resolve().parents[1]


def model_sources():
    paths=[ROOT/"scripts"/n for n in ("train_v24_full.py","train_v23_full.py","v24_full_inputs.py",
           "v23_full_motion_prior.py","v23_full_recovery_eval.py","v23_full_admission.py")]
    paths+=[ROOT/"src"/"perception_lab"/"world_model"/n for n in ("mini_model.py","full_training_data.py",
            "full_motion_prior.py","full_recovery.py","v24_model.py","v24_attention.py")]
    from v23_full_recovery_eval import recovery_hashes
    return {**{p.relative_to(ROOT).as_posix():sha(p) for p in paths},
            **{"recovery/"+k:v for k,v in recovery_hashes().items()}}


def verify_cnn(queue,manifest_hash,gate,kernel):
    status=json.loads((queue/"queue_status.json").read_bytes())
    groups=("M1","M4","M5","M7")
    if status.get("state")!="completed" or status["groups"]!=list(groups):
        raise ValueError("All four Full CNN runs must be complete before Transformer training")
    choice=json.loads((queue/"training_choice.json").read_bytes())
    proof={}
    for group in groups:
        run=queue/("train_"+group)
        done=json.loads((run/"queue_complete.json").read_bytes())
        cfg=json.loads((run/"protocol.json").read_bytes())
        if (cfg["manifest"]!=manifest_hash or cfg["gate"]!=sha(gate) or cfg["kernel"]!=sha(kernel)
                or cfg["config"]["group"]!=group or cfg["config"]["mode"]!="train"
                or cfg["config"]["seed"]!=choice["seed"] or cfg["config"]["epochs"]!=choice["epochs"]
                or cfg["effective_batch"]!=choice["batch"] or cfg["config"]["learning_rate"]!=choice["learning_rate"]):
            raise ValueError("CNN protocol differs from the proposed comparison")
        for name in ("best.pt","latest.pt","epochs.json"):
            if done["outputs"][name]!=sha(run/name):
                raise ValueError("CNN completion record or artifact changed")
        epochs=json.loads((run/"epochs.json").read_bytes())
        if [r["epoch"] for r in epochs]!=list(range(1,choice["epochs"]+1)):
            raise ValueError("Incomplete CNN epoch history")
        proof[group]={"protocol":sha(run/"protocol.json"),"completed":sha(run/"queue_complete.json")}
    if (choice["effective_batch"]!=choice["batch"] or choice["batch"]<1 or choice["epochs"]<1 or
            choice["gradient_accumulation"]!=1 or status["seed"]!=choice["seed"] or status["epochs"]!=choice["epochs"]):
        raise ValueError("CNN training choice and queue summary differ")
    return choice,proof


def train_one(settings,mode,group,train,dev,device,identity):
    directory=settings.run_dir
    directory.mkdir(parents=True,exist_ok=True)
    marker=directory/"queue_complete.json"
    with exclusive_run(directory):
        disk_guard(settings.cache_root,directory)
        protocol=directory/"protocol.json"
        if protocol.exists() and json.loads(protocol.read_bytes())!=identity:
            raise ValueError("Run directory is bound to another model, protocol or source")
        if marker.exists():
            done=json.loads(marker.read_bytes())
            if (not protocol.exists() or done["protocol_sha256"]!=sha(protocol)
                    or any(done["outputs"][k]!=sha(directory/k) for k in ("epochs.json","best.pt","latest.pt"))):
                raise ValueError("Completed Transformer receipt or weights changed")
            return
        write_json(protocol,identity)
        settings.resume=(directory/"latest.pt").is_file()
        if mode=="train":
            smoke=directory.parent/("smoke_"+group)
            verified_smoke(smoke,identity)
            smoke_setting=json.loads((smoke/"protocol.json").read_bytes())["config"]
            if any(smoke_setting[k]!=identity["config"][k] for k in ("spatial","temporal","seed","batch_size")):
                raise ValueError("Transformer attention ablation differs from smoke")
        seed=settings.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        if device.type=="cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        model=FullTransformer(group,spatial=identity["config"]["spatial"],temporal=identity["config"]["temporal"]).to(device)
        run_training(model,train,dev,settings,device,identity)
        outputs={k:sha(directory/k) for k in ("best.pt","latest.pt","epochs.json")}
        write_json(marker,dict(protocol_sha256=sha(protocol),outputs=outputs))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","gate","data-root","cache-root","cnn-queue","run-root","kernel"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--groups",nargs="+",choices=GROUPS,default=list(GROUPS))
    p.add_argument("--spatial",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--temporal",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--checkpoint-steps",type=int,default=100)
    args=p.parse_args()
    if args.checkpoint_steps<1 or len(args.groups)!=len(set(args.groups)):
        p.error("Invalid checkpoint period or duplicate group")
    device=torch.device(args.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    mh=read_admission(args.manifest,args.gate,kernel=args.kernel,data_root=args.data_root)
    choice,proof=verify_cnn(args.cnn_queue,mh,args.gate,args.kernel)
    args.run_root.mkdir(parents=True,exist_ok=True)
    args.cache_root.mkdir(parents=True,exist_ok=True)
    sources=model_sources()
    with exclusive_run(args.run_root):
        for mode in ("smoke","train"):
            for group in args.groups:
                cfg=dict(mode=mode,group=group,device=args.device,data_root=str(args.data_root),
                         manifest=str(args.manifest),learning_rate=choice["learning_rate"],seed=choice["seed"],
                         epochs=1 if mode=="smoke" else choice["epochs"],batch_size=choice["effective_batch"],
                         workers=choice["workers"],spatial=args.spatial,temporal=args.temporal)
                identity=dict(config=cfg,manifest=mh,sources=sources,gate=sha(args.gate),kernel=sha(args.kernel),
                              cnn_proof=proof,torch_version=str(torch.__version__),effective_batch=cfg["batch_size"],
                              gradient_accumulation=1)
                settings=argparse.Namespace(**cfg,run_dir=args.run_root/(mode+"_"+group),
                                cache_root=args.cache_root,checkpoint_steps=args.checkpoint_steps)
                datasets=[]
                for part in ("train","dev"):
                    ds=TransformerDataset(args.data_root,args.manifest,part,args.cache_root,group,cfg["seed"],args.kernel)
                    ds.prepare_labels()
                    datasets.append(Subset(ds,range(min(len(ds),2*cfg["batch_size"]))) if mode=="smoke" else ds)
                train_one(settings,mode,group,*datasets,device,identity)
                del datasets,ds
                gc.collect()
        write_json(args.run_root/"queue_status.json",dict(state="completed",groups=args.groups,
                   seed=choice["seed"],epochs=choice["epochs"],spatial=args.spatial,temporal=args.temporal))


if __name__=="__main__":
    main()
