"""Serial, single-window inference for frozen V2.1 models including transfer and thresholding."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from wm21_score import check_stage, load_inputs, model_for, write_csv


@torch.inference_mode()
def measure(fn, arr, indexes, gpu):
    for i in indexes[:8]:
        fn(arr[i:i+1])
    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    values=[]
    for i in indexes:
        start=perf_counter()
        fn(arr[i:i+1])
        if gpu:
            torch.cuda.synchronize()
        values.append((perf_counter()-start)*1000)
    return dict(windows=len(values),mean_ms=np.mean(values),median_ms=np.median(values),p95_ms=np.percentile(values,95),
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if gpu else None,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20 if gpu else None)


def run(args):
    rows=[]
    for stage_name in ("budget","dynamic","observation","spacetime"):
        args.stage=args.fit/stage_name
        cfg, reg, entries=check_stage(args.stage)
        data,obs=load_inputs(args,cfg,reg)
        h=data["history"]
        indexes=np.linspace(0,len(h)-1,64,dtype=int)
        if stage_name=="budget":
            for rule in ("persistence","fusion"):
                def cpu(x):
                    base=x[:,-1] if rule=="persistence" else np.count_nonzero(x,axis=1)>=2
                    return np.repeat(base[:,None],3,axis=1)
                rows.append(dict(stage=stage_name,variant=rule,seed=0,device="cpu",params=0,
                                 **measure(cpu,h,indexes,False)))
        tri=np.stack((h,obs["history_free"],~(h|obs["history_free"])),axis=2)
        for meta,directory in entries:
            old=stage_name=="budget"
            torch.cuda.empty_cache()
            model=model_for(args.stage,meta,directory,"best","cuda")
            levels=dict(occupancy=meta["epochs"]["best"]["thresholds"],observable=[.5]*3)
            if meta.get("dynamic_thresholds"):
                levels["dynamic"]=meta["dynamic_thresholds"]
            levels={k:torch.tensor(v,device="cuda")[None,:,None,None] for k,v in levels.items()}
            def forward(x):
                raw=model(torch.from_numpy(x).to("cuda",dtype=torch.float32))
                heads={"occupancy":raw} if old else raw
                return {k:(v.sigmoid()>=levels[k]).cpu().numpy() for k,v in heads.items()}
            arr=h if old else tri if meta["input"]=="tristate" else h[:,:,None]
            rows.append(dict(stage=stage_name,variant=meta["variant"],seed=meta["seed"],device="cuda",
                             params=sum(p.numel() for p in model.parameters()),**measure(forward,arr,indexes,True)))
            del model, levels
    args.output.parent.mkdir(parents=True,exist_ok=True)
    write_csv(args.output,rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("fit","data","observation","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.set_defaults(split="test")
    torch.set_num_threads(2)
    run(p.parse_args())
