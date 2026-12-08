"""Scene-level recovery metrics and paired bootstrap CIs from frozen per-frame geometry counts."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


COUNTS=("n_out","n_ref","hit_out","hit_ref","free_insertions")
METRICS=("precision","recall","fscore","free_violation_rate","mean_defined_chamfer_m")


def divide(x,y):
    return np.divide(x,y,out=np.full(np.broadcast_shapes(np.shape(x),np.shape(y)),np.nan),where=y>0)


def metrics(a):
    n,ref,hit,found,free,cd_sum,cd_n = a.T
    p,r=divide(hit,n),divide(found,ref)
    # A supported reference and no recovered hit yields F=0, including explicit abstentions.
    f=np.where(ref>0,np.where((hit==0)|(found==0),0,divide(2*hit*found,hit*ref+found*n)),np.nan)
    return np.stack([p,r,f,divide(free,n),divide(cd_sum,cd_n)],axis=-1)


def number(x):
    return float(x) if np.isfinite(x) else None


def analyze(frames,out,draws=10000,seed=20261207,references=("static","gated")):
    if draws<2:
        raise ValueError("At least two bootstrap draws required")
    out.mkdir(parents=True,exist_ok=False)
    totals=defaultdict(lambda:np.zeros(7))
    support=defaultdict(dict)
    status_counts=defaultdict(lambda:[0,0])
    with frames.open(newline="",encoding="utf8") as f:
        for row in csv.DictReader(f):
            method,budget,domain,scene=row["method"],int(row["budget"]),row["domain"],row["scene"]
            arm=(method,budget,domain)
            key=(scene,row["anchor"])
            if key in support[arm]:
                raise ValueError("Repeated scene/anchor within a method, budget and domain")
            counts=np.array([int(row[k]) for k in COUNTS])
            n,r,h,k,free=counts
            if min(counts)<0 or h>n or k>r or free>n:
                raise ValueError("Invalid hidden-surface geometry counts")
            support[arm][key]=(r,row.get("reference_sha256",""),row["candidate_sha256"])
            total=totals[arm,scene]
            total[:5]+=counts
            if row["chamfer_m"]:
                cd=float(row["chamfer_m"])
                if not np.isfinite(cd) or cd<0 or not r or not n:
                    raise ValueError("Invalid defined Chamfer")
                total[5:]+=(cd,1)
            status_counts[arm,scene][0]+=1
            status_counts[arm,scene][1]+=row["status"]!="ok"
    if not totals:
        raise ValueError("Empty input")
    scenes=sorted({k[1] for k in totals})
    # Equal-probability whole-scene resampling, shared across every method/seed.
    weights=np.random.default_rng(seed).multinomial(len(scenes),np.full(len(scenes),1/len(scenes)),size=draws)
    by_scene,summary,contrasts=[],[],[]
    baselines={}
    by_arm={}
    for arm,population in sorted(support.items()):
        method,budget,domain=arm
        base=baselines.setdefault((budget,domain),population)
        if population!=base:
            raise ValueError("Method/seed frame roster, source pool or hidden references differ")
        values=np.stack([totals[arm,s] for s in scenes])
        local=metrics(values)
        micro=metrics(values.sum(axis=0,keepdims=True))[0]
        by_arm[arm]=(local,micro,metrics(weights @ values))
        for i,s in enumerate(scenes):
            frames_n,abstain=status_counts[arm,s]
            by_scene.append(dict(method=method,budget=budget,domain=domain,scene=s,frames=frames_n,
                         geometry_abstentions=abstain,**{k:int(x) for k,x in zip(COUNTS,values[i,:5],strict=True)},
                         **{k:number(x) for k,x in zip(METRICS,local[i],strict=True)}))
        for i,metric in enumerate(METRICS):
            defined=local[:,i][np.isfinite(local[:,i])]
            summary.append(dict(method=method,budget=budget,domain=domain,metric=metric,micro=number(micro[i]),
                                scene_macro=number(defined.mean()) if len(defined) else None,
                                defined_scenes=len(defined),all_scenes=len(scenes)))
    for (m,b,d),(local,micro,boot) in sorted(by_arm.items()):
        for ref in references:
            if ref==m or (ref,b,d) not in by_arm:
                continue
            ref_local,ref_micro,ref_boot=by_arm[ref,b,d]
            for i,metric in enumerate(METRICS):
                differences=local[:,i]-ref_local[:,i]
                good=np.isfinite(differences)
                boot_macro=divide(weights[:,good]@differences[good],weights[:,good].sum(axis=1))
                boot_micro=boot[:,i]-ref_boot[:,i]
                def ci(x):
                    defined=x[np.isfinite(x)]
                    return np.quantile(defined,[.025,.975]).tolist() if good.sum()>1 and len(defined) else None
                contrasts.append(dict(method=m,reference=ref,budget=b,domain=d,metric=metric,
                         delta_micro=number(micro[i]-ref_micro[i]),delta_scene_macro=number(differences[good].mean()) if good.any() else None,
                         micro_ci95=ci(boot_micro),scene_macro_ci95=ci(boot_macro),paired_defined_scenes=int(good.sum())))
    for name,items in (("scenes.csv",by_scene),("metrics.csv",summary)):
        with (out/name).open("x",encoding="utf8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(items[0]))
            writer.writeheader()
            writer.writerows(items)
    with frames.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    receipt=dict(frames_csv_sha256=digest,scenes=scenes,bootstrap_unit="scene",draws=draws,seed=seed,
                 units="probability differences; Chamfer differences in m",contrasts=contrasts)
    (out/"paired_scene_ci.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n",encoding="utf8")
    return receipt


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--draws",type=int,default=10000)
    p.add_argument("--seed",type=int,default=20261207)
    p.add_argument("--reference",action="append")
    a=p.parse_args()
    result=analyze(a.frames,a.output,a.draws,a.seed,a.reference or ("static","gated"))
    print(json.dumps({"scene_count":len(result["scenes"]),"contrasts":len(result["contrasts"]),"draws":a.draws}))
