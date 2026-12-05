"""Recount ground-label recall from prior masks on original ROI rows, without reading sealed data."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import csv
import json
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZipFile

import numpy as np
from v34_robo3d import PROTOCOL, cases, load_table, unpack
from v35_unified_tables import read, write


CLASSES=(40,44,48,49,60,72)
SEEDS=(20261127,20261128,20261129)


def count(rows, ids, masks, identity):
    den=np.bincount(ids.astype(np.int32),minlength=73)
    for (model,seed),mask in masks.items():
        hits=np.bincount(ids[mask].astype(np.int32),minlength=73)
        for c in CLASSES:
            rows.append(dict(**identity,method=model,train_seed=seed,class_id=c,
                             hits=int(hits[c]),points=int(den[c])))


def dev(args, rows):
    for seq, frames, cond, cs, case in cases(json.loads(PROTOCOL.read_bytes())):
        geometry=args.old/"robo/geometry"/case
        with ExitStack() as ctx:
            source=ctx.enter_context(ZipFile(geometry/"masks.zip"))
            p0=ctx.enter_context(ZipFile(args.old/"robo/original"/case/"masks.zip"))
            p2=ctx.enter_context(ZipFile(args.old/"robo/candidate"/case/"masks.zip"))
            added=ctx.enter_context(ZipFile(args.run/"development"/(case+".zip")))
            for frame, entry in zip(frames,load_table(geometry/"manifest.csv"),strict=True):
                stem=f"{frame:06}"
                ids=np.fromfile(args.data/"sequences"/seq/"labels"/(stem+".label"),dtype="<u4")&65535
                if len(ids)!=int(entry["raw"]):
                    raise ValueError("Label count mismatch")
                observed=ids[unpack(source.read(stem+"/roi"),len(ids))]
                masks={("patchworkpp",0):unpack(source.read(stem+"/patchworkpp"),len(observed)),
                       ("raw3",0):unpack(added.read(stem+"/raw3_0"),len(observed))}
                for s in SEEDS:
                    for model,archive in (("P0",p0),("P3_2x",p2)):
                        masks[model,s]=unpack(archive.read(f"{stem}/{s}"),len(observed))
                    for model in ("P3_1x","P3_4x"):
                        masks[model,s]=unpack(added.read(f"{stem}/{model}_{s}"),len(observed))
                count(rows,observed,masks,dict(sequence=seq,frame=frame,condition=cond,perturb_seed=cs))


def history(args, rows):
    for seq,first in (("05",2448),("08",2475),("09",572)):
        geo=args.v33/f"ground_final/{seq}_clean_0_predictions.zip"
        net=args.v33/f"formal_network/{seq}_clean_0/predictions.npz"
        with ZipFile(geo) as geometry,np.load(net,allow_pickle=False) as network:
            for frame in range(first,first+150):
                stem=f"{frame:06}"
                ids=np.fromfile(args.data/"sequences"/seq/"labels"/(stem+".label"),dtype="<u4")&65535
                original=np.cumsum(np.frombuffer(geometry.read(stem+"/rows_delta_i4.bin"),"<i4"))
                net_rows=np.flatnonzero(unpack(network[stem+"_original_roi"].tobytes(),len(ids)))
                if not np.array_equal(original,net_rows):
                    raise ValueError(f"History ROI mismatch: {seq}/{stem}")
                masks={(m,0):unpack(geometry.read(stem+"/"+m+".bits"),len(original)) for m in ("raw3","patchworkpp")}
                for var,model in (("P0","P0"),("P3","P3_1x")):
                    for seed in SEEDS:
                        masks[model,seed]=unpack(network[f"{stem}_{var}_{seed}"].tobytes(),len(original))
                count(rows,ids[original],masks,dict(sequence=seq,frame=frame,condition="clean",perturb_seed=0))


def run(args):
    rows=[]
    args.out.mkdir(parents=True,exist_ok=False)
    dev(args,rows)
    history(args,rows)
    write(args.out/"historical_and_dev_frames.csv",rows)
    group=defaultdict(lambda:[0,0])
    for r in rows:
        key=tuple(r[k] for k in ("sequence","condition","method","train_seed","perturb_seed","class_id"))
        value=group[key]
        value[0]+=r["hits"]
        value[1]+=r["points"]
    for r in read(args.run/"ground01/results/per_run.csv"):
        if r["scope"]=="all" and r["support"]=="observed":
            for c in CLASSES:
                group["01",r["condition"],r["method"],int(r["train_seed"]),int(r["perturb_seed"]),c]=[
                    int(r[f"class{c}_hits"]),int(r[f"class{c}_n"])]
    per_seed=[]
    for key,(hits,n) in sorted(group.items()):
        per_seed.append(dict(zip(("sequence","condition","method","train_seed","perturb_seed","class_id"),key),
                             hits=hits,points=n,recall=hits/n if n else ""))
    write(args.out/"per_run.csv",per_seed)
    sets=defaultdict(lambda:defaultdict(list))
    for r in per_seed:
        bucket=sets[r["sequence"],r["condition"],r["method"],r["class_id"]]
        if r["recall"]!="":
            bucket[r["train_seed"]].append(r["recall"])
    out=[]
    for key, by_seed in sets.items():
        values=[mean(v) for v in by_seed.values()]
        out.append(dict(zip(("sequence","condition","method","class_id"),key),
                        recall_mean=mean(values) if values else "",train_seed_sd=stdev(values) if len(values)>1 else "",
                        defined_train_seeds=len(values)))
    write(args.out/"by_class.csv",out)
    print(len(rows),"development and historical per-frame class counts;",len(per_seed),"run-class counts")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","v33","old","run","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(p.parse_args())
