"""Independent recount of immutable original-ROI masks. Contains no model or fitting code."""
import csv
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np

if __package__:
    from .v35_ground01 import cid, csv_rows, file_paths, pack, save_rows, sha, unpack, utc, write_json
else:
    from v35_ground01 import cid, csv_rows, file_paths, pack, save_rows, sha, unpack, utc, write_json


SCOPES=("all","r0_10","r10_20","r20_plus","xnear","xmid","xfar")
CLASSES=(40,44,48,49,60,72)
STRICT=(2,3,6)


def safe_ratio(a,b):
    return a/b if b else None


def codetable(xyz,ids):
    category=np.ones(len(ids),np.int32)
    category[(ids==0)|(ids==1)]=0
    for k,semantic in enumerate(CLASSES,2):
        category[ids==semantic]=k
    xzone=np.searchsorted([5,20],xyz[:,0],side="right")
    rzone=np.searchsorted([10,20],np.hypot(xyz[:,0],xyz[:,1]),side="right")
    return (((3*xzone+rzone)*8+category)*2).astype(np.int32)


def confusion_by_zone(code,pred):
    cells=np.bincount(code+pred,minlength=144).reshape(3,3,8,2)
    return np.concatenate((cells.sum(axis=(0,1))[None],cells.sum(axis=0),cells.sum(axis=1)))


def counts(cells):
    out={}
    valid=cells[1:].sum(axis=0)
    for name,index in (("strict",STRICT),("expanded",(2,3,4,5,6,7))):
        fn,tp=cells[list(index)].sum(axis=0)
        tn,fp=valid-[fn,tp]
        for key,val in (("tp",tp),("fp",fp),("tn",tn),("fn",fn)):
            out[name+"_"+key]=int(val)
    for i,semantic in enumerate(CLASSES,2):
        out[f"class{semantic}_hits"]=int(cells[i,1])
        out[f"class{semantic}_n"]=int(cells[i].sum())
    out["ignored"]=int(cells[0].sum())
    return out


def ratios(row):
    ratios={}
    for name in ("expanded","strict"):
        tp,fp,fn,tn=(row[f"{name}_{k}"] for k in ("tp","fp","fn","tn"))
        ratios[name+"_micro_iou"]=safe_ratio(tp,tp+fp+fn)
        ratios[name+"_fpr"]=safe_ratio(fp,fp+tn)
        ratios[name+"_precision"]=safe_ratio(tp,tp+fp)
        ratios[name+"_recall"]=safe_ratio(tp,tp+fn)
    for semantic in CLASSES:
        ratios[f"class{semantic}_recall"]=safe_ratio(row[f"class{semantic}_hits"],row[f"class{semantic}_n"])
    ratios["terrain_recall"]=ratios["class72_recall"]
    return ratios


def score(out,snap):
    import hashlib
    from perception_lab.pointcloud.kitti import load_kitti_bin, load_semantickitti_label
    from perception_lab.pointcloud.processing import crop_roi_mask
    plan=snap["protocol"]
    target=out/"results"
    target.mkdir()
    archives={}
    runtime={}
    manifest={(int(r["frame"]),cid(r["condition"],int(r["perturb_seed"]))):r
              for r in csv_rows(out/"observations/manifest.csv")}
    pooled={}
    macro=defaultdict(list)
    latency=defaultdict(list)
    failures=defaultdict(int)
    streams=[("geometry",m,0) for m in plan["geometry"]]
    streams += [("network",m,s) for m in plan["network_weights"] for s in plan["train_seeds"]]
    with ExitStack() as stack:
        raw_fp=stack.enter_context((target/"frames.csv").open("x",encoding="utf8",newline=""))
        writer=None
        obs=stack.enter_context(ZipFile(out/"observations/rows.zip"))
        for cond,seed in plan["conditions"]:
            key=cid(cond,seed)
            for family in ("network","geometry"):
                folder=out/family/key
                if not (folder/"complete.json").exists():
                    raise ValueError(f"Incomplete inference {folder}")
                archives[family,key]=stack.enter_context(ZipFile(folder/"predictions.zip"))
                for r in csv_rows(folder/"runtime.csv"):
                    runtime[key,r["method"],int(r["train_seed"]),int(r["frame"])]=r
        for frame in range(600):
            scan_path,label_path=file_paths(frame)
            scan=load_kitti_bin(scan_path)
            ids=load_semantickitti_label(label_path,expected_points=len(scan))
            if any(sha(p)!=snap["scan_label_sha256"][p.name] for p in (scan_path,label_path)):
                raise ValueError("Scoring inputs differ from frozen ingestion hashes")
            clean_rows=np.flatnonzero(crop_roi_mask(scan,*plan["roi_closed"]))
            clean={}
            for condition,seed in plan["conditions"]:
                key=cid(condition,seed)
                keep=unpack(obs.read(f"{key}/{frame:06}"),len(scan))[clean_rows]
                rows=clean_rows[keep]
                if hashlib.sha256(rows.astype("<i4").tobytes()).hexdigest()!=manifest[frame,key]["roi_sha256"]:
                    raise ValueError("Scoring ROI differs from inference")
                code=codetable(scan[rows,:3],ids[rows])
                for family,method,train_seed in streams:
                    p=unpack(archives[family,key].read(f"{frame:06}/{method}/{train_seed}"),len(rows))
                    if condition=="clean":
                        clean[method,train_seed]=p
                    masks=[("observed",p,key)]
                    if condition!="clean":
                        masks.append(("clean_on_survivors",clean[method,train_seed][keep],"clean_0"))
                    for support,mask,source_key in masks:
                        timing=runtime[source_key,method,train_seed,frame]
                        e2e=timing["e2e_ms"] if support=="observed" else ""
                        matrices=confusion_by_zone(code,mask)
                        for scope,mat in zip(SCOPES,matrices,strict=True):
                            group=(method,train_seed,condition,seed,scope,support)
                            if group not in pooled:
                                pooled[group]=mat.copy()
                            else:
                                pooled[group]+=mat
                            count=counts(mat)
                            frame_iou={}
                            for protocol in ("expanded","strict"):
                                tp,fp,fn=(count[protocol+"_"+k] for k in ("tp","fp","fn"))
                                val=safe_ratio(tp,tp+fp+fn)
                                frame_iou[protocol+"_iou"]=val
                                if val is not None:
                                    macro[group,protocol].append(val)
                            failures[group]+=int(timing["failed"])
                            if e2e:
                                latency[group].append(float(e2e))
                            record=dict(sequence="01",frame=frame,method=method,train_seed=train_seed,condition=condition,
                                        perturb_seed=seed,scope=scope,support=support,points=int(mat.sum()),
                                        failed=int(timing["failed"]),error=timing["error"],e2e_ms=e2e,
                                        **frame_iou,**count)
                            if writer is None:
                                writer=csv.DictWriter(raw_fp,fieldnames=record)
                                writer.writeheader()
                            writer.writerow(record)
            if frame%100==99:
                print("scored",frame+1,flush=True)
    summaries=[]
    for group,mat in pooled.items():
        method,ts,cond,ps,scope,support=group
        totals=counts(mat)
        row=dict(sequence="01",method=method,train_seed=ts,condition=cond,perturb_seed=ps,scope=scope,
                 support=support,frames=600,failures=failures[group],points=int(mat.sum()),**totals,**ratios(totals))
        for protocol in ("expanded","strict"):
            v=macro[group,protocol]
            row[protocol+"_macro_iou"]=mean(v) if v else None
            row[protocol+"_defined_frames"]=len(v)
        ms=latency[group]
        row.update(mean_ms=mean(ms) if ms else None,median_ms=float(np.median(ms)) if ms else None,
                   p95_ms=float(np.percentile(ms,95)) if ms else None)
        summaries.append(row)
    save_rows(target/"per_run.csv",summaries)
    write_json(target/"complete.json",dict(completed_utc=utc(),frames=600,observations=3000,
                                           model_frame_predictions=600*5*len(streams),
                                           freeze_sha256=sha(out/"freeze.json"),
                                           per_run_sha256=sha(target/"per_run.csv"),frames_sha256=sha(target/"frames.csv")))
