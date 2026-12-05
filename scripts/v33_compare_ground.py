"""Aggregate all frozen ground conditions without treating points or frames as independent drives."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


COUNT = ("tp","fp","fn","tn","ignored","terrain_tp","terrain_n","sidewalk_tp","sidewalk_n")
GROUP = ("sequence","condition","perturb_seed","method","train_seed","subset","definition")
METRICS = ("precision","recall","micro_iou","macro_iou","terrain_recall","sidewalk_recall",
           "fp","fpr","failure_rate","mean_ms","median_ms","p95_ms","mean_read_ms","mean_model_ms",
           "mean_geometry_ms","mean_forward_ms","max_rss_mib","max_gpu_alloc_mib","max_gpu_reserved_mib",
           "pipeline_p95_ms")


def ratio(a,b):
    return a/b if b else None


def mean(values):
    valid=[v for v in values if v is not None]
    return float(np.mean(valid)) if valid else None


def table(path, rows):
    with path.open("x",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


class Pool:
    def __init__(self):
        self.ids=set()
        self.counts=dict.fromkeys(COUNT,0)
        self.times=defaultdict(list)
        self.ious=[]
        self.failed=0

    def add(self,r):
        frame=int(r["frame"])
        if frame in self.ids:
            raise ValueError(f"Duplicate frame {frame}")
        self.ids.add(frame)
        for k in COUNT:
            self.counts[k]+=int(r[k])
        for k in ("latency_ms","pipeline_ms","geometry_ms","forward_ms","read_ms","model_ms",
                  "rss_mib","process_peak_rss_mib","gpu_allocated_mib","gpu_reserved_mib"):
            if r.get(k) not in ("",None):
                self.times[k].append(float(r[k]))
        tp,fp,fn=(int(r[k]) for k in ("tp","fp","fn"))
        if tp+fp+fn:
            self.ious.append(tp/(tp+fp+fn))
        self.failed+=int(r["failed"])

    def report(self):
        c,t=self.counts,self.times
        tp,fp,fn,tn=(c[k] for k in ("tp","fp","fn","tn"))
        lat=t["latency_ms"]
        return dict(**c,frames=len(self.ids),failures=self.failed,precision=ratio(tp,tp+fp),
                    recall=ratio(tp,tp+fn),micro_iou=ratio(tp,tp+fp+fn),macro_iou=mean(self.ious),
                    terrain_recall=ratio(c["terrain_tp"],c["terrain_n"]),
                    sidewalk_recall=ratio(c["sidewalk_tp"],c["sidewalk_n"]),fpr=ratio(fp,fp+tn),
                    failure_rate=self.failed/len(self.ids),mean_ms=mean(lat),
                    median_ms=float(np.median(lat)),p95_ms=float(np.percentile(lat,95)),
                    mean_read_ms=mean(t["read_ms"]),mean_model_ms=mean(t["model_ms"]),
                    mean_geometry_ms=mean(t["geometry_ms"]),mean_forward_ms=mean(t["forward_ms"]),
                    max_rss_mib=max(t["rss_mib"] or t["process_peak_rss_mib"] or [None]),
                    max_gpu_alloc_mib=max(t["gpu_allocated_mib"] or [None]),
                    max_gpu_reserved_mib=max(t["gpu_reserved_mib"] or [None]),
                    pipeline_p95_ms=float(np.percentile(t["pipeline_ms"],95)) if t["pipeline_ms"] else None)


def average(rows, fields):
    groups=defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in fields)].append(row)
    return [dict(zip(fields,key),**{metric:mean(x[metric] for x in members) for metric in METRICS})
            for key,members in groups.items()]


def seed_stats(rows, names):
    results=[]
    for axis in ("train_seed","perturb_seed"):
        other="train_seed" if axis=="perturb_seed" else "perturb_seed"
        group=["sequence","condition","method","subset","definition"]
        partial=average(rows,group+[axis])
        by=defaultdict(list)
        for r in partial:
            by[tuple(r[k] for k in group)].append(r)
        for key,v in by.items():
            for metric in names:
                xs=[i[metric] for i in v if i[metric] is not None]
                results.append(dict(zip(group,key),seed_axis=axis,averaged_axis=other,metric=metric,
                                    seeds=len(xs),mean=mean(xs),sample_sd=float(np.std(xs,ddof=1)) if len(xs)>1 else None))
    return results


def main(args):
    g=args.ground
    files=[(p,False) for p in sorted(g.glob("[0-9][0-9]_*.csv")) if not p.name.endswith("_author.csv")]
    if args.revised:
        files+= [(p,True) for p in sorted(args.revised.glob("[0-9][0-9]_*.csv")) if not p.name.endswith("_author.csv")]
    if args.network:
        files.extend((p,False) for p in sorted(args.network.rglob("per_frame.csv")))
    groups=defaultdict(Pool)
    supports={}
    for path,revised in files:
        with path.open(encoding="utf-8-sig",newline="") as f:
            for r in csv.DictReader(f):
                if args.revised and path.parent==g and r["method"] in ("raw4","voxel4"):
                    continue
                key=tuple(r[k] for k in GROUP)
                framekey=(r["sequence"],r["frame"],r["condition"],r["perturb_seed"],r["subset"],r["definition"])
                support=(int(r["tp"])+int(r["fn"]),int(r["fp"])+int(r["tn"]),
                         int(r["ignored"]),int(r["terrain_n"]),int(r["sidewalk_n"]))
                if supports.setdefault(framekey,support)!=support:
                    raise ValueError(f"Unequal original truth support at {framekey}: {path}")
                groups[key].add(r)
    if not groups:
        raise ValueError("No score tables")
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    rows=[dict(zip(GROUP,k),**v.report()) for k,v in sorted(groups.items())]
    if args.network:
        scope=json.loads((Path(__file__).resolve().parents[1]/"configs/v33_data_scope.json").read_text())
        protocol=json.loads((Path(__file__).resolve().parents[1]/"configs/v33_evaluation.json").read_text())
        model_seeds={m:{k[4] for k in groups if k[3]==m} for m in {k[3] for k in groups}}
        if not {"single","raw3","voxel3","raw4","voxel4","patchworkpp","P0"}.issubset(model_seeds) or len(model_seeds)!=8:
            raise ValueError("Missing frozen method family")
        for seq,record in scope["sequences"].items():
            a,b=record["scans"]
            for cond in protocol["conditions"]:
                for seed in ([0] if cond=="clean" else protocol["perturbation_seeds"]):
                    for method,seeds in model_seeds.items():
                        if len(seeds)!=(3 if method.startswith("P") else 1):
                            raise ValueError(f"Missing training seed {method}")
                        for tr in seeds:
                            for sub in ["all","near","mid","far"]:
                                for definition in ["strict","expanded"]:
                                    key=(seq,cond,str(seed),method,tr,sub,definition)
                                    if key not in groups or groups[key].ids!=set(range(a,b+1)):
                                        raise ValueError(f"Incomplete frozen cohort {key}")
    perseq=average(rows,["sequence","condition","method","subset","definition"])
    equal=average(perseq,["condition","method","subset","definition"])
    table(out/"individual_seeds.csv",rows)
    table(out/"per_sequence.csv",perseq)
    table(out/"equal_sequence.csv",equal)
    table(out/"seed_spread.csv",seed_stats(rows,["micro_iou","macro_iou","terrain_recall","p95_ms"]))
    joined=perseq+[dict(sequence="equal",**r) for r in equal]
    index={(r["sequence"],r["condition"],r["subset"],r["definition"],r["method"]):r for r in joined}
    deltas=[]
    for key,r in index.items():
        seq,cond,sub,definition,m=key
        refs=[(cond,x) for x in ("P0","raw3","voxel3","patchworkpp") if m!=x]
        if cond!="clean":
            refs.append(("clean",m))
        for c,b in refs:
            base=index.get((seq,c,sub,definition,b))
            if base is None:
                continue
            for metric in ("micro_iou","macro_iou","terrain_recall","p95_ms"):
                x,y=r[metric],base[metric]
                if x is not None and y is not None:
                    deltas.append(dict(sequence=seq,condition=cond,subset=sub,definition=definition,
                        method=m,baseline=b,baseline_condition=c,metric=metric,value=x,baseline_value=y,
                        absolute=x-y,relative_change_pct=ratio(100*(x-y),y),
                        percentage_points=100*(x-y) if metric!="p95_ms" else None))
    table(out/"changes.csv",deltas)
    author=[]
    for path in sorted(g.glob("*_author.csv")):
        with path.open(encoding="utf8") as f:
            records=list(csv.DictReader(f))
        valid=[r for r in records if r["skipped"]=="0"]
        if records:
            author.append(dict(case=path.stem,frames=len(records),skipped=len(records)-len(valid),
                         **{k:mean(float(r[k]) for r in valid) for k in ("precision","recall","f1")}))
    if author:table(out/"patchworkpp_author_fullscan.csv",author)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("ground","output","network","revised"):
        p.add_argument("--"+k,type=Path,required=k in ("ground","output"))
    main(p.parse_args())
