"""Measure point-level abnormal return suppression using known simulated edits."""
import argparse
import csv
from pathlib import Path

import numpy as np
from v4_geometry_benchmark import ratio,save_csv


def confusion(flagged, truth, group):
    return dict(tp=int(np.count_nonzero(group & flagged & truth)),
                fp=int(np.count_nonzero(group & flagged & ~truth)),
                fn=int(np.count_nonzero(group & ~flagged & truth)),
                tn=int(np.count_nonzero(group & ~flagged & ~truth)))


def rates(counts):
    tp,fp,fn,tn=[counts[key] for key in ("tp","fp","fn","tn")]
    return dict(precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),
                genuine_false_removal_rate=ratio(fp,fp+tn))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    with (args.run/"input_manifest.csv").open(newline="",encoding="utf8") as f:
        inputs=list(csv.DictReader(f))
    args.output.mkdir(parents=True,exist_ok=False)
    rows=[]
    for frame in inputs:
        for condition in ("clean","outlier_injection","cross_talk"):
            trial=args.run/(frame["sequence"]+"_"+frame["frame"].zfill(6))/condition
            with np.load(trial/"observation.npz") as obs:
                x,y=obs["points"][:,:2].astype(np.float64).T
                horizontal=np.hypot(x,y)
                truth=obs["is_generated"].copy()
                truth[obs["changed_indices"]]=True
            for method in ("no_processing","sor","ror"):
                with np.load(trial/(method+".npz")) as rec:
                    links=rec["input_index"]
                flagged=np.ones(len(truth),dtype=bool)
                flagged[links[links>=0]]=False
                for name,group in (("all",np.ones(len(x),dtype=bool)),("lt20m",horizontal<20),
                                   ("20to40m",(horizontal>=20)&(horizontal<40)),("ge40m",horizontal>=40)):
                    count=confusion(flagged,truth,group)
                    rows.append(dict(sequence=frame["sequence"],frame=frame["frame"],condition=condition,
                                     method=method,group=name,**count,**rates(count)))
    save_csv(args.output/"frames.csv",rows)
    pooled=[]
    for key in dict.fromkeys((r["condition"],r["method"],r["group"]) for r in rows):
        subset=[r for r in rows if (r["condition"],r["method"],r["group"])==key]
        counts={k:sum(r[k] for r in subset) for k in ("tp","fp","fn","tn")}
        pooled.append(dict(condition=key[0],method=key[1],group=key[2],frames=len(subset),**counts,**rates(counts)))
    save_csv(args.output/"pooled.csv",pooled)
    print(f"{len(rows)} paired frame/method/range rows; {len(pooled)} pooled groups")


if __name__=="__main__":
    main()
