"""Compare published ground results within each window and observation protocol."""
import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
from statistics import mean, stdev


METHODS = ("P0", "P3_1x", "P3_2x", "P3_4x", "raw3", "patchworkpp")
METRICS = ("expanded_micro_iou","expanded_macro_iou","strict_micro_iou","strict_macro_iou",
           "terrain_recall","expanded_fpr","expanded_recall","strict_recall")
TIMES = ("mean_ms","median_ms","p95_ms")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def write(path, rows):
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def base(seq, mode, method, ts, cs, frames, provenance):
    return dict(sequence=seq, condition=mode, method=method, train_seed=int(ts), perturb_seed=int(cs),
                frames=int(frames), parameters=7201 if method=="P0" else 7265 if method.startswith("P3") else "",
                source=provenance, timing_source="", failed_frames=0,
                **dict.fromkeys((*METRICS,*TIMES),""))


def dev_rows(root, old):
    paths = (old/"robo/results/per_run.csv",root/"development/per_run.csv")
    rows = []
    for file in paths:
        for r in read(file):
            method = {"candidate":"P3_2x","original":"P0"}.get(r["method"],r["method"])
            row = base(r["sequence"], r["condition"], method, r["training_seed"], r["perturb_seed"],
                       r["frames"],str(file))
            for target,key in zip(METRICS,("expanded_iou","expanded_macro","strict_iou","strict_macro",
                                   "terrain_recall","expanded_fpr","expanded_recall","strict_recall"),strict=True):
                row[target]=r["observed_"+key]
            rows.append(row)
    times={(r["method"],r["sequence"]):r for r in read(root/"development_timing/summary.csv")}
    for row in rows:
        if row["condition"]=="clean" and row["train_seed"] in (0,20261127):
            cost=times[row["method"],row["sequence"]]
            if int(cost["mismatch"]):
                raise ValueError("Development timing mask mismatch")
            row.update({k:cost[k] for k in TIMES})
            row["timing_source"]="v35 standalone clean, concurrent host jobs"
    return rows


def old_rows(archive):
    src=archive/"ground_final_tables/individual_seeds.csv"
    costs={(r["sequence"],r["method"],r["train_seed"]):r for r in read(archive/"serial_clean/timing_and_budget.csv")}
    pairs={}
    for r in read(src):
        method="P3_1x" if r["method"]=="P3" else r["method"]
        if r["subset"]!="all" or method not in METHODS:
            continue
        identity=r["sequence"],r["condition"],method,r["train_seed"],r["perturb_seed"]
        if identity not in pairs:
            pairs[identity]=base(*identity,r["frames"],str(src))
        row=pairs[identity]
        label=r["definition"]
        row[label+"_micro_iou"]=r["micro_iou"]
        row[label+"_macro_iou"]=r["macro_iou"]
        row[label+"_recall"]=r["recall"]
        if label=="expanded":
            row.update(terrain_recall=r["terrain_recall"],expanded_fpr=r["fpr"],failed_frames=int(r["failures"]))
            source=costs[r["sequence"],r["method"],r["train_seed"]] if r["condition"]=="clean" else r
            row.update({k:source[k] for k in TIMES})
            row["timing_source"]="v33 serial_clean" if r["condition"]=="clean" else "v33 parallel segmented timing"
    return list(pairs.values())


def external_rows(root):
    src=root/"ground01/results/per_run.csv"
    costs={r["method"]:r for r in read(root/"ground01/timing_clean_serial/summary.csv")}
    rows=[]
    for r in read(src):
        if r["scope"]!="all" or r["support"]!="observed":
            continue
        row=base("01",r["condition"],r["method"],r["train_seed"],r["perturb_seed"],r["frames"],str(src))
        row.update({k:r[k] for k in METRICS})
        row["failed_frames"]=int(r["failures"])
        if r["mean_ms"]:
            clean=r["condition"]=="clean"
            cost=costs[r["method"]] if clean else r
            row.update({k:cost[k] for k in TIMES})
            row["timing_source"]="v35 clean serial, concurrent host jobs" if clean else "v35 batch, concurrent host jobs"
        rows.append(row)
    return rows


def average_seeds(rows, metric):
    seeds=defaultdict(list)
    for row in rows:
        v=row[metric]
        if v!="" and math.isfinite(float(v)):
            seeds[row["train_seed"]].append(float(v))
    values=[mean(replicates) for replicates in seeds.values()]
    return (mean(values) if values else "", stdev(values) if len(values)>1 else "", len(values))


def build(args):
    archive=args.outputs/"v33_20261129_124751"
    rows=dev_rows(args.run,args.outputs/"v34_round_20261129_b")+old_rows(archive)+external_rows(args.run)
    groups=defaultdict(list)
    for rec in rows:
        groups[rec["sequence"],rec["condition"],rec["method"]].append(rec)
    result=[]
    for (seq,cond,method),reps in sorted(groups.items()):
        counts={r["frames"] for r in reps}
        expected=81 if seq=="04" else 600 if seq=="01" else 150
        pairs={(r["train_seed"],r["perturb_seed"]) for r in reps}
        want_n=(3 if method.startswith("P") else 1)*(1 if cond=="clean" else 2)
        if counts!={expected} or len(reps)!=len(pairs) or len(pairs)!=want_n:
            raise ValueError(f"Inconsistent coverage: {seq}/{cond}/{method}, {counts}, {pairs}")
        row=dict(sequence=seq,condition=cond,method=method,unique_frames=expected,
                 seeds=len({r["train_seed"] for r in reps}),perturb_seeds=len({r["perturb_seed"] for r in reps}),
                 failed_frame_runs=sum(r["failed_frames"] for r in reps),parameters=reps[0]["parameters"],
                 timing_sources="|".join(sorted({r["timing_source"] for r in reps if r["timing_source"]})))
        for key in (*METRICS,*TIMES):
            row[key],row[key+"_train_sd"],row[key+"_n"]=average_seeds(reps,key)
        result.append(row)
    for seq in ("04","07","01"):
        if any((seq,cond,m) not in groups for cond in ("clean","incomplete_echo","beam_missing") for m in METHODS):
            raise ValueError("Missing required current or development comparison")
    args.out.mkdir(parents=True,exist_ok=False)
    write(args.out/"per_run.csv",rows)
    write(args.out/"ground.csv",result)
    write(args.out/"networks.csv",[r for r in result if r["method"].startswith("P")])
    print(len(rows),"run summaries;",len(result),"sequence-condition-method groups")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--outputs",type=Path,required=True)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    build(p.parse_args())
