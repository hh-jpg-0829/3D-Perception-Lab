"""Aggregate V2.1 per-window exports; keep undefined rates blank and training seeds separate."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev


def rows(path):
    with path.open(newline="", encoding="utf8") as file:
        yield from csv.DictReader(file)


def save(path, records):
    keys = list(dict.fromkeys(k for row in records for k in row))
    with path.open("x", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, keys)
        writer.writeheader()
        writer.writerows(records)


def ratio(a, b):
    return a/b if b else None


def stats(c, windows):
    res = {}
    for prefix in ("occ","static","dyn","fix","known_occ","known_free","observable"):
        if prefix+"_tp" not in c:
            continue
        tp, fp, fn = [c[prefix+"_"+k] for k in ("tp","fp","fn")]
        metrics = {"iou":(tp,tp+fp+fn),"precision":(tp,tp+fp),"recall":(tp,tp+fn),"f1":(2*tp,2*tp+fp+fn)}
        res.update({prefix+"_"+k:ratio(*pair) if min(tp,fp,fn)>=0 else None for k,pair in metrics.items()})
    res.update(moving_occ_recall=ratio(c["moving_hits"],c["moving_total"]),
               new_occ_recall=ratio(c["new_hits"],c["new_total"]))
    if "dyn_new_hits" in c:
        res["dyn_new_recall"] = ratio(c["dyn_new_hits"],c["new_total"])
    if "unknown" in c:
        res.update(unknown_fraction=ratio(c["unknown"],windows*96*96),
                   unknown_predicted_occupied_fraction=ratio(c["unknown_pred_occ"],c["unknown"]))
    return res


def metadata(dirname):
    if "__" not in dirname:
        return dict(variant=dirname,seed=0,weight="rule",threshold="rule")
    run, weight, threshold = dirname.split("__")
    name, seed = run.rsplit("_",1)
    return dict(variant=name,seed=int(seed),weight=weight,threshold=threshold)


def summarize(run, out):
    out.mkdir(parents=True, exist_ok=False)
    totals, blocks, sectors, latencies = [], [], [], []
    for receipt in sorted((run/"score").glob("*/*/receipt.json")):
        split_dir = receipt.parent
        group = dict(stage=split_dir.parent.name, split=split_dir.name)
        latencies.extend(dict(**group,**row) for row in rows(split_dir/"latency.csv"))
        for path in sorted(split_dir.glob("*/windows.csv")):
            key = {**group,**metadata(path.parent.name)}
            buckets, sizes = defaultdict(Counter),Counter()
            for win in rows(path):
                h, block = int(win["horizon"]),int(win["anchor"])//60
                nums = {k:int(v) for k,v in win.items() if k not in ("sequence","anchor","target","horizon")}
                for index in ((h,-1),(h,block)):
                    buckets[index].update(nums)
                    sizes[index] += 1
            for (h,block), c in sorted(buckets.items()):
                n = sizes[h,block]
                nums = {**key,"horizon":h,"windows":n,**stats(c,n),**c}
                if block == -1:
                    totals.append(nums)
                else:
                    blocks.append(dict(anchor_block_60=block,**nums))
            by_width = defaultdict(Counter)
            for win in rows(path.parent/"sectors.csv"):
                by_width[int(win["width"])].update({k:int(win[k]) for k in ("tp","fp","fn","observed_outside")})
            for width,c in by_width.items():
                tp,fp,fn = c["tp"],c["fp"],c["fn"]
                sectors.append(dict(**key,width=width,**c,iou=ratio(tp,tp+fp+fn),
                                    precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn)))
    if not totals:
        raise ValueError("No completed scores")
    grouped = defaultdict(list)
    groupkeys = ("stage","split","variant","weight","threshold","horizon")
    for row in totals:
        grouped[tuple(row[k] for k in groupkeys)].append(row)
    means = []
    for key, replicas in grouped.items():
        seedlist = sorted(r["seed"] for r in replicas)
        if seedlist not in ([0],[20261203,20261204,20261205]):
            raise ValueError(f"Missing or duplicate training seeds: {key}, {seedlist}")
        record = dict(zip(groupkeys,key),seeds=len(replicas))
        for k in replicas[0]:
            if k.endswith(("_iou","_recall","_precision","_f1","_fraction")):
                vs = [r[k] for r in replicas if r[k] is not None]
                record.update({k+"_defined":len(vs),k+"_mean":mean(vs) if len(vs)==len(replicas) else None,
                               k+"_sd":stdev(vs) if len(vs)==len(replicas) and len(vs)>1 else None})
        means.append(record)
    for file,data in (("per_seed.csv",totals),("per_60_frame_block.csv",blocks),("three_seed.csv",means),
                      ("sectors_by_seed.csv",sectors),("latency_by_seed.csv",latencies)):
        save(out/file,data)
    return len(totals),len(means)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    print(summarize(a.run,a.output))
