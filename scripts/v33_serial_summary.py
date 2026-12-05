"""Check supplementary clean/pipeline timing controls against the sealed predictions."""
import argparse
import csv
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def score(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [r for r in csv.DictReader(stream) if r["subset"] == "all" and r["definition"] == "expanded"]


def main(run):
    out = run / "serial_clean"
    groups = []
    for seq in ("05", "08", "09"):
        prefix = seq + "_clean_0"
        fname = prefix + ".csv"
        archive = prefix + "_predictions.zip"
        with ZipFile(out / "geometry" / archive) as replay, ZipFile(run / "ground_final" / archive) as sealed:
            for member in sealed.namelist():
                if sealed.read(member) != replay.read(member):
                    raise ValueError(f"Different frozen geometric mask or row map: {seq}/{member}")
        fresh = score(out / "geometry" / fname)
        case = Path(prefix) / "per_frame.csv"
        rerun = score(out / "network" / case)
        original = score(run / "formal_network" / case)
        keys = ("frame", "method", "train_seed", "failed", "tp", "fp", "fn", "tn", "terrain_tp")
        if sorted(tuple(r[k] for k in keys) for r in rerun) != sorted(tuple(r[k] for k in keys) for r in original):
            raise ValueError("Network recount differs in " + seq)
        netzip = out / "network" / prefix / "predictions.npz"
        with ZipFile(netzip) as replay, ZipFile(run / "formal_network" / prefix / netzip.name) as sealed:
            if set(replay.namelist()) != set(sealed.namelist()):
                raise ValueError("Different network mask members")
            for member in sealed.namelist():
                if sealed.read(member) != replay.read(member):
                    raise ValueError(f"Different frozen neural prediction: {seq}/{member}")
        for method, seed in sorted({(r["method"], r["train_seed"]) for r in fresh + rerun}):
            rows = [r for r in fresh + rerun if r["method"] == method and r["train_seed"] == seed]
            if len(rows) != 150 or len({r["frame"] for r in rows}) != 150:
                raise ValueError("Incomplete replay")
            tp, fp, fn = (sum(int(r[k]) for r in rows) for k in ("tp", "fp", "fn"))
            latency = [float(r["latency_ms"]) for r in rows]
            pipe = [float(r["pipeline_ms"]) for r in rows if r.get("pipeline_ms")]
            groups.append(dict(sequence=seq, method=method, train_seed=seed, frames=len(rows),
                               failures=sum(int(r["failed"]) for r in rows), micro_iou=tp/(tp+fp+fn),
                               mean_ms=np.mean(latency), median_ms=np.median(latency), p95_ms=np.percentile(latency,95),
                               pipeline_p95_ms=np.percentile(pipe,95) if pipe else ""))
    with (out / "timing_and_budget.csv").open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=groups[0])
        w.writeheader()
        w.writerows(groups)
    for method in sorted({r["method"] for r in groups}):
        rows = [r for r in groups if r["method"] == method]
        pipe = [r["pipeline_p95_ms"] for r in rows if r["pipeline_p95_ms"] != ""]
        print(method, "IoU", round(float(np.mean([r["micro_iou"] for r in rows])),5), "P95",
              round(float(np.mean([r["p95_ms"] for r in rows])),2),
              "pipeline P95", round(float(np.mean(pipe)),2) if pipe else "n/a")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    main(p.parse_args().run)
