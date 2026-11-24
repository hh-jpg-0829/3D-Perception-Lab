"""Replay the Stage 5 clean control against previously generated Stage 1 and Stage 4 evidence."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def verify(ground_csv, stage4_npz, robustness, output):
    """Require exact confusion counts and the same source frame keys before comparing poses."""
    fields = ("tp","fp","fn","tn","ignored")
    with ground_csv.open(encoding="utf-8-sig",newline="") as f:
        original = {(r["sequence"],int(r["frame"]),r["definition"]):tuple(int(r[k]) for k in fields)
                    for r in csv.DictReader(f) if r["method"]=="piecewise"}
    checked = set()
    with (robustness/"ground_per_frame.csv").open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            if r["condition"]!="clean" or r["population"]!="observed":
                continue
            key = (r["sequence"],int(r["frame"]),r["definition"])
            if key in checked or original.get(key)!=tuple(int(r[k]) for k in fields):
                raise ValueError(f"Duplicate or inconsistent clean ground row {key}")
            checked.add(key)
    metadata = json.loads((robustness/"run_meta.json").read_bytes())
    expected = {(s,f,d) for s,(lo,hi) in metadata["scope"].items() for f in range(lo,hi+1)
                for d in ("strict","expanded")}
    if not expected or checked != expected:
        raise ValueError("Clean control ground coverage differs from the frozen windows")
    differences = []
    with np.load(stage4_npz) as before, np.load(robustness/"trajectories.npz") as after:
        for seq,(lo,hi) in metadata["scope"].items():
            np.testing.assert_array_equal(before[seq+"_ids"],np.arange(lo,hi+1))
            np.testing.assert_array_equal(after[seq+"_ids"],before[seq+"_ids"])
            for field in ("links","poses","segments"):
                base = before[f"{seq}_C_constant_velocity_{field}"]
                new = after[f"{seq}_clean_{field}"]
                np.testing.assert_allclose(base,new,atol=1e-10,rtol=0,equal_nan=True)
                finite = np.isfinite(base)
                differences.append(dict(sequence=seq,field=field,rows=len(base),finite_coefficients=int(finite.sum()),
                                        max_abs_difference=float(np.max(np.abs(base[finite]-new[finite])))))
    paths = (ground_csv,stage4_npz,robustness/"ground_per_frame.csv",robustness/"trajectories.npz")
    result = dict(checked_ground_rows=len(checked),ground_confusion_fields=fields,
                  identical_ground_counts=True,trajectories=differences,
                  file_sha256={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    with output.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-csv",required=True,type=Path)
    parser.add_argument("--stage4-npz",required=True,type=Path)
    parser.add_argument("--robustness",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.ground_csv,args.stage4_npz,args.robustness,args.output),indent=2))
