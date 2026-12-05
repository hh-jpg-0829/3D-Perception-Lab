"""Read archived R2/V3.5 results and independently recount a frozen detection comparison (WSL CPU).

Checks IDs, hashes, all annotation fields, failures and fixed-operating-point
confusions. Does not invoke project inference/scoring, change existing outputs,
or purport to independently reimplement the official 3D rotated IoU/AP kernel.
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows(path):
    with path.open(encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def write_rows(path, records):
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, records[0])
        writer.writeheader()
        writer.writerows(records)


def archive(path):
    return json.loads(path.read_bytes())


def load_annotations(path):
    with path.open("rb") as f:
        return pickle.load(f)


def annotation_difference(current, historical):
    missing = set(current) ^ set(historical)
    numeric, bits = set(missing), set(missing)
    for key in current.keys() & historical.keys():
        a, b = np.asarray(current[key]), np.asarray(historical[key])
        if a.dtype != b.dtype or a.shape != b.shape or not np.array_equal(a, b):
            numeric.add(key)
        if (a.dtype != b.dtype or a.shape != b.shape or
                (a.dtype.hasobject and key in numeric) or
                (not a.dtype.hasobject and a.tobytes(order="C") != b.tobytes(order="C"))):
            bits.add(key)
    return numeric, bits


def inspect_freeze(run, old):
    receipt = archive(run/"freeze.json")
    config = receipt["cfg"]
    base = archive(old/"freeze.json")
    require(sha(run/"manifest.csv") == receipt["manifest_sha256"], "manifest SHA mismatch")
    for filename, digest in receipt["model_files"].items():
        require(sha(Path(filename)) == digest == base["files"].get(filename), f"model input {filename}")
    split, = [Path(p) for p in receipt["model_files"] if p.endswith("/val.txt")]
    full = split.read_text().splitlines()
    expected_indices = [k * 3769 // 120 for k in range(120)]
    ids = [full[i] for i in expected_indices]
    entries = list(rows(run/"manifest.csv"))
    require(len(set(full)) == len(full) == 3769 and ids == receipt["all_ids"], "split or order")
    require([r["frame"] for r in entries] == ids
            and [int(r["split_index"]) for r in entries] == expected_indices, "selected frame keys")
    require([r["smoke"] for r in entries] == ["True"]*8 + ["False"]*112, "smoke keys")
    require(config["score_threshold"] == base["score_threshold"] == 0.1, "operating point differs")
    require(archive(run/"environment.json")["nms"] == base["nms"], "NMS differs")
    root = Path(__file__).resolve().parents[1]
    for filename, digest in receipt["code"].items():
        frozen = run/"source"/Path(filename).relative_to(root)
        require(sha(frozen) == digest, f"snapshot {filename}")
    train = Path(base["training_dir"])
    grade = {}
    files_checked = 0
    for row in entries:
        stem = row["frame"]
        for name, ext in (("velodyne",".bin"),("image_2",".png"),("calib",".txt"),("label_2",".txt")):
            path = train/name/(stem+ext)
            require(sha(path) == row[name+"_sha256"], f"input bytes {name}/{stem}")
            files_checked += 1
        for j, line in enumerate((train/"label_2"/(stem+".txt")).read_text().splitlines()):
            f = line.split()
            if (f[0] in ("Car","Pedestrian","Cyclist") and float(f[1]) <= 0.30 and
                    int(f[2]) <= 1 and float(f[7])-float(f[5]) > 25):
                grade[stem, j] = f[0]
    return ids, grade, files_checked, receipt


def inspect_inference(run, old, scoring, ids):
    groups = [("clean","no_processing")] + [(c,m) for c in (
        "beam_missing","outlier_injection","cross_talk","incomplete_echo")
        for m in ("no_processing","sor","ror","range_fill")]
    keys = {(s,c,m) for s in ids for c,m in groups}
    log = list(rows(run/"frames.csv"))
    entry = {(r["frame"],r["condition"],r["method"]):r for r in log}
    require(set(entry) == keys and len(log) == len(keys), "duplicate, absent or unexpected frame/branch")
    failed = [k for k,r in entry.items() if r["status"] != "ok" or r["error"]]
    require(not failed, f"failed inference {failed}")
    filemap = archive(scoring/"receipt.json")["exported_sha256"]
    sidecars = {stem:load_annotations(run/"observations"/stem/"predictions.pkl") for stem in ids}
    require(all(set(v) == {f"{c}_{m}" for c,m in groups} for v in sidecars.values()), "sidecar branch keys")
    detections, classfields, comparisons = {}, {}, []
    for c,m in groups:
        name = f"{c}_{m}"
        p = run/(name+".pkl")
        require(sha(p) == filemap[name], f"scored predictions changed {name}")
        annos = load_annotations(p)
        require([a["frame_id"] for a in annos] == ids, "prediction ledger order "+name)
        for stem, current in zip(ids, annos, strict=True):
            k = stem,c,m
            require(len(current["score"]) == int(entry[k]["detections"]), f"box count {k}")
            diff, byte_diff = annotation_difference(current, sidecars[stem][name])
            require(not diff and not byte_diff, f"batch/per-frame annotations disagree {k}")
            detections[k] = len(current["score"])
            classfields[k] = current["name"], current["score"]
            if c == "clean":
                ref = load_annotations(old/"per_frame"/(stem+".pkl"))
                d, b = annotation_difference(current, ref)
                comparisons.append(dict(frame=stem, new_boxes=len(current["score"]), old_boxes=len(ref["score"]),
                                        value_or_dtype_diffs=" ".join(sorted(d)), bit_diffs=" ".join(sorted(b))))
    return groups, detections, classfields, comparisons


def audit_confusions(scoring, ids, branches, classfields, qualified):
    categories = ("Car","Pedestrian","Cyclist")
    counts = {}
    for row in rows(scoring/"frame_counts.csv"):
        stem,c,m,cls = (row[k] for k in ("frame","condition","method","category"))
        key = stem,c,m,cls
        require(key not in counts, f"duplicate per-frame counts {key}")
        fp_rows = list(map(int,row["fp_detection_indexes"].split()))
        names,scores = classfields[stem,c,m]
        require(len(fp_rows) == len(set(fp_rows)) and
                all(0<=j<len(scores) and names[j] == cls and scores[j]>=0.1 for j in fp_rows), f"bad FP row {key}")
        counts[key] = (int(row["tp"]), len(fp_rows), int(row["fn"]))
        require(len(fp_rows) == int(row["fp"]), f"FP disagreement {key}")
    require(set(counts) == {(s,c,m,cls) for s in ids for c,m in branches for cls in categories}, "missing frame counts")
    seen = set()
    per_frame = defaultdict(Counter)
    for row in rows(scoring/"gt_outcomes.csv"):
        stem,c,m,cls = (row[k] for k in ("frame","condition","method","category"))
        gt_idx,hit = int(row["gt_index"]),int(row["hit"])
        key = stem,c,m,gt_idx
        require(key not in seen and qualified.get((stem,gt_idx))==cls and hit in (0,1), f"invalid GT outcome {key}")
        seen.add(key)
        per_frame[stem,c,m,cls][hit] += 1
    totals = defaultdict(Counter)
    for (s,c,m,cls),(tp,fp,fn) in counts.items():
        ledger = per_frame[s,c,m,cls]
        require(ledger[1]==tp and ledger[0]==fn, f"frame confusion totals {s}/{c}/{m}/{cls}")
        totals[c,m,cls].update(tp=ledger[1],fp=fp,fn=ledger[0])
    published = list(rows(scoring/"operating_points.csv"))
    require(len(published)==len(totals) and set(totals)=={(r["condition"],r["method"],r["category"]) for r in published},
            "op-point keys")
    out = []
    raw_support = Counter(qualified.values())
    for row in published:
        group = row["condition"],row["method"],row["category"]
        t = totals[group]
        tp,fp,fn = t["tp"],t["fp"],t["fn"]
        require([tp,fp,fn] == [int(row[k]) for k in ("tp","fp","fn")], f"op counts {group}")
        p = tp/(tp+fp) if tp+fp else None
        r = tp/(tp+fn) if tp+fn else None
        for field, val in (("precision",p),("recall",r)):
            require((val is None and not row[field]) or (val is not None and abs(val-float(row[field])) <= 1e-12),
                    f"operating point {field} {group}")
        out.append(dict(condition=group[0], method=group[1], category=group[2], tp=tp, fp=fp, fn=fn,
                        precision=p, recall=r, moderate_eligible=raw_support[group[2]],
                        excluded_from_tp_plus_fn=raw_support[group[2]] - tp - fn))
    return counts,out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run","reference","scores","output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    a = parser.parse_args()
    ids, qualified, nfiles, frozen = inspect_freeze(a.run,a.reference)
    branches, dets, cls, clean = inspect_inference(a.run,a.reference,a.scores,ids)
    raw, points = audit_confusions(a.scores,ids,branches,cls,qualified)
    a.output.mkdir(parents=True, exist_ok=False)
    write_rows(a.output/"clean_parity.csv",clean)
    write_rows(a.output/"operating_points.csv",points)
    out = dict(frames=len(ids), input_file_hashes=nfiles, frozen_model_inputs=len(frozen["model_files"]),
               frozen_source_hashes=len(frozen["code"]), branches=len(branches), inference_keys=len(dets),
               unique_failure_count=0, boxes_all_branches=sum(dets.values()), clean_boxes=sum(r["new_boxes"] for r in clean),
               old_boxes=sum(r["old_boxes"] for r in clean), clean_value_differences=sum(bool(r["value_or_dtype_diffs"]) for r in clean),
               clean_byte_differences=sum(bool(r["bit_diffs"]) for r in clean), frame_class_counts=len(raw),
               operating_points=len(points), primary_metrics_recounted=len(points)*2,
               eligible_moderate_gt=dict(Counter(qualified.values())), max_gt_excluded=max(p["excluded_from_tp_plus_fn"] for p in points),
               freeze_sha256=sha(a.run/"freeze.json"), scoring_receipt_sha256=sha(a.scores/"receipt.json"),
               argv=sys.argv, scope="R2 frozen inputs, frame/branch coverage, raw clean parity and fixed-threshold P/R."
                                    " Ground-truth outcomes and FP indexes supplied by official matching; AP not independently re-implemented.")
    (a.output/"receipt.json").write_text(json.dumps(out,indent=2),encoding="utf8")
    print(json.dumps(out),flush=True)


if __name__ == "__main__":
    main()
