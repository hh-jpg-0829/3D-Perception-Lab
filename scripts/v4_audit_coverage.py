"""CPU-only independent audit of supplemental KITTI Object R2 validation coverage.

Uses local trusted prediction files. Reads frozen inputs and experiment artifacts;
creates new audit receipts. No project inference, recovery or scoring functions.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from hashlib import file_digest, sha256
from itertools import product
import json
import os
from pathlib import Path
import pickle
import re
import sys

import numpy as np
from PIL import Image


CONDITIONS = ("beam_missing", "incomplete_echo", "outlier_injection")
METHODS = ("no_processing", "sor", "ror", "range_fill")
BRANCHES = list(product(CONDITIONS, METHODS))
CLASSES = ("Car", "Pedestrian", "Cyclist")
FIELDS = {"score": (), "location": (3,), "dimensions": (3,), "rotation_y": (),
          "bbox": (4,), "boxes_lidar": (7,), "alpha": (), "occluded": (), "truncated": ()}
SPOTS = [0, 1, 1884, 1885, 3768]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def packed_digest(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def pkl(path):
    with path.open("rb") as f:
        return pickle.load(f)


def records(path):
    with path.open(encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def dump(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, indent=2)


def key(cond, method):
    return f"{cond}_{method}"


def preflight(base):
    target, prior = base / "detection_coverage", base / "r2/run"
    freeze, pilot = load(target / "freeze.json"), load(prior / "freeze.json")
    parent = load(base / "r2/full_run/freeze.json")
    manifest = list(records(target / "manifest.csv"))
    ids = freeze["all_ids"]
    val, = [Path(p) for p in freeze["model_files"] if p.endswith("/val.txt")]
    check(ids == val.read_text().splitlines() == [r["frame"] for r in manifest] == parent["all_ids"], "ID order")
    check(len(ids) == len(set(ids)) == 3769, "full scope")
    check(freeze["manifest_sha256"] == digest(target / "manifest.csv") == parent["manifest_sha256"], "manifest")
    check(freeze["pilot_ids"] == [ids[i * 3769 // 120] for i in range(120)] == pilot["all_ids"],
          "exact pilot selection")
    score = base / "r2/scores/ap_r40.csv"
    check(digest(score) == freeze["pilot_scores_sha256"] and digest(prior / "freeze.json") == freeze["pilot_protocol_sha256"],
          "historic pilot evidence")
    registered = datetime.fromisoformat(freeze["utc"]).timestamp()
    check(score.stat().st_mtime <= registered and datetime.fromisoformat(pilot["utc"]).timestamp() < registered,
          "supplement must be registered after pilot scoring")
    check(set(CONDITIONS) == set(pilot["cfg"]["conditions"]) - {"clean", "cross_talk"}, "selection")
    check(freeze["cfg"]["conditions"] == list(CONDITIONS) and freeze["cfg"]["methods"] == list(METHODS),
          "supplemental groups")
    for field in ("score_threshold", "operating_point", "seed_base", "far_camera_z_m", "sparse_clean_inbox_points_max"):
        check(freeze["cfg"][field] == pilot["cfg"][field], "changed " + field)
    for path, h in {**freeze["code"], **freeze["model_files"]}.items():
        check(digest(Path(path)) == h, "changed frozen software: " + path)
    check(freeze["model_files"] == pilot["model_files"], "model hashes")
    for cond, method in BRANCHES:
        b = key(cond, method)
        check(digest(prior / (b + ".pkl")) == freeze["pilot_predictions"][b], "pilot branch " + b)
    return dict(scope="Post-pilot supplemental scope; all three remaining conditions, four treatments.",
                freeze_utc=freeze["utc"], pilot_ap_utc=datetime.fromtimestamp(score.stat().st_mtime, timezone.utc).isoformat(),
                conditions=CONDITIONS, methods=METHODS, population=len(ids), pilot=120, fresh=len(ids)-120,
                registered_manifest=freeze["manifest_sha256"], pilot_sha256=freeze["pilot_protocol_sha256"],
                checked_code=len(freeze["code"]), checked_model_files=len(freeze["model_files"]),
                note="cfg.sample_rule and cfg.stopping retain the 120-frame pilot wording; all_ids and supplemental execution specify the extension.")


def replay(clean, condition, seed):
    """Reconstruct the three observations from the published frozen mild parameters."""
    rng = np.random.RandomState(seed)
    keep = np.ones(len(clean), dtype=bool)
    added = np.empty((0, 4), dtype=np.float32)
    if condition == "beam_missing":
        yaw = (-np.arctan2(clean[:, 1], -clean[:, 0]) / np.pi + 1) / 2
        ring = np.minimum(np.r_[0, np.cumsum((yaw[:-1] > .8) & (yaw[1:] < .2))], 63)
        keep &= ~np.isin(ring, rng.choice(np.arange(4, 59), 16, replace=True))
    elif condition == "incomplete_echo":
        eligible = np.flatnonzero(clean[:, 3] <= np.quantile(clean[:, 3], .25))
        keep[rng.choice(eligible, int(.75 * len(eligible)), replace=False)] = False
    elif condition == "outlier_injection":
        count = int(.01 * len(clean))
        xyz = clean[:, :3].astype(np.float64)
        added = np.empty((count, 4), np.float32)
        added[:, :3] = rng.uniform(xyz.min(0), xyz.max(0), size=(count, 3))
        added[:, 3] = rng.choice(clean[:, 3], count, replace=True)
    return keep, added


def unpack(bits, count):
    check(bits.dtype == np.uint8 and bits.shape == ((count + 7)//8,), "invalid packed mask")
    full = np.unpackbits(bits, bitorder="little")
    check(not full[count:].any(), "non-zero padding bits")
    return full[:count].astype(bool)


def annotation(a, stem):
    n = len(a["name"])
    check(a["frame_id"] == stem and set(a["name"]).issubset(CLASSES), "prediction identity/classes " + stem)
    for field, tail in FIELDS.items():
        v = np.asarray(a[field])
        check(v.shape == (n, *tail) and np.isfinite(v).all(), f"invalid {stem}/{field}")
    check(np.all((a["score"] >= .1) & (a["score"] <= 1)), "detection threshold")
    check(np.all(a["dimensions"] > 0) and np.all(a["boxes_lidar"][:, 3:6] > 0), "box dimensions")
    return n


def identical(a, b):
    check(set(a) == set(b), "annotation schema")
    for field in a:
        x, y = np.asarray(a[field]), np.asarray(b[field])
        check(x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes(), "annotation field " + field)


def upstream_ap(path):
    """Read native evaluator's strict-overlap R40 blocks, independently of the CSV exporter."""
    table = {}
    selected = None
    for line in path.read_text(encoding="utf8").splitlines():
        if " AP" in line and "@" in line:
            match = re.fullmatch(r"(Car|Pedestrian|Cyclist) AP_R40@([\d.]+), ([\d.]+), ([\d.]+):", line.strip())
            selected = None
            if match:
                cat = match[1]
                wanted = .7 if cat == "Car" else .5
                if all(float(x) == wanted for x in match.groups()[1:]):
                    selected = cat
        elif selected:
            match = re.fullmatch(r"(bev|3d)\s+AP:\s*([\d.]+),\s*([\d.]+),\s*([\d.]+)", line.strip())
            if match:
                for idx, difficulty in enumerate(("easy", "moderate", "hard"), start=2):
                    k = selected, match[1], difficulty
                    check(k not in table, "duplicate official AP")
                    table[k] = float(match[idx])
    check(len(table) == 18, "missing native AP lines " + str(path))
    return table


def fov_count(points, calib, shape):
    def hom(x):
        return np.column_stack((x, np.ones(len(x), np.float32)))
    t, rect, cam = (calib[k].reshape(3, -1) for k in ("Tr_velo_to_cam", "R0_rect", "P2"))
    xyz = hom(points[:, :3]) @ (t.T @ rect.T)
    projected = hom(xyz) @ cam.T
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = projected[:, :2] / xyz[:, 2:3]
    return int(np.count_nonzero((projected[:, 2] - cam[2, 3] >= 0)
               & (uv[:, 0] >= 0) & (uv[:, 0] < shape[0]) & (uv[:, 1] >= 0) & (uv[:, 1] < shape[1])))


def spot(base, train, position):
    target, prior = base / "detection_coverage", base / "r2/run"
    frozen = load(target / "freeze.json")
    stem = frozen["all_ids"][position]
    historic = stem in frozen["pilot_ids"]
    folder = prior / "observations" / stem if historic else target / "frames" / stem
    annos = pkl(folder / ("predictions.pkl" if historic else "detections.pkl"))
    manifest, = [r for r in records(target / "manifest.csv") if r["frame"] == stem]
    for k, ext in (("velodyne", ".bin"), ("calib", ".txt"), ("image_2", ".png"), ("label_2", ".txt")):
        check(digest(train / k / (stem + ext)) == manifest[k + "_sha256"], "spot source hash " + stem + k)
    clean = np.fromfile(train / "velodyne" / (stem + ".bin"), dtype="<f4").reshape(-1, 4)
    calib = {k: np.fromstring(v, sep=" ", dtype=np.float32) for k, v in
             (line.split(":", 1) for line in (train / "calib" / (stem + ".txt")).read_text().splitlines()
              if line.strip())}
    with Image.open(train / "image_2" / (stem + ".png")) as im:
        shape = im.size
    gt = Counter()
    for line in (train / "label_2" / (stem + ".txt")).read_text().splitlines():
        f = line.split()
        check(len(f) == 15 and np.isfinite(np.asarray(f[1:], float)).all(), "malformed GT")
        gt[f[0]] += 1
    timings = {(r["condition"], r["method"]):r for r in records(folder / "latency.csv" if historic else target / "fresh_frames.csv")
               if r.get("frame") == stem}
    rows = []
    for cond in CONDITIONS:
        kept, added = replay(clean, cond, frozen["cfg"]["seed_base"] + int(stem))
        incoming = np.concatenate((clean[kept], added))
        with np.load(folder / (cond + ".npz"), allow_pickle=False) as z:
            if historic:
                idx = np.r_[np.flatnonzero(kept), np.full(len(added), -1, dtype=np.int64)]
                check(np.array_equal(idx, z["source_index"]) and np.array_equal(np.flatnonzero(~kept), z["deleted_indices"])
                      and np.array_equal(added, z["added_points"]) and not len(z["changed_indices"]), "pilot observation")
            else:
                check(np.array_equal(kept, unpack(z["observed_original_little"], len(clean))) and
                      np.array_equal(added, z["injected_xyzi"]), "fresh observation")
            for method in METHODS:
                if historic and method == "no_processing":
                    keep, gen = np.arange(len(incoming)), np.empty((0, 4), np.float32)
                elif historic:
                    with np.load(folder / (key(cond, method) + ".npz"), allow_pickle=False) as q:
                        src, gen = q["input_index"], q["generated_points"]
                        keep = src[src >= 0]
                        check(np.array_equal(src, np.r_[keep, np.full(len(gen), -1, np.int64)]), "pilot input_index")
                else:
                    keep = np.flatnonzero(unpack(z[method + "_kept_little"], len(incoming)))
                    gen = z[method + "_generated_xyzi"]
                check((not len(keep) or 0 <= keep[0] <= keep[-1] < len(incoming))
                      and np.all(np.diff(keep) > 0), "unordered or invalid observed indices")
                check(gen.shape == (len(gen), 4) and gen.dtype == np.float32 and np.isfinite(gen).all(), "generated XYZI")
                if method != "range_fill":
                    check(not len(gen), "suppression/identity generated points")
                if method == "no_processing":
                    check(np.array_equal(keep, np.arange(len(incoming))), "identity discarded inputs")
                output = np.concatenate((incoming[keep], gen))
                count = fov_count(output, calib, shape)
                timing = timings[cond, method]
                check(count == int(timing["fov_points"]), f"independent FOV count {stem}/{cond}/{method}: {count}, {timing['fov_points']}")
                n = annotation(annos[key(cond, method)], stem)
                rows.append(dict(frame=stem, position=position, source="pilot" if historic else "new", condition=cond,
                                 method=method, raw=len(clean), observed=len(incoming), retained=len(keep),
                                 restored=len(gen), fov=count, boxes=n, input_sha256=packed_digest(output)))
    return dict(frame=stem, position=position, raw_label_classes=dict(gt), checked=rows)


def spot_scoring(scores, train, ids, detections):
    gt = {}
    for i in SPOTS:
        stem = ids[i]
        lines = (train / "label_2" / (stem + ".txt")).read_text().splitlines()
        gt[stem] = [line.split() for line in lines]
    target_states, counts = set(), Counter()
    for r in records(scores / "gt_outcomes.csv"):
        stem = r["frame"]
        if stem not in gt:
            continue
        cond, method, cat = r["condition"], r["method"], r["category"]
        index, hit = int(r["gt_index"]), int(r["hit"])
        check(0 <= index < len(gt[stem]) and hit in (0, 1), "spot GT outcome")
        item = gt[stem][index]
        check(item[0] == cat and cat in CLASSES and float(item[1]) <= .30 and int(item[2]) <= 1
              and float(item[7])-float(item[5]) > 25, "spot moderate GT eligibility")
        check(abs(float(item[13])-float(r["camera_z_m"])) < .0001, "spot target depth differs")
        k = stem, cond, method, index
        check(k not in target_states, "duplicate GT association")
        target_states.add(k)
        counts[stem, cond, method, cat, hit] += 1
        if hit:
            check(cat in detections[stem,cond,method]["name"], "matched GT has no class prediction")
    tested = 0
    for r in records(scores / "frame_counts.csv"):
        stem = r["frame"]
        if stem not in gt:
            continue
        cond, method, cat = r["condition"], r["method"], r["category"]
        inds = [int(i) for i in r["fp_detection_indexes"].split()]
        det = detections[stem,cond,method]
        check(len(inds) == len(set(inds)) == int(r["fp"]) and all(
              0 <= i < len(det["name"]) and det["name"][i] == cat and det["score"][i] >= .1 for i in inds),
              "spot false positive identity")
        check(counts[stem,cond,method,cat,1] == int(r["tp"]) and counts[stem,cond,method,cat,0] == int(r["fn"]),
              "spot TP and FN from GT outcomes")
        tested += 1
    check(tested == len(SPOTS)*len(BRANCHES)*3, "spot class ledger")
    return dict(validated_raw_gt_outcomes=len(target_states), spot_frame_branch_class_rows=tested)


def final(base, scores, train):
    target, prior = base / "detection_coverage", base / "r2/run"
    frozen, complete = load(target / "freeze.json"), load(target / "completed.json")
    ids, pilot = frozen["all_ids"], set(frozen["pilot_ids"])
    actual = list(records(target / "fresh_frames.csv"))
    branchset = set(BRANCHES)
    fresh_keys = {(r["frame"], r["condition"], r["method"]) for r in actual}
    check(len(fresh_keys) == len(actual) == 3649*12 and fresh_keys == {(s,c,m) for s in set(ids)-pilot for c,m in BRANCHES},
          "fresh identities or duplicate rows")
    check(all(r["status"] == "ok" and int(r["fov_points"]) >= 0 for r in actual), "failed frame")
    check(complete["failed"] == 0 and complete["new_predictions"] == len(actual) and complete["frames"] == len(ids),
          "completion ledger")
    original = load(scores / "receipt.json")
    sum_boxes = 0
    spot_detections = {}
    for c, m in BRANCHES:
        b = key(c, m)
        path = target / (b + ".pkl")
        check(digest(path) == original["exported_sha256"][b], "scorer input hash " + b)
        items = pkl(path)
        check([x["frame_id"] for x in items] == ids, "full order " + b)
        pilot_items = {x["frame_id"]: x for x in pkl(prior / (b + ".pkl"))}
        for stem, item in zip(ids, items, strict=True):
            sum_boxes += annotation(item, stem)
            if stem in pilot:
                identical(item, pilot_items[stem])
        for i in SPOTS:
            stem = ids[i]
            spot_detections[stem,c,m] = items[i]
            per_frame = pkl(prior / "observations" / stem / "predictions.pkl" if stem in pilot else
                            target / "frames" / stem / "detections.pkl")
            identical(items[i], per_frame[b])
    apkeys, aps = set(), list(records(scores / "ap_r40.csv"))
    native = {(c,m,*k):v for c,m in BRANCHES for k,v in
              upstream_ap(scores / (key(c,m)+"_official.txt")).items()}
    max_ap_delta = 0.
    for r in aps:
        k = (r["condition"],r["method"],r["category"],r["metric"],r["difficulty"])
        check(k not in apkeys and r["set"] == key(*k[:2]) and 0 <= float(r["ap_r40_percent"]) <= 100,
              "invalid or duplicate AP cell")
        difference = abs(float(r["ap_r40_percent"]) - native[k])
        check(difference <= .000050001, f"AP CSV outside native four-decimal rounding at {k}")
        max_ap_delta = max(max_ap_delta, difference)
        apkeys.add(k)
    check(apkeys == {(c,m,cat,metric,diff) for c,m in BRANCHES for cat,metric,diff in
                     product(CLASSES, ("bev","3d"), ("easy","moderate","hard"))}, "AP coverage")
    fc = {(r["frame"], r["condition"], r["method"], r["category"]): (int(r["tp"]),int(r["fp"]),int(r["fn"]))
          for r in records(scores / "frame_counts.csv")}
    check(len(fc) == len(ids)*len(branchset)*len(CLASSES) == original["official_fixed_point_count_comparisons"],
          "fixed-point scores identity count")
    recalculated = 0
    for r in records(scores / "operating_points.csv"):
        c,m,cat = r["condition"], r["method"], r["category"]
        tp,fp,fn = np.sum([fc[s,c,m,cat] for s in ids],axis=0)
        check((int(r["tp"]),int(r["fp"]),int(r["fn"])) == (tp,fp,fn), "confusions")
        check(abs(float(r["precision"])-tp/(tp+fp)) < 1e-12 and abs(float(r["recall"])-tp/(tp+fn)) < 1e-12,
              "fixed point precision or recall")
        recalculated += 1
    check(recalculated == 36, "operating point count")
    return dict(development_scope="Supplement registration followed pilot scores", prediction_count=len(ids)*12,
                new_ids=3649, pilot_ids=120, new_rows=len(actual), reused_bit_exact=120*12,
                number_of_predicted_boxes=sum_boxes, ap_cells_key_range_verified=len(aps),
                native_text_AP_cells_checked=len(native), max_native_AP_rounding_difference_pp=max_ap_delta,
                frame_class_rows=len(fc), precision_recall_recount_groups=recalculated, failures=complete["failed"],
                gt_prediction_spots=spot_scoring(scores,train,ids,spot_detections),
                limits="No independent rerun of GPU inference, recovery algorithm, rotated 3D IoU or AP integration in this audit.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("preflight","spot","final"))
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--training",type=Path,default=Path(os.environ.get("PERCEPTION_STORE", Path(__file__).resolve().parents[1])) / "data/kitti_object_val_v35/training")
    p.add_argument("--position",type=int,choices=SPOTS)
    args=p.parse_args()
    out=args.root/"audit_coverage"
    out.mkdir(exist_ok=True)
    if args.phase=="preflight":
        receipt=preflight(args.root)
        name="preflight"
    elif args.phase=="spot":
        check(args.position is not None,"spot needs position")
        receipt=spot(args.root,args.training,args.position)
        name=f"spot_{args.position:04d}"
    else:
        receipt=final(args.root,args.root/"coverage_scores",args.training)
        receipt["preflight_rechecked"]=preflight(args.root)
        check(all((out/f"spot_{i:04d}.json").is_file() for i in SPOTS), "missing spot receipts")
        receipt["inspected_ledger_branches"]=sum(len(load(out/f"spot_{i:04d}.json")["checked"]) for i in SPOTS)
        name="final"
    receipt.update(audit_utc=datetime.now(timezone.utc).isoformat(),scorer_sha256=digest(Path(__file__)),argv=sys.argv)
    dump(out/(name+".json"),receipt)
    print(name, "PASS", flush=True)


if __name__=="__main__":
    main()
