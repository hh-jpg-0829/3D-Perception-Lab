"""Score archived V4 predictions with corrected float64 overlaps and frozen KITTI R40.

Run under the existing WSL OpenPCDet environment. Use --archive for all 17 validation
branches or --run for predictions exported by the V4 smoke/inference CLI.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import csv
import json
from multiprocessing import get_context
from pathlib import Path
import pickle
import sys
import tempfile
from time import perf_counter
from unittest.mock import patch

from v35_ap_score import CLASSES, DIFFICULTIES, configure, sha, write_csv
from v4_detector_score import SOURCE, TRAIN, WHEELS, rate, support_counts


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def read_json(path):
    return json.loads(path.read_bytes())


def overlaps_for_frame(det, gt):
    """Keep original row indices, including zero-overlap DontCare sentinel columns."""
    import numpy as np
    from perception_lab.evaluation.rotated_iou import kitti_box_overlaps

    def boxes(anno):
        return np.column_stack((anno["location"], anno["dimensions"], anno["rotation_y"])).astype(np.float64)

    db, gb = boxes(det), boxes(gt)
    valid = gt["name"] != "DontCare"
    bv, iou = kitti_box_overlaps(db, gb[valid])
    bev = np.zeros((len(db), len(gb)))
    spatial = np.zeros_like(bev)
    bev[:, valid], spatial[:, valid] = bv, iou
    return bev, spatial


def packed_parts(matrices, sizes):
    """Only same-frame blocks enter KITTI's fused statistics kernel."""
    import numpy as np
    nd = np.array([m.shape[0] for m in matrices])
    ng = np.array([m.shape[1] for m in matrices])
    if sum(sizes) != len(matrices):
        raise ValueError("Incomplete frame blocks")
    chunks = []
    i = 0
    for count in sizes:
        block = np.zeros((sum(nd[i:i+count]), sum(ng[i:i+count])))
        row = col = 0
        for m in matrices[i:i+count]:
            n, k = m.shape
            block[row:row+n, col:col+k] = m
            row += n
            col += k
        chunks.append(block)
        i += count
    return matrices, chunks, nd, ng


def moderate_assign(overlap, ig, idet, scores, limit, threshold):
    """KITTI fixed-score assignment with identities for GT and unmatched predictions."""
    import numpy as np
    used = np.zeros(len(scores), dtype=bool)
    matches = np.full(len(ig), -2, dtype=int)  # -2 ignored, -1 missed, >=0 matched DT row
    for i, flag in enumerate(ig):
        if flag < 0:
            continue
        eligible = ~used & (scores >= threshold) & (overlap[:, i] > limit)
        good = np.flatnonzero(eligible & (idet == 0))
        ignored = np.flatnonzero(eligible & (idet == 1))
        if good.size:
            j = good[overlap[good, i].argmax()]
            used[j] = True
            if flag == 0:
                matches[i] = j
        elif ignored.size:
            used[ignored[0]] = True
        elif flag == 0:
            matches[i] = -1
    return matches, np.flatnonzero(~used & (idet == 0) & (scores >= threshold))


def exported_jobs(run, history):
    frozen = read_json(run/"freeze.json")
    manifest = list(read_csv(run/"manifest.csv"))
    ids = frozen["all_ids"]
    if (sha(run/"manifest.csv") != frozen["manifest_sha256"] or
            [r["frame"] for r in manifest] != ids or len(set(ids)) != len(ids)):
        raise ValueError("Changed manifest or invalid frame IDs")
    cfg = frozen["cfg"]
    jobs = []
    hashes = read_json(history/"receipt.json")["exported_sha256"] if history else {}
    for condition in cfg["conditions"]:
        methods = cfg["clean_methods"] if condition == "clean" else cfg["methods"]
        for method in methods:
            key = f"{condition}_{method}"
            path = run/(key+".pkl")
            digest = sha(path)
            if history and digest != hashes[key]:
                raise ValueError(f"Prediction changed: {path}")
            jobs.append((condition, method, path, digest))
    return manifest, cfg, jobs


def ground_and_support(training, manifest, historic_dirs):
    import numpy as np
    from kitti_object_eval_python.kitti_common import get_label_anno
    import v4_detector_score

    known = {}
    for history in historic_dirs:
        # Frame support counts depend only on the clean measurement and GT.
        for r in read_csv(history/"gt_outcomes.csv"):
            k = (r["frame"], int(r["gt_index"]))
            value = int(r["clean_inbox_points"])
            if k in known and known[k] != value:
                raise ValueError(f"Inconsistent frozen support for {k}")
            known[k] = value
    gt, density = [], []
    with patch.object(v4_detector_score, "TRAIN", training):
        for r in manifest:
            stem = r["frame"]
            path = training/"label_2"/(stem+".txt")
            if sha(path) != r["label_2_sha256"]:
                raise ValueError(f"Changed GT {stem}")
            anno = get_label_anno(path)
            # Include every eligible Moderate GT, even if previously matched by an ignored DT.
            eligible = (np.isin(anno["name"], CLASSES) & (anno["occluded"] <= 1) &
                        (anno["truncated"] <= .30) & (anno["bbox"][:,3]-anno["bbox"][:,1] > 25))
            if any((stem,int(j)) not in known for j in np.flatnonzero(eligible)):
                for field, ext in (("calib", ".txt"), ("velodyne", ".bin")):
                    if sha(training/field/(stem+ext)) != r[field+"_sha256"]:
                        raise ValueError(f"Changed {field} {stem}")
                counts = support_counts(stem, anno)
            else:
                counts = [known.get((stem,j), -1) for j in range(len(eligible))]
            gt.append(anno)
            density.append(counts)
    return gt, density


def init_worker(gt, ids, density, cfg):
    global GROUND, IDS, DENSITY, CFG
    GROUND, IDS, DENSITY, CFG = gt, ids, density, cfg


def score_branch(job):
    import numpy as np
    from kitti_object_eval_python import eval as ev

    condition, method, path, digest, target = job
    target.mkdir()
    start = perf_counter()
    if sha(path) != digest:
        raise ValueError(f"Prediction changed after planning: {path}")
    with path.open("rb") as f:
        dt = pickle.load(f)  # trusted local detector export checked against frozen receipt
    if [str(d["frame_id"]) for d in dt] != IDS:
        raise ValueError(f"Missing/reordered prediction IDs: {path}")
    arrays = list(zip(*(overlaps_for_frame(d,g) for d,g in zip(dt, GROUND, strict=True))))
    geometry_s = perf_counter()-start
    pars = CFG["operating_point"]
    ci_list = list(range(len(CLASSES)))
    hard = list(range(len(DIFFICULTIES)))
    limits = [pars["iou_3d"][c] for c in CLASSES]
    min_overlaps = np.tile(limits, (1, 3, 1))
    aps, ops, strata, frames, targets = [], [], [], [], []
    for m, metric in ((1,"bev"), (2,"3d")):
        mats = list(arrays[m-1])
        parts = max(1, len(IDS)//12)
        blocks = packed_parts(mats, ev.get_split_parts(len(IDS), parts))
        with patch.object(ev, "calculate_iou_partly", return_value=blocks):
            pr = ev.eval_class(GROUND, dt, ci_list, hard, m, min_overlaps, num_parts=parts)
        ap = ev.get_mAP_R40(pr["precision"])
        for ci, cls in enumerate(CLASSES):
            for di, level in enumerate(DIFFICULTIES):
                aps.append(dict(category=cls, metric=metric, difficulty=level,
                                ap_r40_percent=float(ap[ci,di,0])))
    for ci, cls in enumerate(CLASSES):
        g, d, ig, idt, dc, _, _ = ev._prepare_data(GROUND, dt, ci, 1)
        slices = defaultdict(lambda: [0,0])
        tp = fp = fn = 0
        for i, stem in enumerate(IDS):
            a, b = GROUND[i], dt[i]
            mat = arrays[1][i]
            assignment, false_idx = moderate_assign(mat, ig[i], idt[i], b["score"], limits[ci], pars["score"])
            counts = (int((assignment >= 0).sum()), len(false_idx), int((assignment == -1).sum()))
            canonical = ev.compute_statistics_jit(mat, g[i], d[i], ig[i], idt[i], dc[i],
                                       2, limits[ci], pars["score"], True, False)[:3]
            if counts != canonical:
                raise AssertionError((stem, cls, counts, canonical))
            tp += counts[0]
            fp += counts[1]
            fn += counts[2]
            frames.append(dict(frame=stem, category=cls, tp=counts[0], fp=counts[1], fn=counts[2],
                               fp_detection_indexes=" ".join(map(str,false_idx))))
            for j in np.flatnonzero(ig[i] == 0):
                k = int(assignment[j])
                z = float(a["location"][j,2])
                n = DENSITY[i][j]
                if n < 0:
                    raise ValueError(f"Missing GT support: {stem}/{j}")
                length_error = angular_error = None
                if k >= 0:
                    length_error = float(np.linalg.norm(b["location"][k] - a["location"][j]))
                    angle = float(b["rotation_y"][k] - a["rotation_y"][j])
                    angular_error = abs(np.degrees(np.arctan2(np.sin(angle),np.cos(angle))))
                targets.append(dict(frame=stem, category=cls, gt_index=j, match=k, camera_z_m=z,
                                    clean_inbox_points=n, match_iou=mat[k,j] if k>=0 else None,
                                    bottom_center_error_m=length_error, yaw_error_deg=angular_error))
                if k == -2:
                    continue
                far, sparse = z >= CFG["far_camera_z_m"], n <= CFG["sparse_clean_inbox_points_max"]
                for group in ("far" if far else "near","sparse" if sparse else "dense",
                              "far_sparse" if far and sparse else "other"):
                    slices[group][0] += int(k >= 0)
                    slices[group][1] += 1
        for group in ("near","far","dense","sparse","far_sparse","other"):
            hits, den = slices[group]
            strata.append(dict(category=cls, group=group, hit=hits, denominator=den, recall=rate(hits,den)))
        ops.append(dict(category=cls, tp=tp, fp=fp, fn=fn, precision=rate(tp,tp+fp), recall=rate(tp,tp+fn),
                        miss_rate=rate(fn,tp+fn), fp_per_frame=fp/len(IDS), false_discovery_rate=rate(fp,tp+fp)))
    for name, rows in (("ap_r40",aps),("operating_points",ops),("strata",strata),("frame_counts",frames),
                       ("gt_matches",targets)):
        if rows:
            write_csv(target/(name+".csv"), [dict(condition=condition,method=method,**r) for r in rows])
    timing = dict(condition=condition, method=method, prediction_sha256=digest, frames=len(IDS),
                  geometry_and_load_s=geometry_s, branch_s=perf_counter()-start)
    print(f"{condition}/{method} {timing['branch_s']:.2f} s", flush=True)
    return timing


def summarize(out, source_dirs, historic_dirs):
    import numpy as np
    for name in ("ap_r40","operating_points","strata","frame_counts","gt_matches"):
        with (out/(name+".csv")).open("x",encoding="utf-8",newline="") as f:
            writer = None
            for src in source_dirs:
                file = src/(name+".csv")
                if not file.exists():
                    continue
                for row in read_csv(file):
                    if writer is None:
                        writer = csv.DictWriter(f,row)
                        writer.writeheader()
                    writer.writerow(row)
    if historic_dirs:
        keys = ("condition","method","category","metric","difficulty")
        old = {tuple(r[k] for k in keys):float(r["ap_r40_percent"]) for src in historic_dirs
               for r in read_csv(src/"ap_r40.csv")}
        differences = []
        for row in read_csv(out/"ap_r40.csv"):
            prev = old.pop(tuple(row[k] for k in keys))
            differences.append(dict(**row, legacy_ap=prev, delta_pp=float(row["ap_r40_percent"])-prev))
        if old:
            raise ValueError("Missing historic AP cells")
        write_csv(out/"ap_changes.csv",differences)
    # Every eligible GT is included, including ignored pairings. Center/yaw/IoU
    # deltas are evaluated ONLY on objects matched in both input treatments.
    def load_matches(src):
        p = src/"gt_matches.csv"
        return {(r["frame"],r["category"],r["gt_index"]):r for r in read_csv(p)} if p.exists() else {}
    rows = []
    for src in source_dirs:
        candidate = load_matches(src)
        if not candidate:
            continue
        first = next(iter(candidate.values()))
        cond, method = first["condition"], first["method"]
        if method == "no_processing":
            continue
        ref_src = src.parent/(cond+"_no_processing")
        if not ref_src.exists():
            continue
        reference = load_matches(ref_src)
        if reference.keys() != candidate.keys():
            raise ValueError("Different GT identities for a paired comparison")
        states = defaultdict(Counter)
        differences = defaultdict(list)
        for key, a in reference.items():
            b = candidate[key]
            cls = a["category"]
            i, j = int(a["match"]), int(b["match"])
            if i == -2 or j == -2:
                states[cls]["ignored_either"] += 1
                continue
            outcome = ("hit" if i >= 0 else "miss")+"_"+("hit" if j >= 0 else "miss")
            states[cls][outcome] += 1
            if min(i,j) >= 0:
                differences[cls].append([float(b[k])-float(a[k]) for k in
                                         ("match_iou","bottom_center_error_m","yaw_error_deg")])
        for cls in CLASSES:
            metrics = np.mean(differences[cls],axis=0) if differences[cls] else [None]*3
            rows.append(dict(condition=cond, method=method, category=cls,
                             **{k:states[cls][k] for k in ("hit_hit","hit_miss","miss_hit","miss_miss","ignored_either")},
                             mean_delta_iou=metrics[0], mean_delta_bottom_center_error_m=metrics[1],
                             mean_delta_yaw_error_deg=metrics[2]))
    if rows:
        write_csv(out/"paired_targets.csv",rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--archive",type=Path)
    group.add_argument("--run",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--training",type=Path,default=TRAIN)
    parser.add_argument("--wheels",type=Path,default=WHEELS)
    parser.add_argument("--source",type=Path,default=SOURCE)
    parser.add_argument("--jobs",type=int,choices=range(1,9),default=1)
    args = parser.parse_args()
    start = perf_counter()
    if args.archive:
        batches = [(args.archive/"r2/full_run",args.archive/"r2/full_scores"),
                   (args.archive/"detection_coverage",args.archive/"coverage_scores")]
    else:
        batches = [(args.run,None)]
    plan = [exported_jobs(r,h) for r,h in batches]
    manifest, cfg, _ = plan[0]
    ids = [r["frame"] for r in manifest]
    jobs = [job for m,c,b in plan for job in b]
    if any(m != manifest or any(c[k]!=cfg[k] for k in
            ("operating_point","far_camera_z_m","sparse_clean_inbox_points_max","score_threshold")) for m,c,b in plan):
        raise ValueError("Protocol or data mismatch between batches")
    if args.archive and (len(jobs)!=17 or len(ids)!=3769 or len(set(j[:2] for j in jobs))!=17):
        raise ValueError("Expected 17 frozen branches and 3769 unique frames")
    out = args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    dirs = [out/(c+"_"+m) for c,m,_,_ in jobs]
    history = [h for _,h in batches if h]
    with ExitStack() as stack:
        temp = stack.enter_context(tempfile.TemporaryDirectory(prefix="v4-final-r40-"))
        _, env = configure(args.wheels,args.source,Path(temp))
        gt, density = ground_and_support(args.training,manifest,history)
        work = [(*j,d) for j,d in zip(jobs,dirs,strict=True)]
        if args.jobs > 1:
            pool = stack.enter_context(ProcessPoolExecutor(args.jobs,mp_context=get_context("spawn"),
                                       initializer=init_worker,initargs=(gt,ids,density,cfg)))
            results = list(pool.map(score_branch,work))
        else:
            init_worker(gt,ids,density,cfg)
            results = list(map(score_branch,work))
        summarize(out,dirs,history)
    write_csv(out/"score_times.csv",results)
    record = dict(frames=len(ids), frame_branches=len(ids)*len(jobs), ap_cells=len(jobs)*18,
                  branch_fixed_point_frame_checks=len(jobs)*len(ids)*3, native_matcher=env,
                  inputs=[dict(run=str(r),historical_scores=str(h) if h else None,
                          manifest_sha256=sha(r/"manifest.csv"),freeze_sha256=sha(r/"freeze.json")) for r,h in batches],
                  operating_point=cfg["operating_point"], parallel_workers=args.jobs, argv=sys.argv,
                  overlap_sha256=sha(Path(__file__).resolve().parents[1]/"src/perception_lab/evaluation/rotated_iou.py"),
                  script_sha256=sha(Path(__file__)), end_to_end_scoring_s=perf_counter()-start)
    (out/"receipt.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
    print(f"{len(ids)} frames; {record['ap_cells']} AP cells; {record['end_to_end_scoring_s']:.1f} s",flush=True)


if __name__ == "__main__":
    main()
