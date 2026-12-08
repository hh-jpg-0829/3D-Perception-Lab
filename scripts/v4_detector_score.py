"""Re-score each completed frozen branch with V3.5's exact OpenPCDet R40 implementation."""
import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import pickle
import tempfile

from v35_ap_score import CLASSES, configure, score, sha, write_csv


P40 = Path(os.environ.get("PERCEPTION_STORE", Path(__file__).resolve().parents[1]))
TRAIN = P40/"data/kitti_object_val_v35/training"
SOURCE = Path(os.environ.get("OPENPCDET_ROOT", Path(__file__).resolve().parents[1] / "external/OpenPCDet")) / "pcdet/datasets/kitti/kitti_object_eval_python"
WHEELS = P40/"outputs/v35_20261129/ap_environment/wheels"


def operating_matches(overlaps, ignores_gt, ignores_dt, scores, overlap_min, threshold):
    """Return GT outcomes and FP indexes, checked against OpenPCDet for every class/frame.

    Same 3D fixed-threshold assignment order as compute_statistics_jit(compute_fp=True).
    -1 denotes ignored GT; 0 is missed; 1 is matched. Strict IoU comparison follows KITTI.
    """
    import numpy as np
    used = np.zeros(len(scores), dtype=bool)
    outcome = np.full(len(ignores_gt), -1, dtype=np.int8)
    for i, flag in enumerate(ignores_gt):
        if flag < 0:
            continue
        eligible = (~used) & (scores >= threshold) & (overlaps[:, i] > overlap_min)
        candidates = np.flatnonzero(eligible & (ignores_dt == 0))
        ignored = np.flatnonzero(eligible & (ignores_dt == 1))
        if candidates.size:
            j = candidates[np.argmax(overlaps[candidates, i])]
            used[j] = True
            if flag == 0:
                outcome[i] = 1
        elif ignored.size:
            used[ignored[0]] = True
        elif flag == 0:
            outcome[i] = 0
    fps = np.flatnonzero(~used & (ignores_dt == 0) & (scores >= threshold))
    return outcome, fps


def support_counts(stem, gt):
    import numpy as np
    calib = {}
    for line in (TRAIN/"calib"/(stem+".txt")).read_text().splitlines():
        k, _, v = line.partition(":")
        if k in ("Tr_velo_to_cam", "R0_rect"):
            calib[k] = np.fromstring(v, sep=" ")
    scan = np.fromfile(TRAIN/"velodyne"/(stem+".bin"), dtype="<f4").reshape(-1, 4)
    tr = calib["Tr_velo_to_cam"].reshape(3, 4)
    rect = (scan[:, :3] @ tr[:,:3].T + tr[:,3]) @ calib["R0_rect"].reshape(3, 3).T
    counts = []
    for name, center, dims, ry in zip(gt["name"], gt["location"], gt["dimensions"], gt["rotation_y"]):
        if name not in CLASSES:
            counts.append(-1)
            continue
        length, height, width = dims
        dx, dy, dz = (rect - center).T
        local_x = np.cos(ry)*dx - np.sin(ry)*dz
        local_z = np.sin(ry)*dx + np.cos(ry)*dz
        counts.append(int(np.count_nonzero((abs(local_x)<=length/2) & (abs(local_z)<=width/2)
                                            & (dy>=-height) & (dy<=0))))
    return counts


def rate(num, den):
    return num/den if den else None


def run(run_dir, out):
    with tempfile.TemporaryDirectory(prefix="v4-ap-") as wheels:
        evaluator, env = configure(WHEELS, SOURCE, Path(wheels))
        import numpy as np
        from kitti_object_eval_python.kitti_common import get_label_anno
        frozen = json.loads((run_dir/"freeze.json").read_bytes())
        if sha(run_dir/"manifest.csv") != frozen["manifest_sha256"]:
            raise ValueError("Input manifest changed")
        project = Path(__file__).resolve().parents[1]
        for path, digest in frozen["code"].items():
            src = Path(path)
            snapshot = run_dir/"source"/src.relative_to(project)
            if sha(snapshot) != digest or (src.name in ("v4_detector_score.py","v35_ap_score.py") and sha(src)!=digest):
                raise ValueError(f"Frozen inference or scoring code changed: {path}")
        protocol = frozen["cfg"]
        ids = frozen["all_ids"]
        manifests = list(csv.DictReader((run_dir/"manifest.csv").open()))
        if [row["frame"] for row in manifests] != ids:
            raise ValueError("Invalid frame order")
        out.mkdir(exist_ok=False, parents=True)
        gt, density = [], []
        for stem, row in zip(ids, manifests):
            txt = TRAIN/"label_2"/(stem+".txt")
            if sha(txt) != row["label_2_sha256"]:
                raise ValueError(f"Ground truth changed: {stem}")
            gt.append(get_label_anno(txt))
            density.append(support_counts(stem, gt[-1]))
        ap_rows, frame_rows, target_rows, pr_rows, slices = [], [], [], [], []
        branches = [(cond, method) for cond in protocol["conditions"]
                    for method in (protocol["clean_methods"] if cond == "clean" else protocol["methods"])]
        files = {}
        for cond, method in branches:
            key = cond + "_" + method
            pkl = run_dir/(key+".pkl")
            if not pkl.is_file():
                raise ValueError(f"Incomplete predictions, aggregate comparison withheld: {key}")
            files[key] = sha(pkl)
            with pkl.open("rb") as f:
                dt = pickle.load(f)
            if [a["frame_id"] for a in dt] != ids:
                raise ValueError(f"Detection frame mismatch: {key}")
            ap_rows.extend(dict(condition=cond, method=method, **row) for row in score(evaluator, gt, dt, out, key))
            overlaps = evaluator.calculate_iou_partly(dt, gt, 2)[0]
            for ci, cls in enumerate(CLASSES):
                gt_data, dt_data, igg, igd, dcs, _, _ = evaluator._prepare_data(gt, dt, ci, 1)
                counters = defaultdict(lambda: [0,0])
                total = np.zeros(3, dtype=int)
                threshold = protocol["operating_point"]["score"]
                min_overlap = protocol["operating_point"]["iou_3d"][cls]
                for i, stem in enumerate(ids):
                    states, fp = operating_matches(overlaps[i], igg[i], igd[i], dt[i]["score"],
                                                   min_overlap, threshold)
                    own = np.array([(states==1).sum(), len(fp), (states==0).sum()])
                    official = evaluator.compute_statistics_jit(overlaps[i], gt_data[i], dt_data[i], igg[i], igd[i],
                                    dcs[i], 2, min_overlap, threshold, True, False)[:3]
                    if not np.array_equal(own, official):
                        raise AssertionError((key, stem, cls, own, official))
                    total += own
                    frame_rows.append(dict(frame=stem, condition=cond, method=method, category=cls,
                                           tp=own[0], fp=own[1], fn=own[2], fp_detection_indexes=" ".join(map(str, fp))))
                    for j in np.flatnonzero(states >= 0):
                        z = float(gt[i]["location"][j,2])
                        n = density[i][j]
                        hit = int(states[j])
                        target_rows.append(dict(frame=stem, condition=cond, method=method, gt_index=j,
                            category=cls, hit=hit, camera_z_m=z, clean_inbox_points=n))
                        for group in ("far" if z >= protocol["far_camera_z_m"] else "near",
                                    "sparse" if n <= protocol["sparse_clean_inbox_points_max"] else "dense"):
                            counters[group][0] += hit
                            counters[group][1] += 1
                tp, fp, fn = map(int, total)
                pr_rows.append(dict(condition=cond, method=method, category=cls, tp=tp, fp=fp, fn=fn,
                    precision=rate(tp,tp+fp), recall=rate(tp,tp+fn), miss_rate=rate(fn,tp+fn),
                    false_discovery_rate=rate(fp,tp+fp), fp_per_frame=fp/len(ids)))
                for group in ("near","far","dense","sparse"):
                    hits, denom = counters[group]
                    slices.append(dict(condition=cond, method=method, category=cls, group=group,
                                       hit=hits, denominator=denom, recall=rate(hits,denom)))
            print("scored", key, len(ids), flush=True)
        for name, rows in (("ap_r40",ap_rows),("frame_counts",frame_rows),("gt_outcomes",target_rows),
                           ("operating_points",pr_rows),("strata",slices)):
            write_csv(out/(name+".csv"), rows)
        (out/"receipt.json").write_text(json.dumps(dict(native=env, exported_sha256=files, frames=len(ids),
              official_fixed_point_count_comparisons=len(frame_rows)), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.run, args.out)
