"""Independent readback of submitted predictions, official poses and frozen job receipts."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from v33_frozen_run import check_protocol, fingerprint, read, verify_pairs


TRUTH = {"strict": [40, 44, 60], "expanded": [40, 44, 48, 49, 60, 72]}
SUBSETS = ("all", "near", "mid", "far")
GROUND = ("single", "raw3", "voxel3", "raw4", "voxel4", "patchworkpp")
NETWORK = [(variant, seed) for variant in ("P0", "P3") for seed in (20261127, 20261128, 20261129)]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def observed_roi(raw, seq, frame, condition, seed, bounds):
    """Replay both paired RNG streams directly from the preregistered definition."""
    rows = np.arange(len(raw))
    xyz = raw[:, :3]
    if condition.startswith("drop"):
        rg = np.random.default_rng(np.random.SeedSequence([seed, int(seq), frame, 0]))
        keep = rg.random(len(xyz)) >= int(condition[4:]) / 100
        xyz, rows = xyz[keep], rows[keep]
    elif condition.startswith("noise"):
        rg = np.random.default_rng(np.random.SeedSequence([seed, int(seq), frame, 1]))
        std = int(condition[5:-2]) / 100
        xyz = (xyz + std * rg.standard_normal(xyz.shape)).astype("<f4")
    elif condition != "clean":
        raise ValueError(condition)
    keep = ((xyz >= bounds[0]) & (xyz <= bounds[1])).all(axis=1)
    return rows[keep], xyz[keep, 0]


def unpack(data, n):
    require(len(data) == (n + 7) // 8, "Packed prediction has incorrect length")
    expanded = np.unpackbits(data, bitorder="little")
    require(not expanded[n:].any(), "Nonzero mask padding")
    return expanded[:n].astype(bool)


def direct_counts(pred, labels, x):
    valid = ~np.isin(labels, [0, 1])
    parts = [np.ones(len(x), dtype=bool), x < 5, (x >= 5) & (x < 20), x >= 20]
    for name, positive in TRUTH.items():
        truth = np.isin(labels, positive)
        for subset, inside in zip(SUBSETS, parts, strict=True):
            scored = valid & inside
            yield (subset, name), dict(
                tp=np.count_nonzero(pred & truth & scored), tn=np.count_nonzero(~pred & ~truth & scored),
                fp=np.count_nonzero(pred & ~truth & scored), fn=np.count_nonzero(~pred & truth & scored),
                ignored=np.count_nonzero(~valid & inside), terrain_n=np.count_nonzero((labels == 72) & inside),
                terrain_tp=np.count_nonzero((labels == 72) & inside & pred),
                sidewalk_n=np.count_nonzero((labels == 48) & inside),
                sidewalk_tp=np.count_nonzero((labels == 48) & inside & pred))


def check_case_table(path, models, first, last, observations, anchors, stats):
    expected = {(frame, method, seed, subset, definition) for frame in range(first, last+1)
                for method, seed in models for subset in SUBSETS for definition in TRUTH}
    with path.open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            frame = int(row["frame"])
            model = row["method"], int(row["train_seed"])
            key = (frame, *model, row["subset"], row["definition"])
            require(key in expected, f"Duplicate or unexpected CSV key in {path}: {key}")
            expected.remove(key)
            stats["csv_metric_rows"] += 1
            qty, digest, zone_counts = observations[frame]
            require(int(row["roi_points"]) == qty, f"CSV point count {path} {key}")
            if "roi_sha256" in row:
                require(row["roi_sha256"] == digest, f"CSV row hash {path} {key}")
            total = sum(int(row[field]) for field in ("tp", "fp", "fn", "tn", "ignored"))
            require(total == zone_counts[row["subset"]], f"Confusion matrix size {path} {key}")
            if frame in anchors:
                values = anchors[frame][(*model, row["subset"], row["definition"])]
                require(all(int(row[field]) == n for field, n in values.items()), f"Raw truth check {path} {key}")
                stats["independently_recomputed_metric_rows"] += 1
            if row["subset"] == "all" and row["definition"] == "expanded":
                stats["prediction_failures_flagged"] += int(row["failed"])
    require(not expected, f"Missing {len(expected)} case rows in {path}")


def check_semantic_case(data, ground, network, seq, bounds, condition, seed, cfg, stats):
    case = f"{seq}_{condition}_{seed}"
    first, last = bounds
    anchors = {frame: {} for frame in {first, (first+last)//2, last}}
    source = data/"sequences"/seq
    observations = {}
    with ZipFile(ground/(case+"_predictions.zip")) as g, np.load(network/case/"predictions.npz") as n:
        for frame in range(first, last+1):
            raw = np.fromfile(source/"velodyne"/f"{frame:06}.bin", dtype="<f4").reshape(-1, 4)
            rows, x = observed_roi(raw, seq, frame, condition, seed, cfg["bounds_m"])
            encoded = np.frombuffer(g.read(f"{frame:06}/rows_delta_i4.bin"), dtype="<i4")
            require(np.array_equal(np.cumsum(encoded), rows), f"Geometry ROI mismatch {case} {frame}")
            bitmask = unpack(n[f"{frame:06}_original_roi"], len(raw))
            require(np.array_equal(np.flatnonzero(bitmask), rows), f"Network ROI mismatch {case} {frame}")
            digest = hashlib.sha256(rows.astype("<i4").tobytes()).hexdigest()
            bins = np.histogram(x, bins=[-np.inf, 5, 20, np.inf])[0]
            observations[frame] = len(rows), digest, dict(zip(SUBSETS, [len(x), *bins], strict=True))
            stats["independent_roi_replays"] += 1
            if frame in anchors:
                labels = np.fromfile(source/"labels"/f"{frame:06}.label", dtype="<u4")[rows] & 65535
                for method, model_seed in [(m, 0) for m in GROUND]+NETWORK:
                    bits = (np.frombuffer(g.read(f"{frame:06}/{method}.bits"), dtype=np.uint8)
                            if model_seed == 0 else n[f"{frame:06}_{method}_{model_seed}"])
                    pred = unpack(bits, len(rows))
                    for key, values in direct_counts(pred, labels, x):
                        anchors[frame][(method, model_seed, *key)] = values
                    stats["independently_recomputed_predictions"] += 1
    check_case_table(ground/(case+".csv"), [(m,0) for m in GROUND], first,last,observations,anchors,stats)
    check_case_table(network/case/"per_frame.csv", NETWORK, first,last,observations,anchors,stats)
    require(read(network/case/"complete.json")["frames"] == last-first+1, f"Network receipt {case}")


def poses4(rows):
    matrices = np.broadcast_to(np.eye(4), (len(rows), 4, 4)).copy()
    matrices[:, :3, :] = np.asarray(rows).reshape(-1, 3, 4)
    return matrices


def rigid_inverse(t):
    r = t[:, :3, :3].transpose(0, 2, 1)
    result = np.broadcast_to(np.eye(4), t.shape).copy()
    result[:, :3, :3] = r
    result[:, :3, 3:] = -(r @ t[:, :3, 3:])
    return result


def reference_track(data, seq, indices):
    camera = poses4(np.loadtxt(data/"poses"/f"{seq}.txt")[indices])
    lines = (data/"sequences"/seq/"calib.txt").read_text().splitlines()
    cal = next(line.split(":", 1)[1] for line in lines if line.startswith("Tr:"))
    extr = poses4([np.fromstring(cal, sep=" ")])
    result = rigid_inverse(extr) @ rigid_inverse(camera[:1]) @ camera @ extr
    result[0] = np.eye(4)
    return result


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


def track_metrics(poses, ref):
    a, b = poses[:, :3, 3], ref[:, :3, 3]
    err = a-b
    u,s,vh = np.linalg.svd((b-b.mean(0)).T @ (a-a.mean(0)))
    if s[1] <= 3*np.finfo(float).eps*s[0]:
        raise ValueError("Unobservable rigid alignment")
    d = np.diag([1.0, 1.0, np.sign(np.linalg.det(u@vh))])
    aligned=(a-a.mean(0)) @ (u@d@vh).T + b.mean(0)
    values = dict(z_rmse_m=rms(err[:, 2]), ate_first_rmse_m=rms(np.linalg.norm(err, axis=1)),
                  ate_se3_rmse_m=rms(np.linalg.norm(aligned-b, axis=1)))
    for gap in (1,5,10):
        est_link = rigid_inverse(poses[:-gap]) @ poses[gap:]
        ref_link = rigid_inverse(ref[:-gap]) @ ref[gap:]
        ang = ref_link[:, :3, :3].transpose(0,2,1) @ est_link[:, :3, :3]
        skew = (ang-ang.transpose(0,2,1)) / 2
        sines = np.sqrt((skew*skew).sum(axis=(1,2))/2)
        cosines = (np.trace(ang,axis1=1,axis2=2) - 1)/2
        values[f"rpe{gap}_rotation_deg_rmse"] = rms(np.rad2deg(np.arctan2(sines,cosines)))
        values[f"rpe{gap}_translation_m_rmse"] = rms(np.linalg.norm(est_link[:, :3, 3]-ref_link[:, :3, 3],axis=1))
    return values


def check_odometry(path, data, seq, bounds, stats):
    ids = np.arange(bounds[0],bounds[1]+1)
    ref = reference_track(data, seq, ids)
    for method in ("I0","I1","I2","I3","I4","I5"):
        dest = path/method
        with (dest/"metrics.csv").open(encoding="utf8", newline="") as f:
            r, = csv.DictReader(f)
        with np.load(dest/"track.npz") as t:
            require(np.array_equal(t["frame_ids"],ids), f"Odometry timeline {seq}/{method}")
            track, segments = t["poses"], t["segments"]
        links = (segments[1:]>=0) & (segments[1:]==segments[:-1])
        require(int(r["usable_links"])==links.sum(), f"Odometry usable links {seq}/{method}")
        require(np.isfinite(track[segments>=0]).all(), f"Nonfinite valid poses {seq}/{method}")
        stats["odometry_tracks"] += 1
        stats["recorded_unusable_links"] += int((~links).sum())
        if links.all():
            values = track_metrics(rigid_inverse(track[:1]) @ track, ref)
            for key,x in values.items():
                require(np.isclose(float(r[key]),x,rtol=1e-6,atol=2e-5), f"Pose metric {seq}/{method}/{key}: {x}, {r[key]}")
                stats["independently_recomputed_odometry_metrics"] += 1
        else:
            require(not r["ate_first_rmse_m"] and not r["ate_se3_rmse_m"], "Interrupted trajectory scored as complete")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root",required=True,type=Path)
    parser.add_argument("--data",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    audit_root=args.run_root/"independent_eval"
    check_protocol(args.run_root)
    manifest=audit_root/"method_freeze.json"
    require(fingerprint(manifest)==(audit_root/"method_freeze.sha256").read_text().strip(),"Invalid method manifest")
    frozen=read(manifest)
    verify_pairs(frozen["artifact_sha256"])
    jobs={}
    dates={}
    for job in frozen["spec"]["jobs"]:
        latest=sorted((audit_root/job["name"]).glob("attempt_*/result.json"))[-1]
        info=read(latest)
        require(info["returncode"]==0 and info["stdout_sha256"]==fingerprint(latest.parent/"stdout_stderr.log"), "Failed job or changed log")
        argv=info["argv"]
        flag=next(flag for flag in ("--out","--output-dir","--output") if flag in argv)
        jobs[job["name"]]=Path(argv[argv.index(flag)+1])
        dates[job["name"]]={"start":info["start_utc"],"end":info["end_utc"],"wall_seconds":info["wall_seconds"]}
    repo=Path(__file__).resolve().parents[1]
    cfg=read(repo/"configs/v33_evaluation.json")
    scope=read(repo/"configs/v33_data_scope.json")["sequences"]
    stats=Counter()
    for seq,rec in scope.items():
        for condition in cfg["conditions"]:
            for seed in [0] if condition=="clean" else cfg["perturbation_seeds"]:
                check_semantic_case(args.data,jobs["ground"],jobs["network"],seq,rec["scans"],condition,seed,cfg,stats)
                print("Checked",seq,condition,seed,flush=True)
        check_odometry(jobs["odom_"+seq],args.data,seq,rec["scans"],stats)
    result={"status":"INDEPENDENT_READBACK_PASSED","method_sha256":fingerprint(manifest),
            "coverage":dict(stats),"job_intervals_utc":dates,
            "scope":"Reconstructed each observed ROI from source scans, checked every CSV key/denominator, independently recomputed masks vs labels for three frames per sequence/condition/seed and rigid trajectory metrics for every complete trajectory. Data acquisition and evaluation operator differs from model developers. User acceptance is separate."}
    with args.output.open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2)


if __name__=="__main__":
    main()
