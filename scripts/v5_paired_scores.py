"""Post-inference, label-isolated official and sector scores for V5 paired runs.

Pilot metrics use the official algorithm on 30 preselected complete scenes.
Full metrics use the unmodified 150-scene val split. A pilot control receipt
certifies mechanical checks only and imposes no condition on score improvements.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from unittest.mock import patch
import uuid

import numpy as np

if __package__:
    from . import v5_paired_detector as det, v5_pilot_manifest as pilot, v5_score_fullval as base, v5_score_sector as sector
else:
    import v5_paired_detector as det, v5_pilot_manifest as pilot, v5_score_fullval as base, v5_score_sector as sector

sha = det.frozen.sha256
load = det.full.read_json
PILOT_CUSTOM = "v5_motion_pilot"
PILOT_EVIDENCE = ("front_alignment.csv", "radar_frame_counts.csv", "pilot_ranking.csv")
META_RECEIPT = "v1.0-trainval_meta.csv"
EVAL_TABLES = frozenset(det.full.TABLES) | {"attribute", "category", "instance", "log", "map",
                                            "sample_annotation", "visibility"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verify_pilot_evidence(directory, manifest):
    actual = {name: sha(directory / name) for name in PILOT_EVIDENCE}
    require(manifest.get("evidence_sha256") == actual, "Frozen pilot evidence SHA-256 mismatch")
    return actual


def verify_scoring_metadata(dataroot, receipt, expected_receipt_sha256):
    """Validate official annotations and raster maps only in the scoring process."""
    receipt_digest = sha(receipt)
    require(receipt_digest == expected_receipt_sha256, "Scoring metadata receipt differs from frozen Clean")
    root = dataroot.resolve(strict=True)
    tables = {f"{det.frozen.VERSION}/{name}.json" for name in EVAL_TABLES}
    files = {}
    for row in rows(receipt):
        name = row["relative_filename"]
        require(name in tables or re.fullmatch(r"maps/[0-9a-f]{32}\.png", name), "Unexpected scoring metadata path")
        require(name not in files and row["status"] == "WRITTEN", "Duplicate or incomplete scoring metadata")
        path = (root / name).resolve(strict=True)
        size = int(row["bytes"])
        require(path.is_relative_to(root) and path.is_file() and size > 0 and path.stat().st_size == size,
                f"Invalid official scoring file or byte count: {name}")
        digest = sha(path)
        require(digest == row["sha256"].lower(), f"Scoring metadata content differs: {name}")
        files[name] = digest
    require(tables <= files.keys() and len(files) == len(tables) + 4,
            "Official scoring receipt must cover 13 tables and four maps")
    records = load(root / det.frozen.VERSION / "map.json")
    require(len(records) == 4 and {r["filename"] for r in records} == files.keys() - tables,
            "Official map table and four materialized raster paths differ")
    return dict(metadata_receipt_sha256=receipt_digest, files=files)


def lineage_check(frame, lin, arms, raw_point_count=None):
    a = frame["paired"]
    keys, times = a["physical_scan_tokens"], a["real_scan_dt_seconds"]
    slots, removed = a["reader_history"], a["removed_by_reader_slot"]
    counts = a["counts"]
    require(1 <= len(keys) <= 10 and len(set(keys)) == len(keys) == len(times)
            and times[0] == 0 and all(math.isfinite(t) for t in times)
            and all(p < q for p, q in zip(times, times[1:])), "Invalid distinct sweep timeline")
    require(Counter(slots) == Counter(keys[1:]+[keys[-1]]*(10-len(keys)))
            and slots == [s["sample_data_token"] for s in frame["reader_sweeps"]]
            and len(removed) == a["total_reader_slots"] == 10 and a["padded_slots"] == 10-len(keys),
            "Official history order/padding mismatch")
    require(a["shuffle_seed"] == frame["seed"], "Unexpected velocity shuffle seed")
    require(all(type(n) is int and n >= 0 for n in removed)
            and all(n == 0 for k, n in zip([keys[0], *slots], removed) if keys.index(k) >= 5)
            and counts["Dropout"] == counts["Clean"]-sum(removed), "Dropout count or scan rank mismatch")
    require(frame["official_stack_sha256"] == a["input_sha256"]["Clean"]
            and len(frame["official_stack_sha256"]) == 64
            and frame["official_stack_shape"] == [counts["Clean"], 5], "Official Clean bytes/shape differ")
    require(set(frame["arms"]) == set(arms) and set(a["input_sha256"]) >= set(arms)
            and all(len(bytes.fromhex(a["input_sha256"][k])) == 32 for k in arms),
            "Missing input digests or intervention")
    n = a["appended_per_compensation_arm"]
    require(n >= 0 and all(counts[k] == counts["Dropout"]+n for k in arms[2:])
            and a["appended_dt_seconds"] == 0., "Compensation point budgets differ")
    source = lin["source"]
    require(source.shape == (n, 2) and source.dtype.kind in "iu"
            and np.all((source[:, 0] >= 5) & (source[:, 0] < len(keys))) and np.all(source[:, 1] >= 0)
            and len(np.unique(source, axis=0)) == n, "Invalid or repeated source rows")
    digest = hashlib.sha256(json.dumps(keys, separators=(",", ":")).encode())
    digest.update(source.astype("<i8", copy=False).tobytes())
    require(digest.hexdigest() == a["donor_source_sha256"], "Source identity digest mismatch")
    require(np.array_equal(lin["history_dt_seconds"], np.asarray(times)[source[:, 0]]),
            "Actual source ages differ from physical LiDAR times")
    for r in frame["reader_sweeps"]:
        rank = keys.index(r["sample_data_token"])
        require(abs(r["time_lag"]-times[rank]) < 1e-6, "Physical age differs from actual reader timestamp")
        if raw_point_count is not None and rank >= 5:
            chosen = source[source[:,0] == rank, 1]
            require(not len(chosen) or chosen.max() < raw_point_count(r["lidar_path"]), "Donor original PCD row out of range")
    g, nn, shuffled = (lin[k] for k in ("gated_radar", "nn_radar", "shuffled_velocity_radar"))
    radar_names = a["radar_tokens"]
    require(len(radar_names) == len(set(radar_names)), "Duplicate radar IDs")
    for matches in (g, nn, shuffled):
        require(matches.shape == (n, 2) and matches.dtype.kind in "iu"
                and np.all(((matches[:, 0] == -1) & (matches[:, 1] == -1))
                           | ((matches[:, 0] >= 0) & (matches[:, 0] < len(radar_names)) & (matches[:, 1] >= 0))),
                "Invalid sensor/row association")
    reads = a["radar_reads"]
    require([r[0] for r in reads] == keys[5:], "Missing donor radar timeline")
    for rank, (scan, radar_token, measured, available) in enumerate(reads, start=5):
        use = source[:, 0] == rank
        stamp = frame["reference_lidar_timestamp_us"] - round(times[rank]*1e6)
        if radar_token is None:
            require(measured is None and available is None, "Undefined radar has timestamps")
            rid = -1
        else:
            require(radar_token in radar_names and measured <= available <= stamp, "Future radar observation")
            rid = radar_names.index(radar_token)
        for match in (g, nn):
            require(np.all((match[use, 0] == -1) | (match[use, 0] == rid)), "Association uses wrong radar scan")
        c = a["donor_counts_by_scan"][scan]
        require((c["sector"], c["gated"], c["nearest_only"]) ==
                (int(use.sum()), int((g[use, 0] >= 0).sum()), int((nn[use, 0] >= 0).sum())),
                "Per-scan lineage counts differ")
    mask = g[:, 0] >= 0
    ids, inv = np.unique(g[mask], axis=0, return_inverse=True)
    perm = np.random.default_rng(a["shuffle_seed"]).permutation(len(ids))
    require(np.array_equal(lin["matched_radar_ids"], ids) and np.array_equal(lin["shuffled_radar_ids"], ids[perm])
            and np.array_equal(mask, shuffled[:, 0] >= 0)
            and np.array_equal(shuffled[mask], ids[perm][inv.reshape(-1)])
            and (a["gated_points"], a["nn_points"], a["matched_distinct_radar"], a["shuffled_distinct_moved"]) ==
            (int(mask.sum()), int((nn[:, 0]>=0).sum()), len(ids), int((perm != np.arange(len(ids))).sum())),
            "Gated and shuffled IDs, counts or permutation differ")
    return dict(removed=sum(removed), appended=n, gated=a["gated_points"], nn=a["nn_points"],
                distinct_velocity_ids_shuffled=a["shuffled_distinct_moved"])


def repeat_alignment(root, alignment, radar_by_sample):
    """Reproject the recorded real LiDAR points with source extrinsics/poses."""
    from nuscenes.utils.geometry_utils import transform_matrix
    from pyquaternion import Quaternion

    meta = root/"v1.0-trainval"
    keys = {r["sample_token"] for r in alignment}
    radar_ids = {radar_by_sample[t] for t in keys}
    cameras = {r["front_camera"] for r in alignment}
    required_tokens = radar_ids | cameras
    cal = {r["token"]:r for r in load(meta/"calibrated_sensor.json")}
    names = {r["token"]:r["channel"] for r in load(meta/"sensor.json")}
    key_lidar, sensors = {}, {}
    for r in load(meta/"sample_data.json"):
        channel = names[cal[r["calibrated_sensor_token"]]["sensor_token"]]
        if r["is_key_frame"] and r["sample_token"] in keys and channel == "LIDAR_TOP":
            require(r["sample_token"] not in key_lidar,"Repeated LiDAR anchor")
            key_lidar[r["sample_token"]] = r
        if r["token"] in required_tokens:
            require((r["token"] in radar_ids and channel == "RADAR_FRONT") or
                    (r["token"] in cameras and channel == "CAM_FRONT"), "Misidentified frontal sensor")
            sensors[r["token"]] = r
    poses_used = {r["ego_pose_token"] for r in [*key_lidar.values(), *sensors.values()]}
    poses = {r["token"]:r for r in load(meta/"ego_pose.json") if r["token"] in poses_used}
    def tf(record, inverse=False):
        return transform_matrix(record["translation"],Quaternion(record["rotation"]),inverse=inverse)
    rays = np.asarray([[20.,20.*np.tan(np.deg2rad(a)),1.] for a in (-15.,0.,15.)])
    for item in alignment:
        t = item["sample_token"]
        lidar, cam, radar = key_lidar[t], sensors[item["front_camera"]], sensors[radar_by_sample[t]]
        require(cam["is_key_frame"] and cam["sample_token"] == t and radar["timestamp"] <= lidar["timestamp"],
                "Real alignment anchor or radar causality mismatch")
        C, L, R = [cal[x["calibrated_sensor_token"]] for x in (cam,lidar,radar)]
        inverse_l = tf(poses[lidar["ego_pose_token"]],True)
        camera_from_ego = tf(C,True) @ tf(poses[cam["ego_pose_token"]],True) @ tf(poses[lidar["ego_pose_token"]])
        radar_from_sensor = inverse_l @ tf(poses[radar["ego_pose_token"]]) @ tf(R)
        axis = np.degrees(np.arctan2(radar_from_sensor[1,0],radar_from_sensor[0,0]))
        path = root/pilot.manifest.filename(lidar,"LIDAR_TOP")
        xyz = np.fromfile(path,"<f4").reshape(-1,5)[:,:3]
        ego = pilot.transform_xyz(xyz,tf(L))
        roi = ego[pilot.front_sector(ego)]
        k, w, h = np.asarray(C["camera_intrinsic"]), cam["width"], cam["height"]
        _, visible = pilot.project_camera(roi,camera_from_ego,k,w,h)
        uv, ok = pilot.project_camera(rays,camera_from_ego,k,w,h)
        require((int(item["width"]),int(item["height"])) == (w,h)
                and int(item["camera_lidar_delta_us"]) == cam["timestamp"]-lidar["timestamp"]
                and int(item["sector_points"]) == len(roi) and int(item["projected_points"]) == visible.sum()
                and abs(axis-float(item["radar_axis_deg"])) < 1e-7 and ok.all()
                and np.allclose(uv[:,0],json.loads(item["projected_sector_boundary_u"]),atol=1e-6,rtol=0),
                f"Frontal evidence differs from real calibration or points at {t}")


def check_alignment(directory, all_scene_tokens, manifest, root):
    evidence = verify_pilot_evidence(directory, manifest)
    alignment = rows(directory/"front_alignment.csv")
    require(len(alignment) == len(all_scene_tokens) and {r["scene_name"] for r in alignment} == set(all_scene_tokens),
            "Frontal camera/radar alignment missing a scene")
    for r in alignment:
        u = json.loads(r["projected_sector_boundary_u"])
        require(r["sample_token"] in all_scene_tokens[r["scene_name"]] and r["front_camera"]
                and len(u) == 3 and int(r["width"]) > u[0] > u[1] > u[2] >= 0
                and 0 < int(r["projected_points"]) <= int(r["sector_points"])
                and abs(float(r["radar_axis_deg"])) <= 15., "Failed real frontal calibration check")
    counts = rows(directory/"radar_frame_counts.csv")
    require([(r["scene_name"],r["sample_token"]) for r in counts] ==
            [(s,t) for s, ts in all_scene_tokens.items() for t in ts], "Pilot ranking input coverage differs")
    for r in counts:
        r["dynamic_front_returns"] = int(r["dynamic_front_returns"])
        require(r["dynamic_front_returns"] >= 0, "Negative radar return count")
    chosen = sorted(r["scene_name"] for r in pilot.select_pilot(counts) if r["selected"])
    require(chosen == manifest["scenes"], "Pilot differs from predeclared sensor-only ranking")
    repeat_alignment(root,alignment,{r["sample_token"]:r["radar_token"] for r in counts})
    return evidence


def open_shards(path, names, stack):
    return [stack.enter_context(gzip.open(path/(n+".jsonl.gz"), "rb")) for n in names]


def audit_run(args):
    from nuscenes.utils.splits import val

    clean, clean_lock = det.clean_gate(args)
    prior = load(args.clean_score)
    raw_gate = base.compact_metrics(load(args.clean_score.parent/"official"/"metrics_summary.json"))
    require(raw_gate["admit_next_stage"] and raw_gate["official_fractions"] == prior["official_fractions"],
            "Clean full-val raw official metrics do not reproduce the gate")
    run, lock = load(args.run/"summary.json"), load(args.run/"lock.json")
    scope = run["scope"]
    require(scope in ("pilot", "full"), "Invalid run scope")
    arms = det.PILOT if scope == "pilot" else det.MAIN
    gate_sha, m_sha = sha(args.clean_score), sha(args.pilot_manifest)
    manifest = load(args.pilot_manifest)
    root = args.dataroot/"v1.0-trainval"
    receipt = args.metadata_receipt or args.dataroot.parent/"receipts_v1"/META_RECEIPT
    evaluation_data = verify_scoring_metadata(args.dataroot, receipt, clean_lock["receipts_sha256"][META_RECEIPT])
    require(lock["sensor_table_sha256"] == clean_lock["metadata_sha256"]
            == {k:sha(root/(k+".json")) for k in det.full.TABLES}, "Scoring metadata differs from inference")
    require(manifest["pilot_script_sha256"] == sha(Path(pilot.__file__)), "Frozen pilot selection source differs")
    token_scene = base.expected_tokens(root, val)
    sample = load(root/"sample.json")
    ordered = sorted((token_scene[r["token"]],r["timestamp"],r["token"]) for r in sample if r["token"] in token_scene)
    every = defaultdict(list)
    for s, _, token in ordered:
        every[s].append(token)
    flat_tokens = [t for seq in every.values() for t in seq]
    det_ref = load(args.deterministic_root/"det100_a"/"summary.json")
    det_hashes, det_boxes = det.determinism_gate(args.deterministic_root, flat_tokens, det_ref)
    for k in ("checkpoint_sha256","config_sha256","effective_config_sha256","pcdet_source_manifest_sha256",
              "base_seed","gpu","torch","cuda_runtime"):
        require(clean_lock[k] == det_ref[k], f"Deterministic anchor run differs from admitted stock provenance: {k}")
    scenes = det.choose_scenes(every, manifest, gate_sha, scope)
    count = sum(map(len, scenes.values()))
    require((run["status"],run["planned"],run["completed"],run["failed_frames"],run["unattempted"],
             run["total_scenes"],run["arms"],run["clean_byte_matches"]) ==
            ("completed",count,count,0,0,len(scenes),list(arms),count), "Incomplete paired inference")
    require(sha(args.run/"lock.json") == run["lock_sha256"]
            and run["clean_score_sha256"] == lock["clean_score_sha256"] == gate_sha
            and run["pilot_manifest_sha256"] == lock["pilot_manifest_sha256"] == m_sha
            and lock["clean_lock_sha256"] == clean["lock_sha256"] and lock["scope"] == scope
            and lock["arms"] == list(arms) and set(run["scene_sha256"]) == set(scenes)
            and lock["order_sha256"] == hashlib.sha256(det.full.compact(scenes)).hexdigest(),
            "Paired run provenance mismatch")
    require(lock["checkpoint_sha256"] == base.PILLAR_WEIGHT_SHA256 and lock["config_sha256"] == base.PILLAR_CONFIG_SHA256,
            "Paired detector differs from frozen model")
    require(run["gpu_execution"] == lock["gpu_execution"] == det.DETERMINISTIC
            and lock["deterministic_receipts"] == det_hashes
            and run["clean_prediction_origin"] == lock["clean_prediction_origin"] == "fresh_deterministic"
            and run["deterministic_100_overlap"] == len(set(t for seq in scenes.values() for t in seq) & det_boxes.keys()),
            "Deterministic protocol or anchor set mismatch")
    evidence = check_alignment(args.pilot_manifest.parent, every, manifest, args.dataroot)
    total = Counter()
    @lru_cache(maxsize=80000)
    def raw_point_count(name):
        path = (args.dataroot/name).resolve()
        require(path.is_relative_to(args.dataroot.resolve()) and path.name.endswith(".pcd.bin"), "Invalid LiDAR source path")
        size = path.stat().st_size
        require(size > 0 and size % 20 == 0, "Invalid raw LiDAR count")
        return size//20
    for name, tokens in scenes.items():
        path = args.run/"scenes"/name
        require(det.verify_scene(path, arms, tokens, run["lock_sha256"]) == run["scene_sha256"][name],
                "Paired scene checksum mismatch")
        cp = args.clean_dir/"scenes"/name/"frames.jsonl.gz"
        require(det.full.scene_receipt(cp,tokens,clean["lock_sha256"]) == clean["scene_sha256"][name],
                "Clean scene checksum mismatch")
        with ExitStack() as stack:
            logs, *preds = open_shards(path, ["frames", *arms], stack)
            snapshots = det.full.read_scene(cp, tokens, clean["lock_sha256"])
            for t, ref, line, *arm_lines in zip(tokens, snapshots, logs, *preds, strict=True):
                frame = json.loads(line)
                require(frame["sample_token"] == ref["frame"]["sample_token"] == t
                        and frame["seed"] == ref["frame"]["seed"] and frame["reader_sweeps"] == ref["frame"]["reader_sweeps"]
                        and frame["reference_lidar_timestamp_us"] == ref["frame"]["lidar_timestamp_us"]
                        and frame["official_stack_shape"] == ref["frame"]["stack_shape"], "Clean source frame mismatch")
                require(frame["detector_mode"] == "deterministic"
                        and frame["prediction_origin"] == "fresh_deterministic_per_arm"
                        and frame["stock_clean_boxes"] == len(ref["predictions"])
                        and frame["stock_clean_boxes_sha256"] == hashlib.sha256(det.full.compact(ref["predictions"])).hexdigest()
                        and frame["deterministic_anchor_overlap"] == (t in det_boxes), "Frame inference mode or stock hash differs")
                with np.load(path/"lineage"/(t+".npz"), allow_pickle=False) as lin:
                    total.update(lineage_check(frame, lin, arms, raw_point_count))
                for arm, blob in zip(arms, arm_lines, strict=True):
                    p = json.loads(blob)
                    boxes = p["predictions"]
                    require(p["sample_token"] == t and len(boxes) == frame["arms"][arm]["boxes"] <= 500
                            and all(b["sample_token"] == t for b in boxes), "Box/sample count mismatch")
                    if arm == "Clean" and t in det_boxes:
                        require(det.full.compact(boxes) == det.full.compact(det_boxes[t]), "Fresh Clean differs from deterministic anchor")
    return run, scenes, dict(checked_frames=count, checked_scenes=len(scenes),
                             alignment_sha256=evidence["front_alignment.csv"], pilot_evidence_sha256=evidence,
                             evaluation_data=evaluation_data, real_alignment_frames_checked=len(every), **total)


def evaluate_official(root, predictions, output, scene_names=None):
    """Scoring process only. A custom split file is local to this arm's output."""
    from nuscenes import NuScenes
    from nuscenes.eval.common.config import config_factory
    from nuscenes.eval.detection.evaluate import NuScenesEval

    nusc = NuScenes(version="v1.0-trainval", dataroot=str(root), verbose=False)
    cfg = config_factory("detection_cvpr_2019")
    if scene_names is None:
        evaluator = NuScenesEval(nusc, cfg, str(predictions), "val", output_dir=str(output), verbose=True)
    else:
        output.mkdir(parents=True, exist_ok=False)
        split_file = output/"custom_splits.json"
        split_file.write_text(json.dumps({PILOT_CUSTOM:list(scene_names)}), encoding="utf-8")
        # Only redirect the devkit's custom split FILE LOCATION. Keep its own
        # custom loaders, official TP/AP/filters and real data root unchanged.
        with patch("nuscenes.utils.splits._get_custom_splits_file_path", return_value=str(split_file)):
            evaluator = NuScenesEval(nusc, cfg, str(predictions), PILOT_CUSTOM, output_dir=str(output), verbose=True)
    evaluator.main(plot_examples=0, render_curves=False)
    return len(evaluator.sample_tokens)


def check_arm(work, receipt, scenes, manifest_sha):
    official = load(work/"official"/"metrics_summary.json")
    data = load(work/"sector"/"sector_metrics.json")
    require(official["meta"] == data["prediction_meta"] == receipt["meta"]
            and data["predictions_sha256"] == receipt["sha256"]
            and data["pilot_manifest_sha256"] == manifest_sha
            and data["protocol"] == "custom frontal-sector"
            and (data["radius_m"], data["half_angle_deg"], data["motion_cut_mps"]) == (50,15,.5)
            and data["thresholds_m"] == [.5,1.,2.,4.] and (data["recall_min"],data["precision_min"]) == (.1,.1),
            "Official/sector sensor flags, prediction digest or sector protocol mismatch")
    cfg = official["cfg"]
    require((cfg["dist_fcn"], cfg["max_boxes_per_sample"], cfg["dist_ths"], cfg["dist_th_tp"],
             cfg["min_recall"], cfg["min_precision"], cfg["mean_ap_weight"]) ==
            ("center_distance",500,[.5,1.,2.,4.],2.,.1,.1,5)
            and set(official["mean_dist_aps"]) == set(official["label_tp_errors"]) == base.CLASSES,
            "Unexpected devkit metric definition or class set")
    require(all(math.isfinite(v) and -1e-12 <= v <= 1+1e-12
                for v in [official["mean_ap"], official["nd_score"], *official["mean_dist_aps"].values()])
            and all(math.isfinite(official["tp_errors"][k]) for k in base.TP_NAMES),
            "Invalid aggregate official metrics")
    records = rows(work/"sector"/"scene_metrics.csv")
    expected = {(scene,s) for scene in scenes for s in sector.STRATA}
    require(data["frames"] == receipt["sample_tokens"] == sum(map(len, scenes.values()))
            and data["scenes"] == len(scenes) and len(records) == len(expected)
            and {(r["scene"],r["stratum"]) for r in records} == expected
            and all(int(r["frames"]) == len(scenes[r["scene"]]) for r in records),
            "Wrong scene/stratum coverage in sector scores")
    aggregate = {r["stratum"]:r for r in data["metrics"]}
    require(set(aggregate) == set(sector.STRATA) and len(data["metrics"]) == 3, "Missing sector stratum")
    for s, summary in aggregate.items():
        require(summary["gt"] == sum(int(r["gt"]) for r in records if r["stratum"] == s),
                "Inconsistent aggregate GT denominator")
        for key in ("mean_ap", "recall_mean_threshold"):
            x = summary[key]
            require((summary["gt"] == 0 and x is None) or
                    (summary["gt"] > 0 and isinstance(x, (int,float)) and math.isfinite(x)
                     and -1e-12 <= x <= 1+1e-12), "Invalid custom sector AP/recall")
    return official, data, records


def file_hashes(work):
    files = ("official/metrics_summary.json","official/metrics_details.json","sector/sector_metrics.json",
             "sector/matches.csv.gz","sector/class_thresholds.csv","sector/scene_metrics.csv",
             "export_receipt.json","official_eval.log","sector_eval.log")
    return {k:sha(work/k) for k in files}


def score_arm(args, work, arm, run, scenes, lock, reserve):
    scope = run["scope"]
    pilot_manifest = args.pilot_manifest if scope == "pilot" else None
    with tempfile.TemporaryDirectory(prefix=".pred-", dir=args.output) as stage:
        temp = Path(stage)
        receipt = det.export_arm(args.run, arm, scenes, run["lock_sha256"], reserve, destination=temp)
        p = temp/(arm+".json")
        require(receipt["status"] == "passed" and receipt["meta"] == det.meta(arm)
                and receipt["sha256"] == sha(p) and receipt["arm"] == arm
                and receipt["sample_tokens"] == run["completed"] and receipt["lock_sha256"] == run["lock_sha256"],
                "Prediction export mismatch")
        det.full.freeze_json(work/"export_receipt.json", receipt)
        # Each child releases the devkit index and GT when it exits.
        cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "_official",
               str(args.dataroot.resolve()), str(p.resolve()), str((work/"official").resolve()),
               str(pilot_manifest.resolve()) if pilot_manifest else "-", str(run["completed"])]
        with (work/"official_eval.log").open("x", encoding="utf-8") as f:
            subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT)
        cmd = [sys.executable, "-B", str(Path(sector.__file__).resolve()), "--dataroot", str(args.dataroot),
               "--predictions",str(p),"--output",str(work/"sector")]
        if pilot_manifest:
            cmd.extend(["--pilot-manifest",str(pilot_manifest)])
        with (work/"sector_eval.log").open("x",encoding="utf-8") as f:
            subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT)
        check_arm(work, receipt, scenes, sha(pilot_manifest) if pilot_manifest else None)
        verify = dict(arm=arm, score_lock_sha256=lock, predictions_sha256=receipt["sha256"], files=file_hashes(work))
        det.full.freeze_json(work/"receipt.json", verify)


def compact_tables(arms, products, scope):
    summary, per_class, per_scene, deltas = [], [], [], []
    scene_view = {}
    for arm in arms:
        raw, sec, scenes = products[arm]
        row = dict(scope=scope, arm=arm, frames=sec["frames"], scenes=sec["scenes"], map=raw["mean_ap"],
                   nds=raw["nd_score"], **{n:raw["tp_errors"][k] for k,n in base.TP_NAMES.items()})
        for r in sec["metrics"]:
            for k in ("gt","supported_classes","mean_ap","recall_mean_threshold","ate_at_2m"):
                row[r["stratum"]+"_"+k] = r[k]
        summary.append(row)
        scene_view[arm] = {r["scene"]:r for r in scenes if r["stratum"] == "dynamic"}
        for c in sorted(base.CLASSES):
            tp = raw["label_tp_errors"][c]
            per_class.append(dict(scope=scope, arm=arm, detection_name=c, ap=raw["mean_dist_aps"][c],
                                  **{n:tp[k] if math.isfinite(tp[k]) else None for k,n in base.TP_NAMES.items()}))
    gated, static, shuffle = det.paired.GATED, det.paired.STATIC, det.paired.SHUFFLE
    pairs = [(a,"Clean") for a in arms if a != "Clean"] + [(gated,b) for b in (static,shuffle,det.paired.NN) if b in arms]
    lookup = {r["arm"]:r for r in summary}
    for a,b in pairs:
        delta = dict(scope=scope, arm=a, reference=b)
        for k in ("map","nds","mATE","mASE","mAOE","mAVE","mAAE","dynamic_mean_ap","dynamic_recall_mean_threshold",
                  "dynamic_ate_at_2m"):
            is_fraction = k in ("map","nds","dynamic_mean_ap","dynamic_recall_mean_threshold")
            x,y = lookup[a][k],lookup[b][k]
            delta[k+("_delta_pp" if is_fraction else "_delta_native")] = (
                None if x is None or y is None else (100 if is_fraction else 1)*(x-y))
        deltas.append(delta)
    for s, row in sorted(scene_view[gated].items()):
        for ref in (static,shuffle):
            other = scene_view[ref][s]
            require(row["gt"] == other["gt"], "Different dynamic GT denominators across arms")
            r = dict(scene=s, arm=gated, reference=ref, frames=row["frames"], dynamic_gt=row["gt"])
            for key, factor in (("mean_ap",100),("recall_mean_threshold",100),("ate_at_2m",1)):
                x,y = row[key],other[key]
                r[key+("_delta_pp" if factor == 100 else "_delta_m")] = (
                    None if x in ("", None) or y in ("", None) else factor*(float(x)-float(y)))
            per_scene.append(r)
    return {"paired_results.csv":summary, "class_metrics.csv":per_class, "paired_deltas.csv":deltas,
            "scene_comparisons.csv":per_scene}


def publish_table(path, records):
    if path.exists():
        # Existing completed tables may only be reused if their exact bytes match.
        import io
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
        require(path.read_bytes() == buffer.getvalue().encode("utf-8"), "Existing score table differs")
    else:
        sector.write_table(path, records)


def run_score(args):
    from importlib.metadata import version

    run, scenes, audit = audit_run(args)
    if run["scope"] == "full":
        require(args.pilot_approval is not None and
                sha(args.pilot_approval) == load(args.run/"lock.json")["pilot_review_sha256"],
                "Full scope requires its matched pilot control receipt")
        p = load(args.pilot_approval)
        require(p.get("decision") == "PASS" and p.get("pilot_manifest_sha256") == run["pilot_manifest_sha256"]
                and p.get("nn_control_reviewed") is True, "Invalid pilot control receipt")
    score_lock = dict(paired_summary_sha256=sha(args.run/"summary.json"), paired_lock_sha256=run["lock_sha256"],
                      pilot_manifest_sha256=run["pilot_manifest_sha256"], clean_score_sha256=run["clean_score_sha256"],
                      evaluation_data=audit.pop("evaluation_data"), audit=audit, scope=run["scope"],
                      devkit_version=version("nuscenes-devkit"),
                      source_sha256={Path(m.__file__).name:sha(Path(m.__file__)) for m in (sector,det,pilot,base)},
                      scorer_sha256=sha(Path(__file__)))
    det.full.freeze_json(args.output/"score_lock.json", score_lock)
    lock = sha(args.output/"score_lock.json")
    arm_path, attempts = args.output/"arms", args.output/"attempts"
    arm_path.mkdir(exist_ok=True)
    attempts.mkdir(exist_ok=True)
    products, hashes = {}, {}
    for arm in run["arms"]:
        destination = arm_path/arm
        if not destination.exists():
            work = attempts/(arm+"-"+uuid.uuid4().hex)
            work.mkdir()
            score_arm(args, work, arm, run, scenes, lock, int(args.reserve_gib*(1<<30)))
            work.rename(destination)
        receipt = load(destination/"export_receipt.json")
        expected = dict(arm=arm,score_lock_sha256=lock,predictions_sha256=receipt["sha256"],files=file_hashes(destination))
        require(load(destination/"receipt.json") == expected and receipt["arm"] == arm
                and receipt["meta"] == det.meta(arm) and receipt["lock_sha256"] == run["lock_sha256"],
                "Stored arm score differs from this run")
        products[arm] = check_arm(destination,receipt,scenes,
                                  run["pilot_manifest_sha256"] if run["scope"] == "pilot" else None)
        hashes[arm] = sha(destination/"receipt.json")
        print(arm,"official and sector scores archived",flush=True)
    tables = compact_tables(run["arms"],products,run["scope"])
    for k, v in tables.items():
        publish_table(args.output/k,v)
    report = dict(status="scored", scope=run["scope"], frames=run["completed"], scenes=run["total_scenes"],
                  evaluation="official full val" if run["scope"]=="full" else "custom preselected 30-scene pilot",
                  score_lock_sha256=lock, arm_receipt_sha256=hashes,
                  table_sha256={k:sha(args.output/k) for k in tables},
                  raw="per arm: official/metrics_summary.json, metrics_details.json and sector/matches.csv.gz",
                  independent_human_review="pending", user_acceptance="pending")
    if run["scope"] == "full":
        stock = load(args.clean_score)["official_fractions"]
        reference = base.compact_metrics(products["Clean"][0])
        report["deterministic_clean_official_alignment"] = reference
        report["deterministic_minus_stock_pp"] = {
            k:100*(v-stock[k]) for k,v in reference["official_fractions"].items()}
    det.full.freeze_json(args.output/"score_summary.json",report)
    if run["scope"] == "pilot":
        # A loss relative to Static, Shuffle or Clean is a publishable result.
        det.full.freeze_json(args.output/"pilot_controls.json",dict(
            decision="PASS", reviewer="v5_paired_scores.py post-inference mechanical control audit",
            pilot_summary_sha256=sha(args.run/"summary.json"), pilot_manifest_sha256=run["pilot_manifest_sha256"],
            clean_score_sha256=run["clean_score_sha256"], nn_control_reviewed=True,
            score_summary_sha256=sha(args.output/"score_summary.json"), required_positive_gain=False,
            peer_review="pending", user_acceptance="pending"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("dataroot","run","clean-dir","clean-score","pilot-manifest","deterministic-root","output"):
        parser.add_argument("--"+flag, required=True, type=Path)
    parser.add_argument("--pilot-approval", type=Path, help="Required for full scope")
    parser.add_argument("--metadata-receipt", type=Path,
                        help="Original 13-table/4-map materialization receipt from the frozen Clean run")
    parser.add_argument("--reserve-gib",type=float,default=2.)
    args = parser.parse_args()
    if not math.isfinite(args.reserve_gib) or args.reserve_gib < 0:
        parser.error("Invalid storage reserve")
    args.output.mkdir(parents=True,exist_ok=True)
    marker = args.output/"paired_score_protocol.json"
    if any(args.output.iterdir()) and not marker.exists():
        raise ValueError("Choose a dedicated new paired score directory")
    det.full.freeze_json(marker,dict(paired_run=str(args.run.resolve()),mode="post-inference paired scoring"))
    import fcntl
    with (args.output/"worker.lock").open("ab") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            run_score(args)
        except Exception as exc:
            det.full.freeze_json(args.output/("failed_"+uuid.uuid4().hex+".json"),
                                 dict(error=f"{type(exc).__name__}: {exc}", command=sys.argv))
            raise


if __name__ == "__main__":
    if sys.argv[1:2] == ["_official"]:
        root,pred,out,which,n = sys.argv[2:]
        scenes = None if which=="-" else load(Path(which))["scenes"]
        require(evaluate_official(Path(root),Path(pred),Path(out),scenes) == int(n),
                "Official evaluator did not score every requested sample token")
    else:
        main()
