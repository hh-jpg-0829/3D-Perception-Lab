"""Run sensor-only V5 paired detection after the scored 6,019-frame Clean gate.

Use --scope pilot first. Full requires --pilot-run and an independent --approval
JSON with decision=PASS, reviewer, pilot_summary_sha256, pilot_manifest_sha256
and nn_control_reviewed=true. --export-arm emits one official-format JSON per
invocation. No annotation table is opened and no AP is calculated here.
"""
import argparse
from bisect import bisect_right
from collections import defaultdict
from contextlib import ExitStack
from functools import lru_cache
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
from time import perf_counter
from unittest.mock import patch
import uuid

import numpy as np

if __package__:
    from . import v5_centerpoint_smoke as frozen, v5_fullval_clean as full, v5_paired_inputs as paired
    from . import v5_verify_smoke_raw as raw
else:
    import v5_centerpoint_smoke as frozen, v5_fullval_clean as full, v5_paired_inputs as paired
    import v5_verify_smoke_raw as raw

MAIN = ("Clean", "Dropout", paired.STATIC, paired.GATED, paired.SHUFFLE)
PILOT = (*MAIN, paired.NN)
FULL_RUNNER_SHA = "39cb226021d8b02c54850a739e4f0ac14946508b0bd1f1fbaedd3d16f8fe01e7"
AVAILABILITY = "measurement timestamp proxy; packet arrival and processing latency are unobserved"
DETERMINISTIC = dict(cublas_workspace=":4096:8", deterministic_algorithms=True,
                     deterministic_warn_only=False, cudnn_deterministic=True, cudnn_benchmark=False)


def deterministic_torch():
    if "torch" in sys.modules:
        raise RuntimeError("Launch a fresh process to set CUBLAS_WORKSPACE_CONFIG before importing torch")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = DETERMINISTIC["cublas_workspace"]
    import torch
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if (not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled()
            or not torch.backends.cudnn.deterministic or torch.backends.cudnn.benchmark):
        raise ValueError("Deterministic GPU execution unavailable")
    return torch


def check_repro_reports(report, layers):
    if (not report["all_compared_pass"] or not report["token_order_ok"]
            or report["original_frame_gate_failed"] != 0 or report["input_log_hash_mismatches"] != 0
            or not all(report[k] == 100 for k in ("reference_frames","candidate_frames","common_frames"))
            or report["reference_file_hashes"]["smoke_predictions.json"] != report["candidate_file_hashes"]["smoke_predictions.json"]):
        raise ValueError("100-frame independent deterministic GPU predictions did not match byte for byte")
    if ((layers["passed"], layers["same_process"], layers["frames"], layers["frames_with_all_stage_bytes_equal"],
         layers["complete_predictions_byte_identical"]) != (True,False,3,3,True)):
        raise ValueError("Independent three-frame layer trace failed")


def determinism_gate(root, tokens, smoke):
    report_path, layers_path = root/"det100_repro"/"summary.json", root/"layer_deterministic_diff"/"summary.json"
    report, layers = full.read_json(report_path), full.read_json(layers_path)
    check_repro_reports(report, layers)
    hashes = {}
    boxes = None
    for role, name in (("reference","det100_a"), ("candidate","det100_b")):
        directory = root/name
        independent, _, boxes = full.smoke_reference(directory, tokens)
        for k in ("runner_sha256","config_sha256","effective_config_sha256","manifest_sha256","checkpoint_sha256",
                  "pcdet_source_manifest_sha256","base_seed","gpu","torch","cuda_runtime"):
            if smoke[k] != independent[k]:
                raise ValueError(f"Deterministic capture differs from scored Clean configuration: {k}")
        for file, digest in report[role+"_file_hashes"].items():
            if Path(file).name != file or frozen.sha256(directory/file) != digest:
                raise ValueError(f"Deterministic capture checksum mismatch: {name}/{file}")
        hashes[name] = frozen.sha256(directory/"summary.json")
    hashes.update(comparison=frozen.sha256(report_path), layer_comparison=frozen.sha256(layers_path),
                  launch_script=frozen.sha256(root/"det100_job.sh"),
                  predictions=report["reference_file_hashes"]["smoke_predictions.json"])
    return hashes, boxes


def meta(arm):
    if arm not in PILOT:
        raise ValueError(f"Unknown intervention {arm}")
    return dict(frozen.SENSOR_FLAGS, use_radar=arm in (paired.GATED, paired.SHUFFLE, paired.NN))


def clean_gate(args):
    score = full.read_json(args.clean_score)
    summary_file, lock_file = args.clean_dir/"summary.json", args.clean_dir/"lock.json"
    summary, lock = full.read_json(summary_file), full.read_json(lock_file)
    if ((score.get("status"), score.get("admit_next_stage"), score.get("samples"), score.get("scenes"))
            != ("scored", True, 6019, 150)
            or score["inference_summary_sha256"] != frozen.sha256(summary_file)
            or summary["lock_sha256"] != frozen.sha256(lock_file)
            or (summary["status"], summary["arm"], summary["completed"], summary["planned"],
                summary["failed_frames"], summary["unattempted"], summary["scenes"]) !=
               ("completed", "Clean", 6019, 6019, 0, 0, 150)
            or summary["devkit_readback"]["status"] != "passed"
            or summary["smoke_overlap"]["frames"] != 100
            or summary["devkit_readback"]["sha256"] != score["predictions_sha256"]):
        raise ValueError("Clean full-val gate or provenance mismatch")
    for key, value in (("checkpoint_sha256", frozen.PILLAR_WEIGHT_SHA256),
                       ("base_config_sha256", frozen.BASE_CONFIG_SHA256), ("config_sha256", frozen.PILLAR_CONFIG_SHA256)):
        if not score[key] == summary[key] == lock[key] == value:
            raise ValueError(f"Clean sources disagree for {key}")
    return summary, lock


def choose_scenes(all_scenes, manifest, gate_sha, scope):
    names = manifest["scenes"]
    if (len(names) != 30 or names != sorted(set(names)) or not set(names) <= all_scenes.keys()
            or manifest["clean_score_sha256"] != gate_sha):
        raise ValueError("Pilot roster or Clean-gate hash differs")
    selected = {n: all_scenes[n] for n in names}
    tokens = [t for group in selected.values() for t in group]
    if tokens != manifest["sample_tokens"] or len(tokens) != manifest["pilot_frames"]:
        raise ValueError("Pilot must contain all frames from each selected scene, in order")
    return selected if scope == "pilot" else all_scenes


def check_approval(pilot_dir, approval, manifest_sha, gate_sha, expected_frames):
    if not pilot_dir or not approval:
        raise ValueError("Full scope requires pilot results and an independent control review")
    file = pilot_dir/"summary.json"
    summary, review = full.read_json(file), full.read_json(approval)
    if ((summary.get("status"), summary.get("scope"), summary.get("arms"), summary.get("clean_byte_matches"),
         summary.get("planned"), summary.get("completed"), summary.get("failed_frames"), summary.get("total_scenes"))
            != ("completed", "pilot", list(PILOT), expected_frames, expected_frames, expected_frames, 0, 30)
            or summary["pilot_manifest_sha256"] != manifest_sha or summary["clean_score_sha256"] != gate_sha
            or review.get("decision") != "PASS" or review.get("nn_control_reviewed") is not True
            or not str(review.get("reviewer") or "").strip() or review.get("pilot_summary_sha256") != frozen.sha256(file)
            or review.get("pilot_manifest_sha256") != manifest_sha):
        raise ValueError("Missing, rejected or unrelated independent pilot-control receipt")
    return frozen.sha256(approval)


def read_radar(path):
    count, empty = raw.inspect_radar(path)
    if empty:
        return np.empty((0, 18))
    with path.open("rb") as stream:
        header = {}
        for line in stream:
            tokens = line.decode("ascii").split()
            if not tokens or tokens[0].startswith("#"):
                continue
            key, *values = tokens
            header[key] = values
            if key == "DATA":
                break
        dtype = np.dtype([(n, "<"+t.lower()+s) for n, t, s in
                          zip(raw.RADAR_FIELDS, header["TYPE"], header["SIZE"], strict=True)])
        rows = np.frombuffer(stream.read(count*dtype.itemsize), dtype=dtype, count=count)
    return np.column_stack([rows[n] for n in raw.RADAR_FIELDS])


def matrix(row, inverse=False):
    from nuscenes.utils.geometry_utils import transform_matrix
    from pyquaternion import Quaternion
    return transform_matrix(row["translation"], Quaternion(row["rotation"]), inverse=inverse)


class Sensors:
    """Only sensor/pose data; keep original binary radar row numbering including invalid returns."""
    def __init__(self, index, metadata, samples):
        self.index = index
        table = index.tables
        radar_cal = {k for k, c in table["calibrated_sensor"].items()
                     if table["sensor"][c["sensor_token"]]["channel"] == "RADAR_FRONT"}
        self.records = frozen.keyed(r for r in frozen.read_rows(metadata, "sample_data")
                                    if r["sample_token"] in samples and r["calibrated_sensor_token"] in radar_cal)
        self.radar_by_scene = defaultdict(list)
        for r in self.records.values():
            scene = table["sample"][r["sample_token"]]["scene_token"]
            self.radar_by_scene[scene].append((r["timestamp"], r["token"]))
        self.times = {}
        for scene, entries in self.radar_by_scene.items():
            entries.sort()
            self.times[scene] = [t for t, _ in entries]
            if len(set(self.times[scene])) != len(entries):
                raise ValueError(f"Duplicate RADAR_FRONT timestamps in {scene}")
        pose_ids = {r["ego_pose_token"] for r in self.records.values()}
        self.radar_poses = frozen.keyed(r for r in frozen.read_rows(metadata, "ego_pose") if r["token"] in pose_ids)

    def physical(self, info):
        key = self.index.get("sample", info["token"])["data"]["LIDAR_TOP"]
        scans = {key: None}
        for sweep in info["sweeps"]:
            scans.setdefault(sweep["sample_data_token"], sweep["transform_matrix"])
        return scans

    def past_radar(self, scene, ts):
        j = bisect_right(self.times.get(scene, ()), ts)-1
        return self.radar_by_scene[scene][j][1] if j >= 0 else None

    def radar_for(self, info):
        scene = self.index.get("sample", info["token"])["scene_token"]
        tokens = []
        for k in list(self.physical(info))[5:]:
            t = self.past_radar(scene, self.index.get("sample_data", k)["timestamp"])
            if t is not None and t not in tokens:
                tokens.append(t)
        return tokens

    @lru_cache(maxsize=40)
    def lidar_array(self, path):
        return np.fromfile(self.index.root/path, dtype="<f4").reshape(-1, 5)

    @lru_cache(maxsize=32)
    def radar(self, token):
        r = self.records[token]
        scene = self.index.get("sample", r["sample_token"])["scene_token"]
        return paired.RadarScan(token, scene, r["timestamp"], r["timestamp"],
                                read_radar(self.index.root/raw.filename(r, "RADAR_FRONT")),
                                matrix(self.radar_poses[r["ego_pose_token"]]),
                                matrix(self.index.get("calibrated_sensor", r["calibrated_sensor_token"])))

    def build(self, info, slots, seed):
        scene = self.index.get("sample", info["token"])["scene_token"]
        scans = []
        for token, mat in self.physical(info).items():
            r = self.index.get("sample_data", token)
            scans.append(paired.LidarScan(token, scene, r["timestamp"], self.lidar_array(frozen.lidar_filename(r)),
                                         matrix(self.index.get("ego_pose", r["ego_pose_token"])),
                                         matrix(self.index.get("calibrated_sensor", r["calibrated_sensor_token"])), mat))
        return paired.build_paired_inputs(scans, [self.radar(k) for k in self.radar_for(info)],
                                          reader_tokens=slots, seed=seed)


def assert_clean(actual, candidate):
    if actual.shape != candidate.shape or actual.dtype != candidate.dtype or actual.dtype != np.float32:
        raise ValueError(f"Clean shape/dtype differs: {actual.shape}/{actual.dtype}, {candidate.shape}/{candidate.dtype}")
    a, b = (np.ascontiguousarray(x).view(np.uint8).reshape(-1) for x in (actual, candidate))
    if not np.array_equal(a, b):
        i = int(np.flatnonzero(a != b)[0])
        row, column = divmod(i // 4, 5)
        raise ValueError(f"Clean byte mismatch at row {row}, feature {column}, byte {i}: "
                         f"official={actual[row,column]!r}, paired={candidate[row,column]!r}")
    return hashlib.sha256(a).hexdigest()


def forward_arm(data, idx, points, rng_state, model, classes, index):
    import torch
    from pcdet.models import load_data_to_gpu
    from pcdet.datasets.nuscenes.nuscenes_utils import transform_det_annos_to_nusc_annos
    random.setstate(rng_state[0])
    np.random.set_state(rng_state[1])
    torch.set_rng_state(rng_state[2])
    torch.cuda.set_rng_state(rng_state[3])
    token = data.infos[idx]["token"]
    torch.cuda.synchronize()
    start = perf_counter()
    with patch.object(data, "get_lidar_with_sweeps", return_value=points.copy()) as reader:
        item = data[idx]
        reader.assert_called_once()
        if item["metadata"]["token"] != token:
            raise ValueError("Official dataset returned a different token")
    batch = data.collate_batch([item])
    shape = list(batch["points"].shape)
    load_data_to_gpu(batch)
    torch.cuda.synchronize()
    loaded = perf_counter()
    raw_output, _ = model(batch)
    torch.cuda.synchronize()
    end = perf_counter()
    annotations = data.generate_prediction_dicts(batch, raw_output, classes)
    boxes = transform_det_annos_to_nusc_annos(annotations, index)["results"][token]
    if len(boxes) > 500 or any(b["sample_token"] != token for b in boxes):
        raise ValueError("Invalid exported detections")
    return boxes, dict(boxes=len(boxes), prepared_points_shape=shape, prepare_to_gpu_ms=(loaded-start)*1000,
                       forward_post_ms=(end-loaded)*1000, detector_export_ms=(perf_counter()-start)*1000)


def paired_frame(data, idx, clean_record, sensors, base_seed, model, classes, index, arms, reference_boxes=None):
    import torch
    info = data.infos[idx]
    clean = clean_record["frame"]
    token = info["token"]
    seed = frozen.seed_for_token(token, base_seed)
    if token != clean["sample_token"] or seed != clean["seed"]:
        raise ValueError("Clean sample token or RNG seed mismatch")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    start = perf_counter()
    actual = data.get_lidar_with_sweeps(idx, max_sweeps=10)
    post_reader_rng = random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state()
    if (clean["reader_sweeps"] != data.reader_sweeps or clean["stack_shape"] != list(actual.shape)
            or clean["planned_sweeps"] != [frozen.sweep_record(s) for s in info["sweeps"]]
            or clean["lidar_timestamp_us"] != info["lidar_timestamp_us"]):
        raise ValueError("Official reader order, timing, padding or shape changed")
    reread = perf_counter()
    result = sensors.build(info, [s["sample_data_token"] for s in data.reader_sweeps], seed)
    digest = assert_clean(actual, result.inputs["Clean"])
    if digest != result.audit["input_sha256"]["Clean"]:
        raise ValueError("Paired audit hash differs from official Clean bytes")
    ready = perf_counter()
    outputs, timings = {}, {}
    for arm in arms:
        outputs[arm], timings[arm] = forward_arm(data, idx, result.inputs[arm], post_reader_rng,
                                                model, classes, index)
    if reference_boxes is not None and full.compact(outputs["Clean"]) != full.compact(reference_boxes):
        raise ValueError(f"Deterministic paired Clean differs from the independent GPU repeat at {token}")
    audit = dict(sample_token=token, reference_lidar_timestamp_us=info["lidar_timestamp_us"], seed=seed,
                 reader_sweeps=clean["reader_sweeps"], official_stack_sha256=digest,
                 detector_mode="deterministic", prediction_origin="fresh_deterministic_per_arm",
                 stock_clean_boxes=len(clean_record["predictions"]),
                 stock_clean_boxes_sha256=hashlib.sha256(full.compact(clean_record["predictions"])).hexdigest(),
                 deterministic_anchor_overlap=reference_boxes is not None,
                 official_stack_shape=clean["stack_shape"], paired=result.audit, arms=timings,
                 official_reread_ms=(reread-start)*1000, shared_paired_build_and_check_ms=(ready-reread)*1000)
    return outputs, audit, result.lineage


def scene_files(arms, seq):
    return ["frames.jsonl.gz", *(a+".jsonl.gz" for a in arms), *("lineage/"+t+".npz" for t in seq)]


def verify_scene(path, arms, seq, lock_sha):
    receipt = full.read_json(path/"receipt.json")
    files = scene_files(arms, seq)
    if (receipt["lock_sha256"] != lock_sha or receipt["sample_tokens"] != seq
            or receipt["arms"] != list(arms) or set(receipt["files"]) != set(files)
            or any(frozen.sha256(path/k) != receipt["files"][k] for k in files)):
        raise ValueError(f"Invalid scene receipt or modified shards: {path.name}")
    with gzip.open(path/"frames.jsonl.gz", "rb") as f:
        for line, token in zip(f, seq, strict=True):
            r = json.loads(line)
            p = r["paired"]
            n = p["appended_per_compensation_arm"]
            if (r["sample_token"] != token or r["official_stack_sha256"] != p["input_sha256"]["Clean"]
                    or r["official_stack_shape"] != [p["counts"]["Clean"], 5]
                    or any(p["counts"][a] != p["counts"]["Dropout"]+n for a in arms if a not in MAIN[:2])
                    or set(r["arms"]) != set(arms)):
                raise ValueError(f"Inconsistent paired frame audit at {token}")
    return frozen.sha256(path/"receipt.json")


def write_scene(path, seq, arms, lock_sha, generate, reserve):
    if path.exists():
        return verify_scene(path, arms, seq, lock_sha)
    with tempfile.TemporaryDirectory(prefix=".building-", dir=path.parent) as tmp:
        stage = Path(tmp)/path.name
        (stage/"lineage").mkdir(parents=True)
        with ExitStack() as ctx:
            streams = {}
            for name in ["frames", *arms]:
                handle = ctx.enter_context((stage/(name+".jsonl.gz")).open("xb"))
                streams[name] = ctx.enter_context(gzip.GzipFile(filename="", mode="wb", fileobj=handle,
                                                              mtime=0, compresslevel=4))
            for token, (pred, audit, lineage) in zip(seq, generate(), strict=True):
                full.require_space(stage, sum(np.asarray(v).nbytes for v in lineage.values())+(2 << 20), reserve)
                if token != audit["sample_token"] or set(pred) != set(arms):
                    raise ValueError(f"Unexpected intervention or frame {token}")
                np.savez_compressed(stage/"lineage"/(token+".npz"), **lineage)
                streams["frames"].write(full.compact(audit)+b"\n")
                for a in arms:
                    boxes = pred[a]
                    if (len(boxes)>500 or len(boxes) != audit["arms"][a]["boxes"]
                            or any(b["sample_token"] != token for b in boxes)):
                        raise ValueError(f"Invalid detector boxes for {a}/{token}")
                    streams[a].write(full.compact(dict(sample_token=token, predictions=boxes))+b"\n")
        files = scene_files(arms, seq)
        full.freeze_json(stage/"receipt.json", dict(files={k:frozen.sha256(stage/k) for k in files},
                                                    sample_tokens=seq, arms=list(arms), lock_sha256=lock_sha))
        digest = verify_scene(stage, arms, seq, lock_sha)
        stage.rename(path)
        return digest


def export_arm(output, arm, scenes, lock_sha, reserve, *, destination=None):
    from nuscenes.eval.common.loaders import load_prediction
    from nuscenes.eval.detection.data_classes import DetectionBox
    target = Path(destination) if destination is not None else output/"predictions"
    target.mkdir(exist_ok=True, parents=True)
    path = target/(arm+".json")
    counts = {}
    def chunks():
        yield b'{"meta":'+full.compact(meta(arm))+b',"results":{'
        first = True
        for name, seq in scenes.items():
            with gzip.open(output/"scenes"/name/(arm+".jsonl.gz"), "rb") as f:
                for line, token in zip(f, seq, strict=True):
                    r = json.loads(line)
                    if r["sample_token"] != token:
                        raise ValueError("Export frame order changed")
                    boxes = r["predictions"]
                    if len(boxes)>500 or any(b["sample_token"] != token for b in boxes):
                        raise ValueError("Export contains malformed sample")
                    counts[token] = len(boxes)
                    yield (b"" if first else b",")+full.compact(token)+b":"+full.compact(boxes)
                    first = False
        yield b"}}"
    expected = hashlib.sha256()
    size = 0
    for block in chunks():
        expected.update(block)
        size += len(block)
    if not path.exists():
        full.require_space(target, size, reserve)
        with full.atomic_file(path) as stream:
            for block in chunks():
                stream.write(block)
    if frozen.sha256(path) != expected.hexdigest():
        raise ValueError("Export differs from validated compressed prediction shards")
    detected, flags = load_prediction(str(path), max_boxes_per_sample=500, box_cls=DetectionBox)
    if (flags != meta(arm) or set(detected.sample_tokens) != set(counts)
            or any(len(detected[t]) != counts[t] for t in counts)):
        raise ValueError("Official detection parser rejected sensor flags, token set or counts")
    receipt = dict(status="passed", arm=arm, meta=flags, sha256=expected.hexdigest(), lock_sha256=lock_sha,
                   sample_tokens=len(counts), boxes=sum(counts.values()), bytes=size)
    full.freeze_json(target/(arm+".receipt.json"), receipt)
    return receipt


def run(args, attempt):
    summary, clean_lock = clean_gate(args)
    torch = deterministic_torch()
    from nuscenes.utils.splits import val
    meta_dir = args.metadata or args.dataroot/frozen.VERSION
    gate_sha, manifest_sha = frozen.sha256(args.clean_score), frozen.sha256(args.pilot)
    manifest = full.read_json(args.pilot)
    approval_sha = None
    if args.scope == "full":
        approval_sha = check_approval(args.pilot_run, args.approval, manifest_sha, gate_sha, manifest["pilot_frames"])
    if (frozen.sha256(Path(full.__file__)) != FULL_RUNNER_SHA or frozen.sha256(Path(frozen.__file__)) != full.SMOKE_RUNNER_SHA
            or {k:frozen.sha256(meta_dir/(k+".json")) for k in full.TABLES} != clean_lock["metadata_sha256"]):
        raise ValueError("Frozen reader or sensor metadata mismatch")
    index = full.FullIndex(args.dataroot.resolve(), meta_dir, val)
    if hashlib.sha256(full.compact(index.scenes)).hexdigest() != clean_lock["official_order_sha256"]:
        raise ValueError("Official Clean sample order differs")
    scenes = choose_scenes(index.scenes, manifest, gate_sha, args.scope)
    arms = PILOT if args.scope=="pilot" else MAIN
    tokens = [t for s in scenes.values() for t in s]
    all_tokens = [t for s in index.scenes.values() for t in s]
    smoke = full.smoke_reference(args.smoke, all_tokens)[0]
    repro_hashes, reference_boxes = determinism_gate(args.determinism_root, all_tokens, smoke)
    for k in ("base_seed", "effective_config_sha256", "pcdet_source_manifest_sha256", "checkpoint_sha256"):
        if smoke[k] != clean_lock[k]:
            raise ValueError(f"Frozen smoke and scored Clean differ for {k}")
    infos = {t:frozen.make_info(index, {"sample_token":t}, matrix) for t in all_tokens}
    identity = full.scan_identity(index.root, infos.values())
    if identity != clean_lock["raw_inputs"].get("all", clean_lock["raw_inputs"]):
        raise ValueError("Current raw LiDAR content differs from scored Clean")
    sensors = Sensors(index, meta_dir, set(tokens))
    radar_names = {raw.filename(sensors.records[k], "RADAR_FRONT") for t in tokens for k in sensors.radar_for(infos[t])}
    radar_sha = hashlib.sha256()
    for name in sorted(radar_names):
        path = index.root/name
        radar_sha.update(full.compact([name,path.stat().st_size,frozen.sha256(path)])+b"\n")
    arms_hashes = {Path(m.__file__).name:frozen.sha256(Path(m.__file__)) for m in (paired, full, frozen, raw)}
    lock = dict(scope=args.scope, arms=list(arms), clean_lock_sha256=summary["lock_sha256"],
                clean_score_sha256=gate_sha, pilot_manifest_sha256=manifest_sha, pilot_review_sha256=approval_sha,
                smoke_summary_sha256=frozen.sha256(args.smoke/"summary.json"), raw_lidar=identity,
                radar_files=len(radar_names), radar_paths_sizes_content_sha256=radar_sha.hexdigest(),
                gpu_execution=DETERMINISTIC, deterministic_receipts=repro_hashes, clean_prediction_origin="fresh_deterministic",
                sensor_table_sha256=clean_lock["metadata_sha256"], availability=AVAILABILITY,
                runner_sha256=frozen.sha256(Path(__file__)), helper_sha256=arms_hashes,
                checkpoint_sha256=smoke["checkpoint_sha256"], config_sha256=smoke["config_sha256"],
                base_seed=smoke["base_seed"], order_sha256=hashlib.sha256(full.compact(scenes)).hexdigest())
    if args.scope == "full":
        pilot_lock = full.read_json(args.pilot_run/"lock.json")
        pilot_summary = full.read_json(args.pilot_run/"summary.json")
        if pilot_summary["lock_sha256"] != frozen.sha256(args.pilot_run/"lock.json"):
            raise ValueError("Reviewed pilot source lock changed")
        for key in ("runner_sha256", "helper_sha256", "smoke_summary_sha256", "raw_lidar", "sensor_table_sha256",
                    "clean_lock_sha256", "checkpoint_sha256", "config_sha256", "base_seed", "availability",
                    "gpu_execution", "deterministic_receipts"):
            if pilot_lock[key] != lock[key]:
                raise ValueError(f"Candidate differs from the reviewed pilot: {key}")
    full.freeze_json(args.output/"lock.json", lock)
    lock_sha = frozen.sha256(args.output/"lock.json")
    reserve = int(args.reserve_gib*(1<<30))
    shards = args.output/"scenes"
    shards.mkdir(exist_ok=True)
    model, data, classes = None, None, None
    hashes = {}
    with torch.inference_mode():
        for name, seq in scenes.items():
            attempt.update(scene=name, sample_token=None)
            clean_path = args.clean_dir/"scenes"/name/"frames.jsonl.gz"
            if full.scene_receipt(clean_path, seq, summary["lock_sha256"]) != summary["scene_sha256"][name]:
                raise ValueError(f"Scored Clean predictions changed in {name}")
            if not (shards/name).exists():
                if model is None:
                    model, data, classes = full.setup(args, index, smoke)
                data.infos = [infos[t] for t in seq]
            def generate():
                for i, r in enumerate(full.read_scene(clean_path, seq, summary["lock_sha256"])):
                    attempt["sample_token"] = seq[i]
                    yield paired_frame(data, i, r, sensors, smoke["base_seed"], model, classes, index, arms,
                                       reference_boxes.get(seq[i]))
            hashes[name] = write_scene(shards/name, seq, arms, lock_sha, generate, reserve)
            attempt["completed_scenes"] = len(hashes)
            print(f"{len(hashes)}/{len(scenes)} {name}", flush=True)
    result = dict(status="completed", scope=args.scope, arms=list(arms), planned=len(tokens), completed=len(tokens),
                  total_scenes=len(scenes), failed_frames=0, unattempted=0, clean_byte_matches=len(tokens),
                  clean_score_sha256=gate_sha, pilot_manifest_sha256=manifest_sha, lock_sha256=lock_sha,
                  scene_sha256=hashes, availability=AVAILABILITY, official_metrics_computed=False,
                  gpu_execution=DETERMINISTIC, clean_prediction_origin="fresh_deterministic",
                  deterministic_100_overlap=len(set(tokens) & reference_boxes.keys()))
    full.freeze_json(args.output/"summary.json", result)
    if args.export_arm:
        if args.export_arm not in arms:
            raise ValueError(f"{args.export_arm} was not run in {args.scope}")
        export_arm(args.output, args.export_arm, scenes, lock_sha, reserve)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataroot", "tools-dir", "checkpoint", "smoke", "determinism-root", "clean-dir", "clean-score", "pilot", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--scope", choices=("pilot","full"), required=True)
    for key in ("metadata","pilot-run","approval"):
        parser.add_argument("--"+key, type=Path)
    parser.add_argument("--export-arm", choices=PILOT)
    parser.add_argument("--reserve-gib", type=float, default=2.0)
    args = parser.parse_args()
    if not math.isfinite(args.reserve_gib) or args.reserve_gib < 0:
        parser.error("--reserve-gib must be finite and nonnegative")
    args.output.mkdir(exist_ok=True, parents=True)
    allowed = {"scenes", "summary.json", "lock.json", "worker.lock", "attempts", "predictions"}
    if any(p.name not in allowed for p in args.output.iterdir()):
        raise ValueError("Use a new directory or the original matching paired run")
    import fcntl
    with (args.output/"worker.lock").open("ab") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX|fcntl.LOCK_NB)
        (args.output/"attempts").mkdir(exist_ok=True)
        attempt = dict(status="failed", command=sys.argv, completed_scenes=0)
        try:
            run(args, attempt)
            attempt["status"] = "completed"
        except Exception as exc:
            attempt["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            frozen.write_json(args.output/"attempts"/(uuid.uuid4().hex+".json"), attempt)


if __name__ == "__main__":
    main()
