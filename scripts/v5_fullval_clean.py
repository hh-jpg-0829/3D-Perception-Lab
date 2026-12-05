"""Run frozen CenterPoint-Pillar Clean on the complete official nuScenes val split.

Requires the successful, unmodified 100-frame run and its matching runner as a
sibling Python file. Each accepted scene is an immutable, resumable checkpoint.
Only sensor/pose tables are opened; an independent evaluator consumes the final
clean_baseline_results.json. Designed for one Linux worker per output directory.
"""
import argparse
from collections import defaultdict, Counter
from contextlib import contextmanager
import gzip
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
from time import perf_counter
from unittest.mock import patch
import uuid

import numpy as np

if __package__:
    from . import v5_centerpoint_smoke as frozen
else:
    import v5_centerpoint_smoke as frozen


SMOKE_RUNNER_SHA = "404926218e4930fb39cd599e1769fa850fa71c0b61b5d04f3f6aab6e2de2c925"
TABLES = ("scene", "sample", "sample_data", "sensor", "calibrated_sensor", "ego_pose")
# Predeclared absolute tolerances; quaternion sign describes the same rotation.
TOL = {"translation": 0.001, "size": 0.001, "rotation": 0.0001,
       "velocity": 0.001, "detection_score": 0.0001}
INPUT_AUDIT = ("sample_token", "scene_name", "seed", "reference_lidar_path", "lidar_timestamp_us",
               "measured_lidar_sweeps", "stack_shape", "prepared_points_shape", "planned_sweeps",
               "reader_sweeps")


def compact(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True).encode()


def read_json(path):
    return json.loads(path.read_bytes())


def require_space(root, additional, reserve):
    if shutil.disk_usage(root).free < additional + reserve:
        raise OSError(f"Insufficient free bytes; need {additional} additional plus {reserve} reserve")


@contextmanager
def atomic_file(path):
    fd, name = tempfile.mkstemp(prefix=".v5-", dir=path.parent)
    temp = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temp, path)  # exclusive publish: never overwrite earlier evidence
    finally:
        temp.unlink(missing_ok=True)


def freeze_json(path, content):
    if path.exists():
        if read_json(path) != content:
            raise ValueError(f"Existing run differs: {path.name}")
    else:
        with atomic_file(path) as stream:
            stream.write(compact(content))


class FullIndex(frozen.SensorIndex):
    def __init__(self, root, metadata, val_names):
        self.root = root
        scenes = frozen.keyed(r for r in frozen.read_rows(metadata, "scene") if r["name"] in val_names)
        if len(scenes) != 150 or sorted(r["name"] for r in scenes.values()) != sorted(val_names):
            raise ValueError("Official val scene list mismatch")
        samples = frozen.keyed(r for r in frozen.read_rows(metadata, "sample") if r["scene_token"] in scenes)
        self.scenes = {}
        for scene in sorted(scenes.values(), key=lambda r: r["name"]):
            name = scene["name"]
            if not name.startswith("scene-") or not name[6:].isdigit():
                raise ValueError("Invalid scene name")
            seq = sorted((r for r in samples.values() if r["scene_token"] == scene["token"]),
                         key=lambda r: (r["timestamp"], r["token"]))
            tokens = [r["token"] for r in seq]
            if (not tokens or len(seq) != scene["nbr_samples"]
                    or (tokens[0], tokens[-1]) != (scene["first_sample_token"], scene["last_sample_token"])
                    or [r["prev"] for r in seq] != [""] + tokens[:-1]
                    or [r["next"] for r in seq] != tokens[1:] + [""]):
                raise ValueError(f"Incomplete or broken sample sequence {name}")
            self.scenes[name] = tokens
        if len(samples) != 6019:
            raise ValueError(f"Expected 6019 unique official samples, found {len(samples)}")
        cal = frozen.keyed(frozen.read_rows(metadata, "calibrated_sensor"))
        sensors = frozen.keyed(frozen.read_rows(metadata, "sensor"))
        lidars = {k for k, r in cal.items() if sensors[r["sensor_token"]]["channel"] == "LIDAR_TOP"}
        scans = frozen.keyed(r for r in frozen.read_rows(metadata, "sample_data")
                             if r["sample_token"] in samples and r["calibrated_sensor_token"] in lidars)
        for r in scans.values():
            frozen.lidar_filename(r)
            if r["is_key_frame"]:
                sample = samples[r["sample_token"]]
                if "data" in sample:
                    raise ValueError("Duplicate LiDAR keyframe")
                sample["data"] = {"LIDAR_TOP": r["token"]}
        if any("data" not in r for r in samples.values()):
            raise ValueError("Missing LiDAR keyframe")
        poses = {r["ego_pose_token"] for r in scans.values()}
        self.tables = dict(sample=samples, sample_data=scans, calibrated_sensor=cal, sensor=sensors,
                           ego_pose=frozen.keyed(r for r in frozen.read_rows(metadata, "ego_pose")
                                                 if r["token"] in poses))


def compare_frame(reference, actual, ref_boxes, boxes):
    """Match boxes within the same class/attribute; neither ordering nor q sign matters."""
    for key in INPUT_AUDIT:
        if reference[key] != actual[key]:
            raise ValueError(f"{actual['sample_token']} smoke input mismatch in {key}")
    if len(ref_boxes) != len(boxes) or reference["boxes"] != len(boxes):
        raise ValueError(f"{actual['sample_token']} smoke box count mismatch")
    maxima = dict.fromkeys(TOL, 0.0)
    if ref_boxes == boxes:
        return maxima
    from scipy.optimize import linear_sum_assignment

    def group(predictions):
        groups = defaultdict(list)
        for b in predictions:
            groups[(b["sample_token"], b["detection_name"], b["attribute_name"])].append(b)
        return groups

    old, new = group(ref_boxes), group(boxes)
    if {k:len(v) for k,v in old.items()} != {k:len(v) for k,v in new.items()}:
        raise ValueError(f"{actual['sample_token']} smoke class/attribute mismatch")
    for key, ref in old.items():
        errors = {}
        for field, tol in TOL.items():
            a = np.asarray([b[field] for b in ref], dtype=float).reshape(len(ref), -1)
            b = np.asarray([b[field] for b in new[key]], dtype=float).reshape(len(ref), -1)
            delta = np.abs(a[:, None] - b[None, :]).max(axis=-1)
            if field == "rotation":
                delta = np.minimum(delta, np.abs(a[:, None] + b[None, :]).max(axis=-1))
            errors[field] = delta
        costs = np.maximum.reduce([errors[f] / TOL[f] for f in TOL])
        # Prefer a feasible perfect matching even when an alternative has lower mean error.
        rows, cols = linear_sum_assignment(np.where(costs <= 1.0, costs, 1.0 + len(ref)))
        for field in TOL:
            maxima[field] = max(maxima[field], float(errors[field][rows, cols].max()))
        if np.any(costs[rows, cols] > 1.0):
            raise ValueError(f"{actual['sample_token']} smoke box disagreement {key}: {maxima}")
    return maxima


def smoke_reference(directory, tokens):
    summary = read_json(directory / "summary.json")
    checks = dict(status="completed", planned=100, completed=100, failed_frames=0, unattempted=0,
                  runner_sha256=SMOKE_RUNNER_SHA, checkpoint_sha256=frozen.PILLAR_WEIGHT_SHA256,
                  config_sha256=frozen.PILLAR_CONFIG_SHA256)
    if any(summary.get(k) != v for k, v in checks.items()):
        raise ValueError("Required frozen 100-frame CenterPoint smoke gate has not passed")
    pred = directory / "smoke_predictions.json"
    tree = directory / "pcdet_source_hashes.json"
    readback = summary["devkit_readback"]
    if (readback["status"] != "passed" or readback["sample_tokens"] != 100
            or readback["sha256"] != frozen.sha256(pred) or not read_json(directory / "weight_audit.json")["valid"]
            or frozen.sha256(tree) != summary["pcdet_source_manifest_sha256"]):
        raise ValueError("Frozen smoke readback, source or weight audit mismatch")
    frames = [json.loads(line) for line in (directory / "frames.jsonl").read_bytes().splitlines()]
    p = read_json(pred)
    if ([r["sample_token"] for r in frames] != tokens[:100] or any(r["status"] != "ok" for r in frames)
            or set(p["results"]) != set(tokens[:100]) or p["meta"] != frozen.SENSOR_FLAGS):
        raise ValueError("Frozen smoke tokens or sensor specification mismatch")
    return summary, {r["sample_token"]: r for r in frames}, p["results"]


def setup(args, index, smoke):
    import pcdet
    import torch
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    from pcdet.datasets.nuscenes.nuscenes_dataset import NuScenesDataset
    from pcdet.models import build_network

    source = Path(pcdet.__file__).resolve().parent
    files = {p.relative_to(source).as_posix(): frozen.sha256(p) for p in sorted(source.rglob("*"))
             if p.is_file() and p.suffix in {".py", ".so", ".pyd"}}
    if files != read_json(args.smoke / "pcdet_source_hashes.json"):
        raise ValueError("Installed OpenPCDet source or binary differs from smoke")
    if ((torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), pcdet.__version__) !=
            (smoke["torch"], smoke["cuda_runtime"], smoke["gpu"], smoke["pcdet_version"])):
        raise ValueError("GPU, CUDA, PyTorch or OpenPCDet version differs from smoke")
    tools = args.tools_dir.resolve()
    config = tools / frozen.PILLAR_CONFIG
    if (frozen.sha256(config) != frozen.PILLAR_CONFIG_SHA256
            or frozen.sha256(tools / "cfgs/dataset_configs/nuscenes_dataset.yaml") != frozen.BASE_CONFIG_SHA256
            or frozen.sha256(args.checkpoint) != frozen.PILLAR_WEIGHT_SHA256):
        raise ValueError("Frozen config or checkpoint mismatch")
    cwd = Path.cwd()
    try:
        os.chdir(tools)
        cfg = cfg_from_yaml_file(str(config), EasyDict())
    finally:
        os.chdir(cwd)
    if hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest() != smoke["effective_config_sha256"]:
        raise ValueError("Effective configuration differs from smoke")
    cfg.DATA_CONFIG.INFO_PATH.test = []
    data = frozen.audited_dataset(NuScenesDataset)(cfg.DATA_CONFIG, cfg.CLASS_NAMES, training=False,
                                                    root_path=index.root, logger=logging.getLogger("v5.full"))
    data.root_path = index.root
    with patch.object(np, "int", int, create=True):
        model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), data)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if frozen.audit_weights(model, checkpoint["model_state"]) != read_json(args.smoke / "weight_audit.json"):
        raise ValueError("Strict model-state load differs from smoke")
    torch.backends.cudnn.benchmark = False
    return model.cuda().eval(), data, cfg.CLASS_NAMES


def predict(model, data, idx, names, index, scene, seed):
    import torch
    from pcdet.models import load_data_to_gpu
    from pcdet.datasets.nuscenes.nuscenes_utils import transform_det_annos_to_nusc_annos

    info = data.infos[idx]
    token = info["token"]
    seed = frozen.seed_for_token(token, seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    start = perf_counter()
    batch = data.collate_batch([data[idx]])
    shape = list(batch["points"].shape)
    load_data_to_gpu(batch)
    torch.cuda.synchronize()
    loaded = perf_counter()
    raw, _ = model(batch)
    torch.cuda.synchronize()
    finish = perf_counter()
    det = data.generate_prediction_dicts(batch, raw, names)
    boxes = transform_det_annos_to_nusc_annos(det, index)["results"][token]
    if len(boxes) > 500 or any(b["sample_token"] != token for b in boxes):
        raise ValueError(f"Invalid prediction tokens or box count at {token}")
    row = dict(sample_token=token, scene_name=scene, seed=seed, measured_lidar_sweeps=info["measured_lidar_sweeps"],
               reference_lidar_path=info["lidar_path"], lidar_timestamp_us=info["lidar_timestamp_us"],
               planned_sweeps=[frozen.sweep_record(s) for s in info["sweeps"]], reader_sweeps=data.reader_sweeps,
               stack_shape=data.input_shape, prepared_points_shape=shape, boxes=len(boxes),
               load_to_gpu_ms=1000*(loaded-start), forward_post_ms=1000*(finish-loaded),
               end_to_end_ms=1000*(perf_counter()-start))
    return row, boxes


def scan_identity(root, infos):
    paths = {i["lidar_path"] for i in infos}
    paths.update(s["lidar_path"] for i in infos for s in i["sweeps"])
    digest = hashlib.sha256()
    total = 0
    for name in sorted(paths):
        path = root / name
        size = path.stat().st_size
        if not size or size % 20:
            raise ValueError(f"Invalid raw LiDAR file {name}, {size} bytes")
        digest.update(compact([name, size, frozen.sha256(path)]) + b"\n")
        total += size
    return dict(files=len(paths), bytes=total, paths_sizes_content_sha256=digest.hexdigest())


def read_scene(path, tokens, lock_hash):
    with gzip.open(path, "rb") as stream:
        header = json.loads(stream.readline())
        if header != {"lock_sha256": lock_hash, "scene": path.parent.name}:
            raise ValueError(f"Wrong provenance for {path.name}")
        seen = 0
        for line in stream:
            record = json.loads(line)
            if seen >= len(tokens) or record["frame"]["sample_token"] != tokens[seen]:
                raise ValueError(f"Unexpected prediction token in {path.name} at row {seen}")
            boxes = record["predictions"]
            if (record["frame"]["boxes"] != len(boxes) or len(boxes) > 500
                    or any(b["sample_token"] != tokens[seen] for b in boxes)):
                raise ValueError(f"Invalid boxes in {path.name} at row {seen}")
            seen += 1
            yield record
        if seen != len(tokens):
            raise ValueError(f"Missing frames in {path.name}: {seen}/{len(tokens)}")


def scene_receipt(path, tokens, lock_hash):
    """Verify the immutable receipt published together with the gzip payload."""
    digest = frozen.sha256(path)
    receipt = path.parent / "receipt.json"
    if read_json(receipt) != {"sha256": digest, "lock_sha256": lock_hash}:
        raise ValueError(f"Completed scene checksum mismatch: {path.name}")
    for _ in read_scene(path, tokens, lock_hash):
        pass
    return digest


@contextmanager
def new_scene(shards, scene, lock_hash):
    # The temp directory and final destination share a filesystem. Predictions
    # and their receipt become visible together on rename, or neither does.
    with tempfile.TemporaryDirectory(prefix=".v5-", dir=shards) as tmp:
        work = Path(tmp) / scene
        work.mkdir()
        payload = work / "frames.jsonl.gz"
        with payload.open("xb") as target, gzip.GzipFile(filename="", fileobj=target,
                                                         mode="wb", mtime=0) as stream:
            stream.write(compact(dict(scene=scene, lock_sha256=lock_hash)) + b"\n")
            yield stream
        with payload.open("r+b") as target:
            os.fsync(target.fileno())
        freeze_json(work / "receipt.json", dict(sha256=frozen.sha256(payload), lock_sha256=lock_hash))
        if (shards / scene).exists():
            raise FileExistsError(shards / scene)
        work.rename(shards / scene)


def export_clean(out, scene_files, lock_hash, reserve):
    output = out / "clean_baseline_results.json"
    expected_counts = {}
    def chunks():
        yield b'{"meta":' + compact(frozen.SENSOR_FLAGS) + b',"results":{'
        first = True
        for path, tokens in scene_files:
            for r in read_scene(path, tokens, lock_hash):
                token = r["frame"]["sample_token"]
                encoded = compact(r["predictions"])
                expected_counts[token] = r["frame"]["boxes"]
                yield (b"" if first else b",") + compact(token) + b":" + encoded
                first = False
        yield b"}}\n"

    needed = 0
    expected = hashlib.sha256()
    for block in chunks():
        needed += len(block)
        expected.update(block)
    if output.exists():
        if frozen.sha256(output) != expected.hexdigest():
            raise ValueError("Existing Clean JSON differs from validated scene predictions")
    else:
        require_space(out, needed, reserve)
        with atomic_file(output) as stream:
            remaining = needed
            for block in chunks():
                if stream.tell() // (16 << 20) != (stream.tell() + len(block)) // (16 << 20):
                    require_space(out, remaining, reserve)
                stream.write(block)
                remaining -= len(block)
            if remaining:
                raise ValueError("Scene files changed during export")
    verified = frozen.verify_prediction_file(output, expected_counts)
    if verified["sha256"] != expected.hexdigest():
        raise ValueError("Export checksum mismatch")
    return verified


def run(args, attempt):
    import torch
    from nuscenes.utils.geometry_utils import transform_matrix
    from nuscenes.utils.splits import val
    from pyquaternion import Quaternion

    if frozen.sha256(Path(frozen.__file__)) != SMOKE_RUNNER_SHA:
        raise ValueError("Adjacent smoke module does not match the frozen 100-frame implementation")
    reserve = int(args.reserve_gib * (1 << 30))
    metadata = args.metadata or args.dataroot / frozen.VERSION
    index = FullIndex(args.dataroot.resolve(), metadata, val)
    tokens = [token for scene in index.scenes.values() for token in scene]
    smoke, ref_frames, ref_predictions = smoke_reference(args.smoke, tokens)
    matrix = lambda record, inv: transform_matrix(record["translation"], Quaternion(record["rotation"]), inverse=inv)
    infos = {}
    for token in tokens:
        infos[token] = frozen.make_info(index, {"sample_token": token}, matrix)
    lock = dict(runner_sha256=frozen.sha256(Path(__file__)), smoke_runner_sha256=SMOKE_RUNNER_SHA,
                smoke_summary_sha256=frozen.sha256(args.smoke / "summary.json"),
                smoke_frames_sha256=frozen.sha256(args.smoke / "frames.jsonl"),
                smoke_predictions_sha256=smoke["devkit_readback"]["sha256"], tolerance=TOL,
                official_order_sha256=hashlib.sha256(compact(index.scenes)).hexdigest(),
                base_config_sha256=frozen.BASE_CONFIG_SHA256, raw_inputs=scan_identity(index.root, infos.values()),
                metadata_sha256={k:frozen.sha256(metadata / (k + ".json")) for k in TABLES})
    for key in ("effective_config_sha256", "config_sha256", "checkpoint_sha256", "base_seed",
                "gpu", "torch", "cuda_runtime", "pcdet_version", "pcdet_source_manifest_sha256"):
        lock[key] = smoke[key]
    model, data, classes = setup(args, index, smoke)
    freeze_json(args.output / "lock.json", lock)
    lock_hash = frozen.sha256(args.output / "lock.json")
    shard_dir = args.output / "scenes"
    shard_dir.mkdir(exist_ok=True)
    maxima = dict.fromkeys(TOL, 0.0)
    overlap = set()
    shard_hashes = {}
    timings = defaultdict(list)
    classes_seen = Counter()
    scene_files = []
    with torch.inference_mode():
        for scene, seq in index.scenes.items():
            path = shard_dir / scene / "frames.jsonl.gz"
            attempt.update(scene=scene, sample_token=None)
            if not path.parent.exists():
                data.infos = [infos[t] for t in seq]
                with new_scene(shard_dir, scene, lock_hash) as stream:
                    for idx, token in enumerate(seq):
                        attempt["sample_token"] = token
                        frame, boxes = predict(model, data, idx, classes, index, scene, smoke["base_seed"])
                        if token in ref_frames:
                            compare_frame(ref_frames[token], frame, ref_predictions[token], boxes)
                        payload = compact(dict(frame=frame, predictions=boxes)) + b"\n"
                        require_space(shard_dir, len(payload) + (1 << 16), reserve)
                        stream.write(payload)
            shard_hashes[scene] = scene_receipt(path, seq, lock_hash)
            scene_files.append((path, seq))
            for record in read_scene(path, seq, lock_hash):
                frame, boxes = record["frame"], record["predictions"]
                token = frame["sample_token"]
                if token in ref_frames:
                    errs = compare_frame(ref_frames[token], frame, ref_predictions[token], boxes)
                    maxima = {k:max(maxima[k], errs[k]) for k in TOL}
                    overlap.add(token)
                for key in ("forward_post_ms", "load_to_gpu_ms", "end_to_end_ms"):
                    timings[key].append(frame[key])
                classes_seen.update(b["detection_name"] for b in boxes)
            attempt["completed_scenes"] = len(scene_files)
            print(f"{len(scene_files)}/150 {scene} {len(seq)} frames", flush=True)
    if len(overlap) != 100 or len(timings["forward_post_ms"]) != 6019:
        raise ValueError("Incomplete smoke overlap or full-val result")
    verified = export_clean(args.output, scene_files, lock_hash, reserve)
    if verified["sample_tokens"] != 6019:
        raise ValueError("Official parser did not return 6019 unique tokens")
    summary = dict(status="completed", planned=6019, completed=6019, failed_frames=0, unattempted=0,
                   scenes=150, arm="Clean", official_metrics_computed=False, lock_sha256=lock_hash,
                   devkit_readback=verified, scene_sha256=shard_hashes, detections_by_class=dict(classes_seen),
                   smoke_overlap=dict(frames=len(overlap), tolerance=TOL, maximum_absolute_difference=maxima),
                   latency_ms={k:dict(mean=np.mean(v), median=np.median(v), p95=np.percentile(v, 95))
                               for k,v in timings.items()})
    summary.update({k:lock[k] for k in ("checkpoint_sha256", "config_sha256", "base_config_sha256",
                                        "effective_config_sha256", "pcdet_source_manifest_sha256", "runner_sha256")})
    freeze_json(args.output / "summary.json", summary)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for flag in ("dataroot", "tools-dir", "checkpoint", "smoke", "output"):
        ap.add_argument("--" + flag, required=True, type=Path)
    ap.add_argument("--metadata", type=Path)
    ap.add_argument("--reserve-gib", type=float, default=2.0)
    args = ap.parse_args()
    if not math.isfinite(args.reserve_gib) or args.reserve_gib < 0:
        ap.error("--reserve-gib must be a finite nonnegative number")
    args.output.mkdir(exist_ok=True, parents=True)
    if not set(p.name for p in args.output.iterdir()).issubset(
            {"worker.lock", "attempts", "scenes", "lock.json", "summary.json", "clean_baseline_results.json"}
            | {p.name for p in args.output.glob(".v5-*")}):
        raise ValueError("Choose a dedicated new output directory or the existing V5 Clean run")
    import fcntl  # Linux worker; the kernel releases the lock on interruption.
    with (args.output / "worker.lock").open("ab") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
        attempts = args.output / "attempts"
        attempts.mkdir(exist_ok=True)
        audit = dict(status="failed", command=sys.argv, completed_scenes=0)
        try:
            run(args, audit)
            audit["status"] = "completed"
        except Exception as exc:
            audit["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            frozen.write_json(attempts / (uuid.uuid4().hex + ".json"), audit)


if __name__ == "__main__":
    main()
