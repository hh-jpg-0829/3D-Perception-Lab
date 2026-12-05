"""Run a frozen OpenPCDet CenterPoint on the first 100 official nuScenes val anchors.

Supply the smoke_anchors.csv emitted by v5_smoke_manifest.py. A standard
dataroot contains samples/, sweeps/ and v1.0-trainval/. --metadata can point
to the metadata directory separately. The runner reads six sensor/pose tables.
The predictor never constructs the devkit's annotation index or opens a GT file.
Run with --help for arguments; one frame can be probed with --limit 1.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import logging
import os
from pathlib import Path, PurePosixPath
import random
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np


PILLAR_CONFIG = "cfgs/nuscenes_models/cbgs_dyn_pp_centerpoint.yaml"
PILLAR_WEIGHT_SHA256 = "955a3e38868b81f6ae74f09f84a774ef002d03484c6a8e1194b147069c0a6c2a"
PILLAR_CONFIG_SHA256 = "8dcfb307e934274ca014e8a7be29040d15a714233979e47aa4ea214b4ed2fb38"
BASE_CONFIG_SHA256 = "a9a561d3da8a05e0537da55c15817b19dd5ff60c968a562d9475bc71094e1036"
CHANNELS = ["x", "y", "z", "intensity", "timestamp"]
VERSION = "v1.0-trainval"
SENSOR_FLAGS = dict(use_lidar=True, use_camera=False, use_radar=False,
                    use_map=False, use_external=False)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def verify_prediction_file(path, expected_counts):
    from importlib.metadata import version
    from nuscenes.eval.common.loaders import load_prediction
    from nuscenes.eval.detection.data_classes import DetectionBox

    boxes, meta = load_prediction(str(path), max_boxes_per_sample=500, box_cls=DetectionBox)
    if set(boxes.sample_tokens) != set(expected_counts) or meta != SENSOR_FLAGS:
        raise ValueError("Official reader returned different sample tokens or sensor flags")
    for token, n in expected_counts.items():
        frame = boxes[token]
        if len(frame) != n or len(frame) > 500 or any(b.sample_token != token for b in frame):
            raise ValueError(f"Official reader box count or box sample_token mismatch for {token}")
    return dict(status="passed", reader="nuscenes.eval.common.loaders.load_prediction",
                devkit_version=version("nuscenes-devkit"), sample_tokens=len(expected_counts),
                boxes=sum(expected_counts.values()), sha256=sha256(path), max_boxes_per_sample=500)


def seed_for_token(token, base):
    return int.from_bytes(hashlib.sha256(f"{base}/{token}".encode()).digest()[:4], "big")


def read_rows(directory, name):
    with (directory / (name + ".json")).open("rb") as stream:
        return json.load(stream)


def keyed(rows):
    index = {}
    for row in rows:
        if row["token"] in index:
            raise ValueError(f"Duplicate token: {row['token']}")
        index[row["token"]] = row
    return index


def lidar_filename(row):
    name = row["filename"]
    folder = "samples" if row["is_key_frame"] else "sweeps"
    parts = PurePosixPath(name).parts
    if (len(parts) != 3 or parts[:2] != (folder, "LIDAR_TOP")
            or "/".join(parts) != name or "\\" in name or not name.endswith(".pcd.bin")):
        raise ValueError(f"Invalid LIDAR_TOP path: {name}")
    return name


class SensorIndex:
    """Minimal get/get_sample_data_path interface for official prediction export."""

    def __init__(self, root, metadata, anchors, val_names):
        self.root = root
        scene_names = {r["token"]: r["name"] for r in read_rows(metadata, "scene")
                       if r["name"] in val_names}
        samples = read_rows(metadata, "sample")
        ordered = sorted((scene_names[r["scene_token"]], r["timestamp"], r["token"])
                         for r in samples if r["scene_token"] in scene_names)
        expected = [(a["scene_name"], int(a["sample_timestamp_us"]), a["sample_token"])
                    for a in anchors]
        if (len(scene_names) != 150 or len(ordered) != 6019 or len(anchors) != 100
                or len(set(t for _, _, t in expected)) != 100 or ordered[:100] != expected):
            raise ValueError("Manifest does not match the first 100 anchors of official full val")
        names = {a["scene_name"] for a in anchors}
        samples = keyed(r for r in samples if scene_names.get(r["scene_token"]) in names)
        cal = keyed(read_rows(metadata, "calibrated_sensor"))
        sensors = keyed(read_rows(metadata, "sensor"))
        lids = {c for c, record in cal.items()
                if sensors[record["sensor_token"]]["channel"] == "LIDAR_TOP"}
        scans = keyed(r for r in read_rows(metadata, "sample_data")
                      if r["sample_token"] in samples and r["calibrated_sensor_token"] in lids)
        for r in scans.values():
            lidar_filename(r)
            if r["is_key_frame"]:
                s = samples[r["sample_token"]]
                if "data" in s:
                    raise ValueError("Repeated keyframe LiDAR record")
                s["data"] = {"LIDAR_TOP": r["token"]}
        poses = {r["ego_pose_token"] for r in scans.values()}
        self.tables = dict(sample=samples, sample_data=scans, calibrated_sensor=cal,
                           sensor=sensors, ego_pose=keyed(r for r in read_rows(metadata, "ego_pose")
                                                        if r["token"] in poses))

    def get(self, table, token):
        return self.tables[table][token]

    def get_sample_data_path(self, token):
        return str(self.root / lidar_filename(self.get("sample_data", token)))


def make_info(index, anchor, pose_matrix):
    token = anchor["sample_token"]
    sample = index.get("sample", token)
    ref = index.get("sample_data", sample["data"]["LIDAR_TOP"])
    if (anchor.get("lidar_timestamp_us") not in (None, "")
            and ref["timestamp"] != int(anchor["lidar_timestamp_us"])):
        raise ValueError(f"Anchor timestamp mismatch for {token}")
    def transform(row, table, field, inverse):
        return pose_matrix(index.get(table, row[field]), inverse)

    ref_from_ego = transform(ref, "calibrated_sensor", "calibrated_sensor_token", True)
    ego_from_global = transform(ref, "ego_pose", "ego_pose_token", True)
    ref_time = ref["timestamp"] * 1e-6
    row = ref
    sweeps = []
    while len(sweeps) < 9:
        if row["prev"]:
            prev = index.get("sample_data", row["prev"])
            prev_scene = index.get("sample", prev["sample_token"])["scene_token"]
            if (prev["next"] != row["token"] or prev["timestamp"] >= row["timestamp"]
                    or prev_scene != sample["scene_token"]):
                raise ValueError("Broken, cross-scene or noncausal LiDAR history")
            matrix = (ref_from_ego @ ego_from_global
                      @ transform(prev, "ego_pose", "ego_pose_token", False)
                      @ transform(prev, "calibrated_sensor", "calibrated_sensor_token", False))
            sweeps.append(dict(lidar_path=lidar_filename(prev), sample_data_token=prev["token"],
                               transform_matrix=matrix, time_lag=ref_time - prev["timestamp"] * 1e-6))
            row = prev
        elif sweeps:
            sweeps.append(sweeps[-1])
        else:
            sweeps.append(dict(lidar_path=lidar_filename(ref), sample_data_token=ref["token"],
                               transform_matrix=None, time_lag=0.0))
    measured = len({ref["token"], *(s["sample_data_token"] for s in sweeps)})
    if (anchor.get("measured_lidar_sweeps") not in (None, "")
            and measured != int(anchor["measured_lidar_sweeps"])):
        raise ValueError(f"Manifest and measured history disagree for {token}")
    return dict(token=token, lidar_path=lidar_filename(ref), sweeps=sweeps,
                measured_lidar_sweeps=measured, lidar_timestamp_us=ref["timestamp"])


def audit_weights(model, disk):
    expected = set(model.state_dict())
    _, loaded = model._load_state_dict(disk, strict=False)  # official spconv layout adaptation
    missing = sorted(expected - loaded.keys())
    extra = sorted(disk.keys() - expected)
    if not missing and not extra:
        model.load_state_dict(loaded, strict=True)
    return dict(expected_count=len(expected), loaded_count=len(loaded), missing=missing,
                extra=extra, loaded_keys=sorted(loaded), valid=not missing and not extra)


def sweep_record(sweep):
    return {key: sweep[key] for key in ("sample_data_token", "lidar_path", "time_lag")}


def audited_dataset(base):
    class SmokeDataset(base):
        def get_sweep(self, sweep_info):
            call = sweep_record(sweep_info)
            self.reader_sweeps.append(call)
            points, times = super().get_sweep(sweep_info)
            call["points_after_ego_filter"] = len(points)
            return points, times

        def get_lidar_with_sweeps(self, index, max_sweeps=1):
            self.reader_sweeps = []
            pts = super().get_lidar_with_sweeps(index, max_sweeps=max_sweeps)
            # Upstream samples positions without replacement. Distinct positions
            # can refer to the same scan where scene-start history is padded.
            planned = self.infos[index]["sweeps"]
            def identity(s):
                return s["sample_data_token"], s["lidar_path"], s["time_lag"]
            if Counter(map(identity, self.reader_sweeps)) != Counter(map(identity, planned)):
                raise ValueError("Actual sweep reads disagree with planned history or padding")
            if (pts.ndim != 2 or pts.shape[1] != 5 or not len(pts)
                    or not np.isfinite(pts).all() or (pts[:, 4] < 0).any()):
                raise ValueError("Invalid [x,y,z,intensity,dt] detector input")
            self.input_shape = list(pts.shape)
            return pts
    return SmokeDataset


def run(args, report, results):
    import torch
    import pcdet
    from easydict import EasyDict
    from nuscenes.utils.geometry_utils import transform_matrix
    from nuscenes.utils.splits import val
    from pyquaternion import Quaternion
    from pcdet.config import cfg_from_yaml_file
    from pcdet.datasets.nuscenes.nuscenes_dataset import NuScenesDataset
    from pcdet.datasets.nuscenes.nuscenes_utils import transform_det_annos_to_nusc_annos
    from pcdet.models import build_network, load_data_to_gpu

    pkg = Path(pcdet.__file__).resolve().parent
    tools_dir = (args.tools_dir or pkg.parent / "tools").resolve()
    config = args.config.resolve() if args.config else tools_dir / PILLAR_CONFIG
    original_cwd = Path.cwd()
    try:
        os.chdir(tools_dir)  # official parser resolves _BASE_CONFIG_ relative to tools/
        cfg = cfg_from_yaml_file(str(config), EasyDict())
    finally:
        os.chdir(original_cwd)
    if (cfg.MODEL.NAME != "CenterPoint" or cfg.DATA_CONFIG.VERSION != VERSION
            or cfg.DATA_CONFIG.MAX_SWEEPS != 10 or cfg.DATA_CONFIG.get("CAMERA_CONFIG")
            or list(cfg.DATA_CONFIG.POINT_FEATURE_ENCODING.used_feature_list) != CHANNELS
            or list(cfg.DATA_CONFIG.POINT_FEATURE_ENCODING.src_feature_list) != CHANNELS):
        raise ValueError("Expected official LiDAR-only, 10-sweep, 5-channel CenterPoint")
    report.update(config=str(config), config_sha256=sha256(config),
                  effective_config_sha256=hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
                  checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=sha256(args.checkpoint),
                  manifest_sha256=sha256(args.anchors), runner_sha256=sha256(Path(__file__)),
                  torch=torch.__version__, cuda_runtime=torch.version.cuda, pcdet_version=pcdet.__version__)
    expected_weight = args.checkpoint_sha256 or PILLAR_WEIGHT_SHA256
    if report["checkpoint_sha256"] != expected_weight.lower():
        raise ValueError("Checkpoint SHA-256 mismatch")
    if expected_weight.lower() == PILLAR_WEIGHT_SHA256:
        if (report["config_sha256"] != PILLAR_CONFIG_SHA256
                or sha256(tools_dir / "cfgs/dataset_configs/nuscenes_dataset.yaml") != BASE_CONFIG_SHA256):
            raise ValueError("Frozen Pillar 0.20 m requires the original two config files")
    elif args.config is None:
        raise ValueError("A different checkpoint requires its explicit --config")
    files = {p.relative_to(pkg).as_posix(): sha256(p) for p in sorted(pkg.rglob("*"))
             if p.is_file() and p.suffix in {".py", ".so", ".pyd"}}
    write_json(args.output / "pcdet_source_hashes.json", files)
    report["pcdet_source_manifest_sha256"] = sha256(args.output / "pcdet_source_hashes.json")
    write_json(args.output / "config_resolved.json", cfg)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    report["gpu"] = torch.cuda.get_device_name()
    with args.anchors.open(encoding="utf8", newline="") as stream:
        anchors = list(csv.DictReader(stream))
    index = SensorIndex(args.dataroot.resolve(), args.metadata or args.dataroot / VERSION, anchors, val)
    targets = anchors[:args.limit]
    infos = [make_info(index, a, lambda rec, inv: transform_matrix(
        rec["translation"], Quaternion(rec["rotation"]), inverse=inv)) for a in targets]
    paths = sorted({i["lidar_path"] for i in infos} |
                   {s["lidar_path"] for i in infos for s in i["sweeps"]})
    for name in paths:
        size = (index.root / name).stat().st_size
        if not size or size % 20:
            raise ValueError(f"Empty or truncated raw LiDAR file: {name} ({size} bytes)")
    report["checked_lidar_files"] = len(paths)

    cfg.DATA_CONFIG.INFO_PATH.test = []  # never open annotated official training/val pickles
    data = audited_dataset(NuScenesDataset)(cfg.DATA_CONFIG, cfg.CLASS_NAMES, training=False,
                                            root_path=index.root, logger=logging.getLogger("v5.smoke"))
    # Upstream appends VERSION to root_path. Here metadata and blobs are siblings.
    data.root_path = index.root
    data.infos = infos
    # The pinned backbone casts the inverse 0.5 stride with the retired np.int
    # alias. For this constructor alone its historical meaning is Python int.
    report["numpy_int_constructor_alias"] = "int" not in vars(np)
    with patch.object(np, "int", int, create=True):
        model = build_network(cfg.MODEL, len(cfg.CLASS_NAMES), data)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    audit = audit_weights(model, checkpoint["model_state"])
    write_json(args.output / "weight_audit.json", audit)
    if not audit["valid"]:
        raise ValueError("Incomplete checkpoint load. See weight_audit.json")
    del checkpoint
    model = model.cuda().eval()
    torch.backends.cudnn.benchmark = False
    with (args.output / "frames.jsonl").open("x", encoding="utf8") as stream, torch.inference_mode():
        for i, anchor in enumerate(targets):
            token = anchor["sample_token"]
            seed = seed_for_token(token, args.seed)
            row = dict(sample_token=token, scene_name=anchor["scene_name"], seed=seed,
                       measured_lidar_sweeps=infos[i]["measured_lidar_sweeps"],
                       lidar_timestamp_us=infos[i]["lidar_timestamp_us"],
                       reference_lidar_path=infos[i]["lidar_path"],
                       planned_sweeps=[sweep_record(s) for s in infos[i]["sweeps"]])
            data.reader_sweeps = []
            try:
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                torch.cuda.synchronize()
                start = perf_counter()
                batch = data.collate_batch([data[i]])
                row["stack_shape"] = data.input_shape
                row["prepared_points_shape"] = list(batch["points"].shape)
                load_data_to_gpu(batch)
                torch.cuda.synchronize()
                loaded = perf_counter()
                pred, _ = model(batch)
                torch.cuda.synchronize()
                infer = perf_counter()
                ann = data.generate_prediction_dicts(batch, pred, cfg.CLASS_NAMES)
                boxes = transform_det_annos_to_nusc_annos(ann, index)["results"][token]
                json.dumps(boxes, allow_nan=False)
                results[token] = boxes
                row.update(boxes=len(boxes), load_to_gpu_ms=1000 * (loaded - start),
                           forward_post_ms=1000 * (infer - loaded),
                           end_to_end_ms=1000 * (perf_counter() - start), status="ok")
            except Exception as exc:
                row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                report["failed_token"] = token
                raise
            finally:
                row["reader_sweeps"] = data.reader_sweeps
                stream.write(json.dumps(row) + "\n")
                stream.flush()
            print(f"{i + 1}/{len(targets)} {token} boxes={len(boxes)}", flush=True)
    report["detections_by_class"] = dict(Counter(box["detection_name"] for frame in results.values()
                                                 for box in frame))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataroot", type=Path, required=True)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--anchors", type=Path, required=True)
    parser.add_argument("--tools-dir", type=Path, help="OpenPCDet sources' tools directory")
    parser.add_argument("--config", type=Path, help="Defaults to official dynamic Pillar 0.2 m")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", help="Default is the frozen official 0.20 m Pillar SHA-256")
    parser.add_argument("--output", type=Path, required=True, help="New directory, never overwritten")
    parser.add_argument("--limit", type=int, default=100, choices=range(1, 101), metavar="1..100")
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(stage="100-frame smoke", status="running", planned=args.limit,
                  official_metrics_computed=False, base_seed=args.seed, command=sys.argv,
                  devkit_readback=dict(status="not_run"))
    prediction_file = args.output / "smoke_predictions.json"
    results = {}
    try:
        run(args, report, results)
        if len(results) != args.limit:
            raise ValueError("Inference returned a different number of tokens than requested")
        write_json(prediction_file, dict(meta=SENSOR_FLAGS, results=results))
        report["devkit_readback"] = dict(status="failed")
        report["devkit_readback"] = verify_prediction_file(
            prediction_file, {token: len(boxes) for token, boxes in results.items()})
        report["status"] = "completed"
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["completed"] = len(results)
        report["failed_frames"] = int("failed_token" in report)
        report["unattempted"] = args.limit - report["completed"] - report["failed_frames"]
        write_json(args.output / "summary.json", report)
        if not prediction_file.exists():
            write_json(prediction_file, dict(meta=SENSOR_FLAGS, results=results))


if __name__ == "__main__":
    main()
