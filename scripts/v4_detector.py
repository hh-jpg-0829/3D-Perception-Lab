"""Paired corruption/recovery PointPillars comparison on frozen KITTI Object validation IDs."""
import argparse
import csv
import json
import os
from pathlib import Path
import pickle
import shutil
import sys
from time import perf_counter

import numpy as np
from PIL import Image

from v35_detect_run import MODEL, SPLIT, YAMLS, now, paths_for_frame, sha


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/v4_detector.json"
P40 = Path(os.environ.get("PERCEPTION_STORE", Path(__file__).resolve().parents[1]))
SOURCE = Path(os.environ.get("OPENPCDET_ROOT", Path(__file__).resolve().parents[1] / "external/OpenPCDet"))
OLD = P40 / "outputs/v35_20261129/object_infer/run"
CHECKPOINT = P40 / "outputs/v34_round_20261129_b/pointpillars/official_model.download"
TRAIN = P40 / "data/kitti_object_val_v35/training"


def subset_ids(ids, sample_count):
    if not 1 <= sample_count <= len(ids) or len(ids) != len(set(ids)):
        raise ValueError("Need unique validation IDs and a supported positive count")
    return [ids[i * len(ids) // sample_count] for i in range(sample_count)]


def branches(config):
    return [(condition, method) for condition in config["conditions"]
            for method in (config["clean_methods"] if condition == "clean" else config["methods"])]


def dump_json(path, obj):
    with path.open("x", encoding="utf8") as stream:
        json.dump(obj, stream, indent=2)


def dump_csv(path, rows):
    with path.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def dump_annotations(path, predictions):
    with path.open("xb") as stream:
        pickle.dump(predictions, stream, protocol=4)


def initialize_model(source=SOURCE, training=TRAIN, checkpoint=CHECKPOINT):
    import pcdet
    import torch
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets import DatasetTemplate
    from pcdet.models import build_network

    if not Path(pcdet.__file__).resolve().is_relative_to(source):
        raise RuntimeError("Unexpected OpenPCDet source")
    os.chdir(source / "tools")
    cfg_from_yaml_file("cfgs/kitti_models/pointpillar.yaml", cfg)
    dataset = DatasetTemplate(dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES,
                              training=False, root_path=training.parent)
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu")["model_state"], strict=True)
    if (not cfg.DATA_CONFIG.FOV_POINTS_ONLY or list(cfg.CLASS_NAMES) != ["Car", "Pedestrian", "Cyclist"]
            or cfg.MODEL.POST_PROCESSING.SCORE_THRESH != 0.1):
        raise RuntimeError("Unexpected model class, FOV or score settings")
    return cfg, dataset, model.cuda().eval()


def freeze(out, config, *, source=SOURCE, training=TRAIN, checkpoint=CHECKPOINT):
    from perception_lab.robustness import v4_pairs, v4_recovery
    pinned = {checkpoint: MODEL, source/"data/kitti/ImageSets/val.txt": SPLIT}
    pinned.update({source/"tools"/name: digest for name, digest in YAMLS.items()})
    for path, digest in pinned.items():
        if sha(path) != digest:
            raise ValueError(f"Historical input changed: {path}")
    split = (source/"data/kitti/ImageSets/val.txt").read_text().splitlines()
    if len(split) != config["population"]:
        raise ValueError("Unexpected validation split size")
    ids = subset_ids(split, config["sample_count"])
    files = [CONFIG, Path(__file__), Path(v4_pairs.__file__), Path(v4_recovery.__file__),
             ROOT/"configs/v4_conditions.json", ROOT/"configs/v4_recovery.json",
             ROOT/"src/perception_lab/pointcloud/kitti.py", ROOT/"src/perception_lab/pointcloud/processing.py",
             ROOT/"scripts/v4_detector_score.py",
             ROOT/"scripts/v35_detect_run.py", ROOT/"scripts/v35_ap_score.py"]
    mode = {str(path.resolve()): sha(path) for path in files}
    rows = []
    for i, stem in enumerate(ids):
        row = dict(frame=stem, split_index=i * len(split) // len(ids), smoke=i < config["smoke_count"])
        for kind, path in paths_for_frame(training, stem).items():
            row[kind + "_sha256"] = sha(path)
        rows.append(row)
    out.mkdir(exist_ok=False, parents=True)
    for path in files:
        copy = out/"source"/path.resolve().relative_to(ROOT)
        copy.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, copy)
        if sha(copy) != mode[str(path.resolve())]:
            raise ValueError(f"Frozen snapshot differs: {copy}")
    dump_csv(out/"manifest.csv", rows)
    dump_json(out/"freeze.json", dict(utc=now(), cfg=config, all_ids=ids, model_files={str(k):v for k,v in pinned.items()},
                                     code=mode, manifest_sha256=sha(out/"manifest.csv"), argv=sys.argv))
    return ids


def infer(scan, stem, shape, calib, cfg, dataset, model):
    import torch
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    from pcdet.models import load_data_to_gpu
    start = perf_counter()
    visible = KittiDataset.get_fov_flag(calib.lidar_to_rect(scan[:, :3]), shape, calib)
    sample = dataset.prepare_data(data_dict=dict(points=scan[visible], frame_id=stem, calib=calib))
    sample["image_shape"] = shape
    batch = dataset.collate_batch([sample])
    load_data_to_gpu(batch)
    torch.cuda.synchronize()
    ready = perf_counter()
    pred, _ = model(batch)
    torch.cuda.synchronize()
    model_end = perf_counter()
    anno = KittiDataset.generate_prediction_dicts(batch, pred, cfg.CLASS_NAMES)[0]
    for field in ("boxes_lidar", "score", "bbox", "location", "dimensions", "rotation_y"):
        if not np.isfinite(anno[field]).all():
            raise ValueError(f"Nonfinite {field}")
    return anno, dict(fov_points=int(visible.sum()), prep_h2d_ms=1000*(ready-start),
                      model_nms_ms=1000*(model_end-ready), detector_ms=1000*(perf_counter()-start))


def run(out, *, source=SOURCE, training=TRAIN, checkpoint=CHECKPOINT, clean_reference=OLD,
        sample_count=None):
    import torch
    from pcdet.utils.calibration_kitti import Calibration
    from perception_lab.robustness.v4_pairs import corrupt_scan
    from perception_lab.robustness.v4_recovery import recover_scan

    config = json.loads(CONFIG.read_bytes())
    if sample_count is not None:
        config.update(sample_count=sample_count, smoke_count=min(config["smoke_count"], sample_count),
                      sample_rule="floor(i * population / sample_count), author validation file order",
                      stopping="Replay requested sample once; smoke subset is nested.")
    ids = freeze(out, config, source=source, training=training, checkpoint=checkpoint)
    cfg, dataset, model = initialize_model(source, training, checkpoint)
    print(now(), torch.cuda.get_device_name(), "frozen", len(ids), "frames", len(branches(config)), "branches", flush=True)
    dump_json(out/"environment.json", dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
              numpy=np.__version__, cuda=torch.version.cuda, nms=dict(cfg.MODEL.POST_PROCESSING.NMS_CONFIG)))
    ledger, clean_checks = [], []
    predictions = {branch: [] for branch in branches(config)}
    counts = config["smoke_count"]
    with torch.inference_mode():
        for i, stem in enumerate(ids):
            frame_dir = out/"observations"/stem
            frame_dir.mkdir(parents=True)
            paths = paths_for_frame(training, stem)
            read_from = perf_counter()
            scan = np.fromfile(paths["velodyne"], dtype="<f4").reshape(-1, 4)
            with Image.open(paths["image_2"]) as im:
                shape = np.array([im.height, im.width], dtype=np.int32)
            calib = Calibration(str(paths["calib"]))
            read_ms = (perf_counter()-read_from)*1000
            if not len(scan) or not np.isfinite(scan).all():
                raise ValueError(f"Invalid scan {stem}")
            frame_results = {}
            for condition in config["conditions"]:
                start = perf_counter()
                pair = corrupt_scan(scan, condition, seed=config["seed_base"]+int(stem))
                corruption_ms = (perf_counter()-start)*1000
                dump_json(frame_dir/(condition+".json"), pair.metadata)
                np.savez_compressed(frame_dir/(condition+".npz"), source_index=pair.source_index,
                                    deleted_indices=pair.deleted_indices, added_indices=pair.added_indices,
                                    changed_indices=pair.changed_indices,
                                    changed_points=pair.points[pair.changed_indices], added_points=pair.points[pair.added_indices])
                for method in (config["clean_methods"] if condition == "clean" else config["methods"]):
                    row = dict(frame=stem, condition=condition, method=method, status="failed", error="",
                               original_points=len(scan), corrupted_points=len(pair.points),
                               read_ms=read_ms, simulated_corruption_ms=corruption_ms)
                    try:
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        start = perf_counter()
                        result = recover_scan(pair.points, method)
                        recovery_ms = (perf_counter()-start)*1000
                        anno, times = infer(result.points, stem, shape, calib, cfg, dataset, model)
                        row.update(**times, recovery_ms=recovery_ms, output_points=len(result.points),
                                   generated=int((result.input_index < 0).sum()),
                                   e2e_ms=read_ms+recovery_ms+times["detector_ms"], detections=len(anno["name"]),
                                   peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                   peak_reserved_bytes=torch.cuda.max_memory_reserved())
                        if method != "no_processing":
                            np.savez_compressed(frame_dir/(condition+"_"+method+".npz"), input_index=result.input_index,
                                                generated_points=result.points[result.input_index < 0])
                        frame_results[condition+"_"+method] = anno
                        predictions[(condition, method)].append(anno)
                        if condition == "clean":
                            with (clean_reference/"per_frame"/(stem+".pkl")).open("rb") as f:
                                reference = pickle.load(f)
                            exact = all(np.array_equal(anno[k], reference[k]) for k in anno)
                            clean_checks.append(dict(frame=stem, exact_all_fields=exact,
                                                boxes=len(anno["score"]), archived_boxes=len(reference["score"])))
                        row["status"] = "ok"
                    except (OSError, RuntimeError, ValueError, IndexError) as exc:
                        row["error"] = repr(exc)
                        print(now(), stem, condition, method, "FAILED", repr(exc), flush=True)
                    ledger.append(row)
            dump_annotations(frame_dir/"predictions.pkl", frame_results)
            keys = list(dict.fromkeys(k for r in ledger[-len(predictions):] for k in r))
            dump_csv(frame_dir/"latency.csv", [{k:r.get(k,"") for k in keys} for r in ledger[-len(predictions):]])
            if i+1 == counts:
                dump_json(out/"smoke.json", dict(frame_ids=ids[:counts], branches=len(predictions),
                          predictions_attempted=len(ledger), failed=sum(r["status"]!="ok" for r in ledger)))
            if (i+1) % 10 == 0 or i+1 in (1, counts):
                print(now(), "finished", i+1, "/", len(ids), flush=True)
    keys = list(dict.fromkeys(k for r in ledger for k in r))
    dump_csv(out/"frames.csv", [{k:r.get(k,"") for k in keys} for r in ledger])
    dump_csv(out/"clean_parity.csv", clean_checks)
    for (condition, method), annos in predictions.items():
        if [a["frame_id"] for a in annos] == ids:
            dump_annotations(out/(condition+"_"+method+".pkl"), annos)
    dump_json(out/"complete.json", dict(end=now(), frames=len(ids), branches=len(predictions),
              failures=sum(r["status"]!="ok" for r in ledger), clean_exact=sum(x["exact_all_fields"] for x in clean_checks)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sample-count", type=int)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--training", type=Path, default=TRAIN)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--clean-reference", type=Path, default=OLD)
    args = parser.parse_args()
    run(args.out.resolve(), sample_count=args.sample_count, source=args.source.resolve(),
        training=args.training.resolve(), checkpoint=args.checkpoint.resolve(),
        clean_reference=args.clean_reference.resolve())
