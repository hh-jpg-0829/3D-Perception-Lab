"""Score a finished clean CenterPoint full-val run in a separate devkit process."""
import argparse
from collections import Counter
from decimal import Decimal
import hashlib
from importlib.metadata import distribution, version
import json
import math
from pathlib import Path
import subprocess
import sys

if __package__:
    from .v5_centerpoint_smoke import BASE_CONFIG_SHA256, PILLAR_CONFIG_SHA256, PILLAR_WEIGHT_SHA256, SENSOR_FLAGS, sha256
    from .v5_smoke_manifest import load_split
else:
    from v5_centerpoint_smoke import BASE_CONFIG_SHA256, PILLAR_CONFIG_SHA256, PILLAR_WEIGHT_SHA256, SENSOR_FLAGS, sha256
    from v5_smoke_manifest import load_split


REFERENCE = {"mAP": Decimal("50.03"), "NDS": Decimal("60.70")}
SOURCE = "https://github.com/open-mmlab/OpenPCDet/tree/2cb28fd#nuscenes-3d-object-detection-baselines"
CLASSES = set("barrier bicycle bus car construction_vehicle motorcycle pedestrian traffic_cone trailer truck".split())
TP_NAMES = dict(trans_err="mATE", scale_err="mASE", orient_err="mAOE", vel_err="mAVE", attr_err="mAAE")
N_VAL, N_SCENES = 6019, 150


def unique_keys(pairs):
    out = dict(pairs)
    if len(pairs) != len(out):
        raise ValueError("Duplicate key in JSON object")
    return out


def expected_tokens(meta, names):
    scene_rows = json.loads((meta/"scene.json").read_bytes())
    scene_names = {r["token"]: r["name"] for r in scene_rows if r["name"] in names}
    if len(scene_names) != N_SCENES or set(scene_names.values()) != set(names):
        raise ValueError("Official val scenes missing or duplicated in scene.json")
    selected = {}
    for r in json.loads((meta/"sample.json").read_bytes()):
        if r["scene_token"] in scene_names:
            if r["token"] in selected:
                raise ValueError("Duplicate sample token in val metadata")
            selected[r["token"]] = scene_names[r["scene_token"]]
    if len(selected) != N_VAL or set(selected.values()) != set(names):
        raise ValueError("Full split must contain 6019 sample tokens across all 150 scenes")
    return selected


def validate_receipt(receipt, config, dataset_config, checkpoint, prediction_sha):
    if (receipt.get("status") != "completed" or receipt.get("planned") != N_VAL
            or receipt.get("completed") != N_VAL or receipt.get("scenes") != N_SCENES
            or receipt.get("failed_frames") != 0 or receipt.get("unattempted") != 0):
        raise ValueError("Full clean inference is incomplete or contains failed frames")
    readback = receipt["devkit_readback"]
    if readback["status"] != "passed" or readback["sha256"] != prediction_sha:
        raise ValueError("Prediction file differs from completed devkit readback")
    if receipt["smoke_overlap"]["frames"] != 100:
        raise ValueError("Missing 100-frame smoke overlap check")
    for path, field, frozen in [(config, "config_sha256", PILLAR_CONFIG_SHA256),
                                (dataset_config, "base_config_sha256", BASE_CONFIG_SHA256),
                                (checkpoint, "checkpoint_sha256", PILLAR_WEIGHT_SHA256)]:
        if receipt[field] != frozen or sha256(path) != frozen:
            raise ValueError(f"{field} mismatch for frozen OpenPCDet dynamic Pillar 0.20 m")


def validate_predictions(raw, expected):
    pred = json.loads(raw, object_pairs_hook=unique_keys)
    if pred["meta"] != SENSOR_FLAGS:
        raise ValueError("Expected clean LiDAR-only model sensor flags")
    results = pred["results"]
    if not isinstance(results, dict):
        raise ValueError("Expected per-sample results dictionary")
    if set(results) != set(expected):
        raise ValueError(f"Sample tokens differ: missing={len(set(expected)-set(results))}, "
                         f"unexpected={len(set(results)-set(expected))}")
    counts = Counter()
    for token, boxes in results.items():
        if not isinstance(boxes, list) or len(boxes) > 500:
            raise ValueError(f"Expected at most 500 boxes for {token}")
        for b in boxes:
            if b["sample_token"] != token or b["detection_name"] not in CLASSES:
                raise ValueError(f"Box token or class mismatch for {token}")
            if not 0 <= b["detection_score"] <= 1:
                raise ValueError(f"Invalid score for {token}")
            for name, size in (("translation", 3), ("rotation", 4), ("size", 3), ("velocity", 2)):
                v = b[name]
                if len(v) != size or not all(map(math.isfinite, v)):
                    raise ValueError(f"Invalid {name} for {token}")
            if min(b["size"]) <= 0 or abs(math.hypot(*b["rotation"])-1) > 1e-4:
                raise ValueError(f"Invalid size or quaternion for {token}")
            counts[b["detection_name"]] += 1
    return dict(samples=len(results), scenes=len(set(expected.values())), boxes=sum(counts.values()),
                empty_samples=sum(not boxes for boxes in results.values()), boxes_by_class=dict(counts))


def compact_metrics(metrics):
    aps = metrics["mean_dist_aps"]
    if set(aps) != CLASSES or not all(0 <= v <= 1 for v in aps.values()):
        raise ValueError("Expected ten per-class AP fractions from official devkit")
    tp_errors = {name: metrics["tp_errors"][k] for k, name in TP_NAMES.items()}
    if not all(math.isfinite(x) and x >= 0 for x in tp_errors.values()):
        raise ValueError("Invalid aggregate TP error from official devkit")
    fractions = dict(mAP=metrics["mean_ap"], NDS=metrics["nd_score"])
    if not all(0 <= v <= 1 for v in fractions.values()):
        raise ValueError("mAP and NDS must be devkit fractions in [0, 1]")
    deltas = {k: Decimal(str(v))*100 - REFERENCE[k] for k, v in fractions.items()}
    return dict(official_fractions=fractions, official_tp_errors=tp_errors, class_ap_fraction=aps,
                reference_percent={k: float(v) for k, v in REFERENCE.items()},
                signed_delta_pp={k: float(v) for k, v in deltas.items()}, tolerance_pp=1.0,
                admit_next_stage=all(abs(v) <= 1 for v in deltas.values()))


def official_eval(root, predictions, output):
    # Spawn-only CLI branch. This is the only function that constructs the devkit
    # index, which opens annotations. No prediction module is run by this worker.
    from nuscenes import NuScenes
    from nuscenes.eval.common.config import config_factory
    from nuscenes.eval.detection.evaluate import DetectionEval

    nusc = NuScenes(version="v1.0-trainval", dataroot=str(root), verbose=False)
    evaluator = DetectionEval(nusc, config_factory("detection_cvpr_2019"), str(predictions),
                              "val", output_dir=str(output), verbose=True)
    evaluator.main(plot_examples=0, render_curves=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataroot", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path, help="Finished clean_baseline_results.json")
    parser.add_argument("--inference-summary", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path, help="Frozen cbgs_dyn_pp_centerpoint.yaml")
    parser.add_argument("--dataset-config", required=True, type=Path, help="Frozen nuscenes_dataset.yaml")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--val-scenes", type=Path, help="Optional official splits.py or frozen name list")
    parser.add_argument("--output", required=True, type=Path, help="New, separate scoring directory")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(status="failed", admit_next_stage=False, reference_source=SOURCE,
                  model="OpenPCDet dynamic Pillar 0.20 m CenterPoint", eval_config="detection_cvpr_2019")
    try:
        receipt = json.loads(args.inference_summary.read_bytes(), object_pairs_hook=unique_keys)
        raw = args.predictions.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        validate_receipt(receipt, args.config, args.dataset_config, args.checkpoint, digest)
        split_file = args.val_scenes or distribution("nuscenes-devkit").locate_file("nuscenes/utils/splits.py")
        expected = expected_tokens(args.dataroot/"v1.0-trainval", load_split(split_file))
        report.update(validate_predictions(raw, expected))
        # Give the devkit an immutable-by-workflow copy of the exact bytes just validated.
        snapshot = args.output/"evaluated_predictions.json"
        with snapshot.open("xb") as f:
            f.write(raw)
        del raw
        report.update(predictions_sha256=digest, inference_summary_sha256=sha256(args.inference_summary),
                      config_sha256=PILLAR_CONFIG_SHA256, base_config_sha256=BASE_CONFIG_SHA256,
                      checkpoint_sha256=PILLAR_WEIGHT_SHA256, devkit_version=version("nuscenes-devkit"))
        official = args.output/"official"
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "_devkit_worker",
                   str(args.dataroot.resolve()), str(snapshot.resolve()), str(official.resolve())]
        with (args.output/"official_eval.log").open("x", encoding="utf-8") as f:
            subprocess.run(command, check=True, stdout=f, stderr=subprocess.STDOUT)
        metrics = json.loads((official/"metrics_summary.json").read_bytes())
        report.update(compact_metrics(metrics), status="scored", official_raw_summary="official/metrics_summary.json",
                      official_raw_details="official/metrics_details.json")
    except (KeyError, TypeError, OSError, ValueError, subprocess.SubprocessError, ImportError) as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    (args.output/"clean_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(report, allow_nan=False))
    return 0 if report["admit_next_stage"] else 2 if report["status"] == "scored" else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["_devkit_worker"]:
        official_eval(*(Path(x) for x in sys.argv[2:]))
    else:
        raise SystemExit(main())
