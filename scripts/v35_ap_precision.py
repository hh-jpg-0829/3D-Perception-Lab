"""Replay the immutable Object-val inputs and save OpenPCDet's public PR_detail_dict."""
import argparse
import csv
import json
import os
from pathlib import Path
import pickle
import tempfile

from v35_ap_score import CLASSES, DIFFICULTIES, configure, sha, write_csv


def export_curves(evaluator, gt, dt, out, score_rows):
    import numpy as np
    details = {}
    official_text, scored = evaluator.get_official_eval_result(gt,dt,CLASSES,PR_detail_dict=details)
    shape = (3,3,2,41)
    for key, arr in details.items():
        if arr.shape != shape or not np.all(np.isfinite(arr)):
            raise ValueError(f"Unexpected {key} curve")
    if not {"bev","3d","bbox"}.issubset(details):
        raise RuntimeError("Incomplete native PR detail dictionary")
    thresholds = {
        "bbox":[[.7,.5,.5],[.7,.5,.5]], "aos":[[.7,.5,.5],[.7,.5,.5]],
        "bev":[[.7,.5,.5],[.5,.25,.25]], "3d":[[.7,.5,.5],[.5,.25,.25]]}
    rows = []
    for metric, curve in details.items():
        for ci, cls in enumerate(CLASSES):
            for di, difficulty in enumerate(DIFFICULTIES):
                for group in range(2):
                    for i, precision in enumerate(curve[ci,di,group]):
                        rows.append(dict(metric=metric, category=cls, difficulty=difficulty, overlap_set=group,
                            overlap_threshold=thresholds[metric][group][ci], sample_index=i,
                            nominal_recall_grid=i/40., native_value=precision))
    max_diff = 0.
    for item in score_rows:
        key, cls, diff = item["metric"], item["category"], item["difficulty"]
        derived = 100 * np.mean(details[key][CLASSES.index(cls),DIFFICULTIES.index(diff),0,1:])
        expected = float(item["ap_r40_percent"])
        official = float(scored[f"{cls}_{key}/{diff}_R40"])
        max_diff = max(max_diff,abs(derived-expected),abs(official-expected))
    if len(score_rows)!=18 or max_diff > 1.e-9:
        raise ValueError("PR curves failed to reproduce the original whole-validation scores")
    np.savez_compressed(out/"official_pr.npz",**details)
    write_csv(out/"precision_rows.csv",rows)
    (out/"axes.json").write_text(json.dumps(dict(axes=["class","difficulty","overlap_set","sample_index"],
        classes=CLASSES,difficulties=DIFFICULTIES,overlap_threshold_by_metric_set_class=thresholds,
        sample_index="0..40; nominal recall grid i/40. Native precision envelopes, not exact achieved recall.",
        r40="100 * mean(precision[class, difficulty, strict overlap set 0, 1:41])",
        aos="Native orientation envelope (not a precision array)."),indent=2),encoding="utf8")
    return official_text, dict(native_shapes={k:list(v.shape) for k,v in details.items()},
        passing_strict_ap_checks=18, max_ap_abs_diff_percent=max_diff, csv_rows=len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheels",type=Path,required=True)
    parser.add_argument("--frozen",type=Path,required=True,help="Completed primary Object-val score directory")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    src=Path(os.environ.get("OPENPCDET_ROOT", Path(__file__).resolve().parents[1] / "external/OpenPCDet")) / "pcdet/datasets/kitti/kitti_object_eval_python"
    receipt=json.loads((args.frozen/"receipt.json").read_bytes())
    if receipt["input_kind"]!="real_object_validation" or receipt["frames"]!=3769:
        raise RuntimeError("Need completed official validation scoring first")
    args.out.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="perception-v35-pr-") as temp:
        evaluator, env = configure(args.wheels,src,Path(temp))
        from kitti_object_eval_python.kitti_common import get_label_anno
        export=Path(receipt["predictions"])
        if sha(export)!=receipt["prediction_sha256"]:
            raise ValueError("Detector export changed")
        with export.open("rb") as stream:
            det=pickle.load(stream)
        with (args.frozen/"frames_and_difficulties.csv").open() as stream:
            frames=list(csv.DictReader(stream))
        ids=[line["frame"] for line in frames]
        if ids != [x["frame_id"] for x in det] or len(ids)!=3769:
            raise ValueError("Prediction order changed")
        ground=[]
        for row in frames:
            path=Path(receipt["gt_root"])/(row["frame"]+".txt")
            if sha(path)!=row["gt_sha256"]:
                raise ValueError(f"Changed GT frame {row['frame']}")
            ground.append(get_label_anno(path))
        with (args.frozen/"ap_r40.csv").open() as stream:
            reference=list(csv.DictReader(stream))
        text, counts=export_curves(evaluator,ground,det,args.out,reference)
        if text != (args.frozen/"object_val_official.txt").read_text():
            raise ValueError("Printed official report differs from first run")
        (args.out/"receipt.json").write_text(json.dumps(dict(**env,**counts,
            gt_frames=len(frames), fully_matched_report=True, predictions_sha256=receipt["prediction_sha256"],
            original_report_sha256=sha(args.frozen/"object_val_official.txt"), arrays_sha256=sha(args.out/"official_pr.npz"),
            code_sha256=sha(Path(__file__))),indent=2),encoding="utf8")
        print(counts,flush=True)


if __name__=="__main__":
    main()
