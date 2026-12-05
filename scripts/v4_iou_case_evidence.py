"""Compare the captured native 000089 trace against the repaired and reference overlaps."""

import argparse
import difflib
import hashlib
import json
from pathlib import Path

import numpy as np

from v4_iou_properties import measure, rigid, slice_reference


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace", required=True, type=Path)
    p.add_argument("--upstream", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    trace = json.loads(args.trace.read_text(encoding="utf8"))
    expected = trace["versions"]["official_source"]["rotate_iou.py"]
    if hashlib.sha256(args.upstream.read_bytes()).hexdigest() != expected:
        p.error("upstream source differs from the version traced on the GPU")
    a, b = np.asarray(trace["gt"]), np.asarray(trace["prediction"])
    rows = []
    for case in trace["cases"]:
        shift = np.array([case["dx"], 0., case["dz"]])
        ac, bc = rigid(a, 0, shift), rigid(b, 0, shift)
        repaired = measure(ac, bc)
        reference = slice_reference(ac, bc)
        np.testing.assert_allclose(repaired, reference, atol=2e-14, rtol=0.)
        corners = np.array(case["pred_corners"])
        vertex = np.array(case["gt_corners"])[2]
        ab = corners[1] - corners[0]
        ad = corners[3] - corners[0]
        ap = vertex - corners[0]
        # Re-evaluate the native dot-product membership with double arithmetic
        # but on corners already rounded by the CUDA generator.
        margins = [ab@ap, ab@ab-ab@ap, ad@ap, ad@ad-ad@ap]
        rows.append(dict(dx=case["dx"], dz=case["dz"], native_count=case["count"],
                         native_area=case["area"], native_bev=case["iou_bev"],
                         native_3d=case["iou_3d"], fixed_bev=repaired[0], fixed_3d=repaired[1],
                         reference_bev=reference[0], reference_3d=reference[1],
                         native_gt_corner2_inside=case["gt_vertices_inside"][2],
                         double_dot_margins_from_rounded_corners=margins,
                         edge_crossing_count=int(np.sum(case["edge_crossings"]))))
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out/"before_after.json").open("x", encoding="utf8") as f:
        json.dump(rows, f, indent=2)
    fixed = Path(__file__).resolve().parents[1]/"src/perception_lab/evaluation/rotated_iou.py"
    diff = difflib.unified_diff(args.upstream.read_text(encoding="utf8").splitlines(keepends=True),
        fixed.read_text(encoding="utf8").splitlines(keepends=True),
        fromfile="frozen_OpenPCDet/kitti_object_eval_python/rotate_iou.py",
        tofile="project/src/perception_lab/evaluation/rotated_iou.py")
    with (args.out/"overlap_backend_before_after.diff").open("x", encoding="utf8", newline="") as f:
        f.writelines(diff)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
