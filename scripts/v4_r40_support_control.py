"""CPU control of finite-GT support in the frozen KITTI R40 implementation.

Perfect 2D boxes avoid GPU kernels; official eval_class threshold sampling and
get_mAP_R40 are shared with the 3D and BEV metrics. No sensor predictions are
used as controls. The only real-data inputs are the three Moderate GT counts
already measured on the 120-image selection.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from zipfile import ZipFile


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def run(args):
    # Prevent the import-time CUDA decorators from accessing the GPU used for
    # the detector. 2D perfect-box matching itself uses only the CPU.
    os.environ["NUMBA_ENABLE_CUDASIM"] = "1"
    os.environ["NUMBA_DISABLE_JIT"] = "1"
    inputs = json.loads((args.ap_environment/"object_val_freeze.json").read_text())
    counts = json.loads(args.audit.read_text())["eligible_moderate_gt"]
    out = []
    with tempfile.TemporaryDirectory(prefix="r40_control_") as temp:
        for name, expected in inputs["wheel_sha256"].items():
            path = args.ap_environment/"wheels"/name
            if file_sha(path) != expected:
                raise ValueError("changed evaluator dependency")
            with ZipFile(path) as z:
                z.extractall(temp)
        sys.path[:0] = [temp, str(args.source.parent)]
        from kitti_object_eval_python import eval as evaluator
        import numpy as np
        for idx, category in enumerate(("Car","Pedestrian","Cyclist")):
            n = counts[category]
            sample = dict(name=np.array([category]), bbox=np.array([[0.,0.,80.,80.]]),
                          alpha=np.array([0.]), dimensions=np.array([[4.,2.,2.]]),
                          location=np.array([[0.,1.,20.]]), rotation_y=np.array([0.]),
                          score=np.array([1.]), truncated=np.array([0.]), occluded=np.array([0]))
            gt = [sample]*n
            detections = [dict(sample,score=np.array([.99-.49*i/max(1,n-1)])) for i in range(n)]
            overlaps = np.array([[[.7,.5,.5]]*3])
            results = evaluator.eval_class(gt,detections,[idx],[1],0,overlaps,num_parts=1)
            precision = results["precision"]
            percent = float(evaluator.get_mAP_R40(precision).item())
            expected = 100 * min(n-1,40) / 40
            if not np.isclose(percent, expected):
                raise ValueError(f"{category}: observed {percent}, expected {expected}")
            out.append(dict(category=category,gt=n,perfect_predictions=n,precision_slots_filled=int(np.count_nonzero(precision)),
                            max_r40_percent=percent,precision_slots_total=41))
    payload = dict(source=str(args.source), source_sha256=file_sha(args.source/"eval.py"),
                   type="Synthetic 2D perfect-box control with shared frozen R40 integration",
                   external_real_inputs="Only category support counts from 120 Object validation frames",
                   samples=out,argv=sys.argv)
    with args.out.open("x",encoding="utf8") as f:
        json.dump(payload,f,indent=2)
    print(json.dumps(out))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ap-environment",type=Path,required=True)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--audit",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    run(parser.parse_args())
