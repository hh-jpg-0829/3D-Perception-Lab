"""Run frozen OpenPCDet KITTI R40 controls or score local Object-val predictions in WSL."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
from time import perf_counter
from zipfile import ZipFile


SOURCE_SHA = {"eval.py":"d9260a41f68083d685fc43fecac1c417b14a1bc53df4915a46b2924f3a6a3c64",
              "rotate_iou.py":"d9b2820b5be5d15ee7233147643134c5d73eff129c773aef4b59ce73a8ecd7f4",
              "kitti_common.py":"38255af58ff703ceb7ad78ddc687e115a754287dbb02e0de9780f1ddf5d950a8"}
WHEEL_SHA = {"llvmlite":"c0143a5ef336da14deaa8ec26c5449ad5b6a2b564df82fcef4be040b9cacfea9",
             "numba":"5b1bb509d01f23d70325d3a5a0e237cbc9544dd50e50588bc581ba860c213546",
             "numpy":"fd83c01228a688733f1ded5201c678f0c53ecc1006ffbc404db9f7a899ac6249"}
CLASSES = ("Car","Pedestrian","Cyclist")
DIFFICULTIES = ("easy","moderate","hard")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def configure(wheels, source, unpack_to):
    expected = {"llvmlite":"0.44.0","numba":"0.61.2","numpy":"2.2.6"}
    recorded = {}
    for package, version in expected.items():
        paths = list(wheels.glob(f"{package}-{version}-cp312-cp312-*.whl"))
        if len(paths) != 1:
            raise ValueError(f"Need exactly one Linux Python 3.12 wheel for {package} {version}")
        recorded[paths[0].name] = sha(paths[0])
        if recorded[paths[0].name] != WHEEL_SHA[package]:
            raise ValueError(f"Changed wheel {paths[0].name}")
        with ZipFile(paths[0]) as wheel:
            wheel.extractall(unpack_to)
    sys.path[:0] = [str(unpack_to),str(source.parent)]
    for filename, value in SOURCE_SHA.items():
        if sha(source/filename) != value:
            raise ValueError(f"Original evaluator changed: {filename}")
    from numba import cuda
    import llvmlite
    import numba
    import numpy as np
    if (numba.__version__,llvmlite.__version__,np.__version__) != ("0.61.2","0.44.0","2.2.6"):
        raise RuntimeError("Sidecar version mismatch")
    device = cuda.get_current_device()
    if cuda.config.ENABLE_CUDASIM or device.compute_capability != (12,0):
        raise RuntimeError("Expected actual SM 12.0 GPU")
    from kitti_object_eval_python import eval as evaluator, rotate_iou
    if Path(evaluator.__file__).resolve() != (source/"eval.py").resolve():
        raise RuntimeError("Unexpected evaluator import")
    # Analytic intersection for a 4 x 2 rectangle and the same rectangle rotated by 90 degrees.
    boxes = np.array([[0.,0.,4.,2.,0.]],dtype=np.float32)
    perpendicular = boxes.copy()
    perpendicular[0,4] = np.pi/2
    iou = float(rotate_iou.rotate_iou_gpu_eval(boxes,perpendicular)[0,0])
    area = float(rotate_iou.rotate_iou_gpu_eval(boxes,perpendicular,criterion=2)[0,0])
    np.testing.assert_allclose([iou,area], [1/3,4], rtol=1e-5)
    return evaluator, dict(python=sys.version, executable=sys.executable, gpu=device.name.decode(),
        cc=list(device.compute_capability), jit_nopython=True, simulator=False, wheel_sha256=recorded,
        official_source=SOURCE_SHA, source_path=str(source), source_commit="2cb28fd7614331094f5f93f991535f5c3ca34e1a",
        gpu_rotation_control=dict(iou_90deg=iou, intersection_m2_90deg=area),
        env={k:os.environ.get(k) for k in ("CUDA_HOME","LD_LIBRARY_PATH","NUMBA_FORCE_CUDA_CC","NUMBA_NUM_THREADS")})


def annotation(names):
    import numpy as np
    n = len(names)
    return dict(name=np.array(names), truncated=np.zeros(n), occluded=np.zeros(n,dtype=np.int32),
        alpha=np.zeros(n), bbox=np.array([[100*i,30,100*i+60,110] for i in range(n)],float),
        dimensions=np.tile([4.,1.5,1.8], (n,1)),
        location=np.array([[8.*i,1.5,25.] for i in range(n)]), rotation_y=np.zeros(n),
        score=np.full(n,.95))


def write_csv(path, rows):
    with path.open("x",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def score(evaluator, ground, detections, output, subset):
    text, values = evaluator.get_official_eval_result(ground,detections,CLASSES)
    (output/(subset+"_official.txt")).write_text(text,encoding="utf8")
    return [dict(set=subset,category=cls,metric=metric,difficulty=difficulty,
                 ap_r40_percent=float(values[f"{cls}_{metric}/{difficulty}_R40"]))
            for cls in CLASSES for metric in ("bev","3d") for difficulty in DIFFICULTIES]


def controls(evaluator, output):
    import numpy as np
    from kitti_object_eval_python.kitti_common import get_label_anno
    fixture_path = output/"synthetic_parser_fixture.txt"
    fixture_path.write_text("Car 0 0 0 15 20 65 90 1.5 1.8 4.1 0 1.5 20 0.2\n"
                            "DontCare -1 -1 -10 0 0 25 30 -1 -1 -1 -1000 -1000 -1000 -10\n",encoding="ascii")
    readback = get_label_anno(fixture_path)
    np.testing.assert_equal(readback["name"],["Car","DontCare"])
    np.testing.assert_allclose(readback["dimensions"][0],[4.1,1.5,1.8])
    gt = annotation(("Car","Pedestrian","Cyclist","DontCare"))
    # Validate difficulty filtering and collection of DontCare from the unchanged KITTI routine.
    fixture = annotation(("Car","Car","Car","Car","Van","DontCare"))
    fixture["bbox"][1:4,3] = [65,60,49]
    fixture["occluded"][1:4] = [1,2,2]
    fixture["truncated"][1:4] = [.21,.4,.4]
    counts = []
    for difficulty in range(3):
        n, ignored, _, dc = evaluator.clean_data(fixture,annotation(("Car",)),0,difficulty)
        if n != difficulty + 1 or len(dc)!=1 or ignored[-2:] != [1,-1]:
            raise AssertionError((difficulty,n,ignored,dc))
        counts.append(n)
    # compute_statistics_jit explicitly applies DontCare suppression to metric=0 (image) only.
    ignored_gt = np.array([-1],dtype=np.int64)
    ignored_dt = np.array([0],dtype=np.int64)
    xyxy = np.array([[10.,10.,100.,100.]])
    gt_data = np.column_stack([xyxy,[0.]])
    dt_data = np.column_stack([xyxy,[0.],[.9]])
    dc_fps = []
    for metric in (0,1,2):
        _,fp,_,_,_ = evaluator.compute_statistics_jit(
            np.zeros((1,1)),gt_data,dt_data,ignored_gt,ignored_dt,xyxy,metric,.5,0.,True,False)
        dc_fps.append(int(fp))
    if dc_fps != [0,1,1]:
        raise AssertionError(dc_fps)
    rows = []
    for case in ("identical","disjoint","vertical"):
        frames, dets = [], []
        for idx in range(51):
            dt = annotation(CLASSES)
            dt["score"][:] = .99-.004*idx
            if case=="disjoint":
                dt["location"][:,0] += 100
            if case=="vertical":
                dt["location"][:,1] += 5
            frames.append(gt)
            dets.append(dt)
        result = score(evaluator,frames,dets,output,case)
        for r in result:
            expected = 100 if case=="identical" or (case=="vertical" and r["metric"]=="bev") else 0
            np.testing.assert_allclose(r["ap_r40_percent"],expected,rtol=0,atol=1e-9)
        rows.extend(result)
    write_csv(output/"synthetic_controls.csv",rows)
    return dict(input_kind="synthetic_only", frames_per_fixture=51, control_checks=len(rows),
        difficulty_valid_car_gt=counts,dontcare_unmatched_fp_image_bev_3d=dc_fps,
        camera_dimension_text_to_internal_order="height,width,length -> length,height,width")


def object_val(evaluator,args):
    import numpy as np
    from kitti_object_eval_python.kitti_common import get_label_anno
    official = args.source.parents[3]/"data/kitti/ImageSets/val.txt"
    ids = args.split.read_text().splitlines()
    if ids != official.read_text().splitlines() or len(ids)!=3769 or len(set(ids))!=3769:
        raise ValueError("Need the exact frozen OpenPCDet validation split")
    if ids != args.det_ids.read_text().splitlines():
        raise ValueError("Missing, extra or reordered predictions")
    # Only accept a local, trusted detector export identified by its recorded SHA-256.
    if sha(args.detections) != args.det_sha256:
        raise ValueError("Prediction pickle hash mismatch")
    with args.detections.open("rb") as f:
        detections = pickle.load(f)
    if len(detections) != len(ids):
        raise ValueError("Unexpected number of predictions")
    gt, inventory = [], []
    for frame,dt in zip(ids,detections,strict=True):
        if str(dt.get("frame_id","")) != frame:
            raise ValueError(f"Missing/reordered frame identity in detector export: {frame}")
        count = len(dt["name"])
        if set(np.asarray(dt["name"]).tolist()) - set(CLASSES):
            raise ValueError(f"Unknown predicted class: {frame}")
        for key, shape in (("bbox",(count,4)),("dimensions",(count,3)),("location",(count,3)),
                           ("alpha",(count,)),("rotation_y",(count,)),("score",(count,))):
            values = np.asarray(dt[key])
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"Invalid detection {frame}/{key}")
        path = args.gt/(frame+".txt")
        truth = get_label_anno(path)
        gt.append(truth)
        inv = dict(frame=frame, detections=count, gt_rows=len(truth["name"]), gt_sha256=sha(path))
        for cls in (*CLASSES,"DontCare","Van","Person_sitting"):
            inv["gt_"+cls] = int(np.count_nonzero(truth["name"]==cls))
        for ci,cls in enumerate(CLASSES):
            inv["pred_"+cls] = int(np.count_nonzero(np.asarray(dt["name"])==cls))
            for di,difficulty in enumerate(DIFFICULTIES):
                inv[f"eligible_{cls}_{difficulty}"] = evaluator.clean_data(truth,dt,ci,di)[0]
        inventory.append(inv)
    write_csv(args.output/"frames_and_difficulties.csv",inventory)
    rows = score(evaluator,gt,detections,args.output,"object_val")
    write_csv(args.output/"ap_r40.csv",rows)
    return dict(input_kind="real_object_validation", frames=len(ids), detections=sum(r["detections"] for r in inventory),
                empty_predictions=sum(r["detections"]==0 for r in inventory),
                total_dontcare=sum(r["gt_DontCare"] for r in inventory), gt_root=str(args.gt),
                predictions=str(args.detections), prediction_sha256=args.det_sha256, split_sha256=sha(args.split))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("controls","object-val"))
    parser.add_argument("--wheels",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--source",type=Path,default=Path(os.environ.get("OPENPCDET_ROOT", Path(__file__).resolve().parents[1] / "external/OpenPCDet")) / "pcdet/datasets/kitti/kitti_object_eval_python")
    parser.add_argument("--gt",type=Path)
    parser.add_argument("--split",type=Path)
    parser.add_argument("--det-ids",type=Path)
    parser.add_argument("--detections",type=Path)
    parser.add_argument("--det-sha256")
    args=parser.parse_args()
    if args.mode=="object-val" and not all((args.gt,args.split,args.det_ids,args.detections,args.det_sha256)):
        parser.error("object-val requires --gt --split --det-ids --detections --det-sha256")
    args.output.mkdir(parents=True,exist_ok=False)
    start = perf_counter()
    with tempfile.TemporaryDirectory(prefix="perception-v35-ap-") as packages:
        evaluator, env = configure(args.wheels,args.source,Path(packages))
        print("Native GPU overlap verified",env["gpu_rotation_control"],flush=True)
        data = controls(evaluator,args.output) if args.mode=="controls" else object_val(evaluator,args)
        result = dict(**env,**data,elapsed_s=perf_counter()-start, argv=sys.argv,
                      script_sha256=sha(Path(__file__)), source_parser_sha256=sha(args.source/"kitti_common.py"))
        (args.output/"receipt.json").write_text(json.dumps(result,indent=2),encoding="utf8")
        print(data,flush=True)


if __name__ == "__main__":
    main()
