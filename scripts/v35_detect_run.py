"""Official OpenPCDet PointPillars inference on the pinned 3,769 KITTI Object validation IDs."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np
from PIL import Image


MODEL = "4c83fc0fa02575b9b3e9dec676f698e7a70bb5a795e89f91df8a96b916fa19e2"
SPLIT = "657ac4bcc1e156e5b106a4ca18e1f88e012787ea1d2b5d0adeea97fee903fa86"
YAMLS = {"cfgs/kitti_models/pointpillar.yaml":"170a9ffe76cfd8509d1044cfbcf1cbd44c5d320fda81bf0089a8d5efaf1c91c8",
         "cfgs/dataset_configs/kitti_dataset.yaml":"a6c44a7b0f15b94e135946cecbd8b5541906a69d37811705e9884a411e7b1797"}
MODALITIES = {"velodyne":".bin","image_2":".png","label_2":".txt","calib":".txt"}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def dump(path, payload):
    with path.open("xb") as f:
        pickle.dump(payload, f, protocol=4)


def paths_for_frame(train, stem):
    return {kind: train/kind/(stem+ext) for kind,ext in MODALITIES.items()}


def stats(xs):
    return {"mean":float(np.mean(xs)),"median":float(np.median(xs)),
            "p95":float(np.percentile(xs,95)),"max":float(np.max(xs))}


def main(args):
    import torch
    import pcdet
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.utils.calibration_kitti import Calibration
    from pcdet.datasets import DatasetTemplate
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    from pcdet.datasets.kitti.kitti_object_eval_python.kitti_common import get_label_anno
    from pcdet.models import build_network, load_data_to_gpu

    source, ckpt, train, dest = [p.resolve() for p in (args.source,args.checkpoint,args.training,args.output)]
    if not Path(pcdet.__file__).resolve().is_relative_to(source):
        raise ValueError("OpenPCDet import source mismatch")
    split=source/"data/kitti/ImageSets/val.txt"
    tools=source/"tools"
    os.chdir(tools)
    frozen={str(p):sha(p) for p in [ckpt,split,Path(__file__),*[tools/k for k in YAMLS]]}
    if (frozen[str(ckpt)]!=MODEL or frozen[str(split)]!=SPLIT
            or any(frozen[str(tools/k)]!=v for k,v in YAMLS.items())):
        raise ValueError("Unexpected validation split, weight or configuration")
    ids=split.read_text().splitlines()
    if len(set(ids))!=3769 or len(ids)!=3769 or not all(s.isdecimal() and len(s)==6 for s in ids):
        raise ValueError("Validation IDs invalid")
    dest.mkdir(exist_ok=False,parents=True)
    for name in ("det_labels","per_frame"):
        (dest/name).mkdir()
    (dest/"frame_ids.txt").write_text("\n".join(ids)+"\n")
    cfg_from_yaml_file("cfgs/kitti_models/pointpillar.yaml",cfg)
    if list(cfg.CLASS_NAMES)!=["Car","Pedestrian","Cyclist"] or not cfg.DATA_CONFIG.FOV_POINTS_ONLY:
        raise ValueError("Class order or FOV configuration differs")
    dataset=DatasetTemplate(dataset_cfg=cfg.DATA_CONFIG,class_names=cfg.CLASS_NAMES,training=False,root_path=train.parent)
    model=build_network(model_cfg=cfg.MODEL,num_class=len(cfg.CLASS_NAMES),dataset=dataset)
    state=torch.load(ckpt,weights_only=True,map_location="cpu")["model_state"]
    model.load_state_dict(state,strict=True)
    model.cuda().eval()
    freeze=dict(utc=now(),argv=sys.argv,files=frozen,commit="2cb28fd7614331094f5f93f991535f5c3ca34e1a",
                state_entries=len(state),gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,
                torch=str(torch.__version__),numpy=np.__version__,val_frames=len(ids),batch_size=1,
                source=str(source),training_dir=str(train),native_fov=True,
                score_threshold=cfg.MODEL.POST_PROCESSING.SCORE_THRESH,
                nms=dict(cfg.MODEL.POST_PROCESSING.NMS_CONFIG),frame_ids_sha256=sha(dest/"frame_ids.txt"),
                timing="read raw scan and image header and calib through FOV + prepare + H2D + model + NMS + official full precision KITTI CPU conversion; excludes writing, GT label reading, and transfer wait")
    (dest/"freeze.json").write_text(json.dumps(freeze,indent=2))
    rows, detections, annotations = [], [], []
    clocks=("read_ms","prep_h2d_ms","model_ms","kit_conversion_ms","total_ms","peak_allocated_bytes","peak_reserved_bytes")
    combined=Counter()
    with torch.inference_mode(), (dest/"frames.csv").open("x",newline="") as log:
        columns=("frame_id","status","detail","raw_points","fov_points","predictions","boxes_car",
                 "boxes_pedestrian","boxes_cyclist","waiting_s",*clocks)
        writer=csv.DictWriter(log,fieldnames=columns)
        writer.writeheader()
        for index, stem in enumerate(ids):
            paths=paths_for_frame(train,stem)
            wait=time.monotonic()
            while not all(path.is_file() for path in paths.values()):
                if time.monotonic()-wait>args.wait_timeout:
                    raise TimeoutError(f"Stopped at unpublished validation sample {stem}; partial frame ledger preserved")
                time.sleep(2)
            row=dict(frame_id=stem,status="failed",waiting_s=time.monotonic()-wait,detail="")
            try:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start=time.perf_counter()
                points=np.fromfile(paths["velodyne"],dtype="<f4").reshape(-1,4)
                if not len(points) or not np.isfinite(points).all():
                    raise ValueError("Invalid point cloud")
                with Image.open(paths["image_2"]) as im:
                    shape=np.array([im.height,im.width],dtype=np.int32)
                calib=Calibration(str(paths["calib"]))
                read=time.perf_counter()
                raw_count=len(points)
                visible=KittiDataset.get_fov_flag(calib.lidar_to_rect(points[:,:3]),shape,calib)
                points=points[visible]
                sample=dataset.prepare_data(data_dict=dict(points=points,frame_id=stem,calib=calib))
                sample["image_shape"]=shape
                batch=dataset.collate_batch([sample])
                load_data_to_gpu(batch)
                torch.cuda.synchronize()
                warm=time.perf_counter()
                preds,_=model(batch)
                torch.cuda.synchronize()
                finish=time.perf_counter()
                anno=KittiDataset.generate_prediction_dicts(batch,preds,cfg.CLASS_NAMES)[0]
                end=time.perf_counter()
                if (not all(np.isfinite(anno[k]).all() for k in ("boxes_lidar","score","bbox","location","dimensions","alpha","rotation_y"))
                        or (anno["dimensions"]<=0).any() or not np.isin(anno["name"],cfg.CLASS_NAMES).all()):
                    raise ValueError("Invalid model or KITTI-converted box")
                gt=get_label_anno(paths["label_2"])
                gt["frame_id"]=stem
                detections.append(anno)
                annotations.append(gt)
                # Text files follow the author's rounded representation. Evaluation uses
                # the unrounded dictionaries above; writing is outside the timed section.
                KittiDataset.generate_prediction_dicts(batch,preds,cfg.CLASS_NAMES,output_path=dest/"det_labels")
                dump(dest/"per_frame"/(stem+".pkl"),anno)
                counts=Counter(anno["name"])
                combined.update(counts)
                row.update(status="ok",raw_points=raw_count,fov_points=len(points),predictions=len(anno["name"]),
                    boxes_car=counts["Car"],boxes_pedestrian=counts["Pedestrian"],boxes_cyclist=counts["Cyclist"],
                    read_ms=(read-start)*1000,prep_h2d_ms=(warm-read)*1000,model_ms=(finish-warm)*1000,
                    kit_conversion_ms=(end-finish)*1000,total_ms=(end-start)*1000,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved())
            except (ValueError,RuntimeError,OSError,IndexError) as exc:
                row["detail"]=repr(exc)
            writer.writerow(row)
            log.flush()
            rows.append(row)
            if (index+1)%100==0 or index==0 or row["status"]!="ok":
                print(now(),"attempted",index+1,"of",len(ids),"last",row["status"],row["detail"],flush=True)
    valid=[r for r in rows if r["status"]=="ok"]
    report=dict(start=freeze["utc"],end=now(),expected=len(ids),attempted=len(rows),
                failed=len(rows)-len(valid),boxes_by_class=combined,
                all_frame_timings={k:stats([r[k] for r in valid]) for k in clocks} if valid else {},
                warm_excludes_first=rows[0]["frame_id"],
                warm_timings={k:stats([r[k] for r in valid if r["frame_id"]!=ids[0]]) for k in clocks} if len(valid)>1 else {})
    if len(valid)==len(ids) and [a["frame_id"] for a in detections]==ids and [a["frame_id"] for a in annotations]==ids:
        dump(dest/"det_annos.pkl",detections)
        dump(dest/"gt_annos.pkl",annotations)
        report["artifacts_sha256"]={f:sha(dest/f) for f in ("det_annos.pkl","gt_annos.pkl","frame_ids.txt","frames.csv","freeze.json")}
    (dest/"summary.json").write_text(json.dumps(report,indent=2))
    if "artifacts_sha256" not in report:
        raise RuntimeError("Incomplete detection or ground-truth ledger; official aggregate AP withheld")
    print(now(),"completed",len(ids),combined,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path(os.environ.get("OPENPCDET_ROOT", Path(__file__).resolve().parents[1] / "external/OpenPCDet")))
    parser.add_argument("--checkpoint",type=Path,default=Path(os.environ.get("PERCEPTION_STORE", Path(__file__).resolve().parents[1])) / "outputs/v34_round_20261129_b/pointpillars/official_model.download")
    parser.add_argument("--training",type=Path,default=Path(os.environ.get("PERCEPTION_STORE", Path(__file__).resolve().parents[1])) / "data/kitti_object_val_v35/training")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--wait-timeout",type=float,default=10800.,help="Maximum waiting seconds per staged input; excluded from inference latency")
    main(parser.parse_args())
