"""Frozen predictors on real observations and shared synthetic degradations; no training."""

import argparse
import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from perception_lab.learning.v33_pointnet import PointNetSuite, ROI_MAX, ROI_MIN
from perception_lab.pointcloud.kitti import load_kitti_bin, load_semantickitti_label
from perception_lab.pointcloud.processing import crop_roi_mask
from perception_lab.robustness.perturbations import perturb_scan
from v33_pointnet_train import peak_rss_mib

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT/"configs/v33_evaluation.json"


def truth_codes(ids):
    # Six mutually exclusive classes permit one contingency table for both definitions.
    code = np.full(len(ids), 5, dtype=np.int64)
    for i, labels in enumerate(((0,1),(40,44,60),(72,),(48,),(49,))):
        code[np.isin(ids,labels)] = i
    return code


def counts_by_subset(codes, region, mask):
    matrix = np.bincount((region*6+codes)*2+mask,minlength=36).reshape(3,6,2)
    for name, table in zip(("all","near","mid","far"),[matrix.sum(axis=0),*matrix]):
        for definition, positive in (("strict",[1]),("expanded",[1,2,3,4])):
            fn,tp=table[positive].sum(axis=0)
            valid0,valid1=table[1:].sum(axis=0)
            yield dict(subset=name,definition=definition,tp=int(tp),fn=int(fn),fp=int(valid1-tp),
                     tn=int(valid0-fn),ignored=int(table[0].sum()),terrain_n=int(table[2].sum()),
                     terrain_tp=int(table[2,1]),sidewalk_n=int(table[3].sum()),sidewalk_tp=int(table[3,1]))


def store_bits(archive, name, array):
    with archive.open(name+".npy","w") as f:
        np.save(f,np.asarray(array),allow_pickle=False)


def eval_case(suite, data, seq, first, last, condition, seed, out):
    case=out/f"{seq}_{condition}_{seed}"
    case.mkdir()
    meta=dict(frames=0,method_failures=0,start_frame=first,end_frame=last,models=list(map(str,suite.models)))
    gpu_peaks={}
    handles=[]
    for key, model in suite.models.items():
        handles.append(model.register_forward_pre_hook(lambda module,inputs: torch.cuda.reset_peak_memory_stats()))
        def capture(module, inputs, logits, k=key):
            gpu_peaks[k]=(torch.cuda.max_memory_allocated()/2**20,torch.cuda.max_memory_reserved()/2**20)
        handles.append(model.register_forward_hook(capture))
    directory=data/"sequences"/seq
    with (case/"per_frame.csv").open("x",encoding="utf8",newline="") as f, \
            zipfile.ZipFile(case/"predictions.npz","x",zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        w=None
        for frame in range(first,last+1):
            start=perf_counter()
            raw=load_kitti_bin(directory/"velodyne"/f"{frame:06}.bin")
            read_ms=1000*(perf_counter()-start)
            start=perf_counter()
            observed,source_rows=perturb_scan(raw,condition,sequence=int(seq),frame=frame,seed=seed)
            perturb_ms=1000*(perf_counter()-start)
            gpu_peaks.clear()
            detail=""
            start=perf_counter()
            try:
                roi,predictions,times=suite.predict(observed)
            except (RuntimeError, FloatingPointError, ValueError) as exc:
                # Input and metadata integrity checks are outside this exception handler.
                # A failed shared call delivered no model masks; flag all affected outputs.
                detail=f"{type(exc).__name__}: {exc}"
                roi=np.flatnonzero(crop_roi_mask(observed,ROI_MIN,ROI_MAX))
                predictions={k:np.zeros(len(roi),bool) for k in suite.models}
                times={k:dict(roi_features_ms=None,geometry_ms=None,forward_ms=None,
                           model_ms=1000*(perf_counter()-start)) for k in suite.models}
                meta["method_failures"]+=len(suite.models)
            original=source_rows[roi]
            if not np.all(np.diff(original)>0):raise ValueError("Non-monotonic original row map")
            ids=load_semantickitti_label(directory/"labels"/f"{frame:06}.label",expected_points=len(raw))[original]
            codes=truth_codes(ids)
            region=np.searchsorted([5.,20.],observed[roi,0],side="right")
            in_eval=np.zeros(len(raw),dtype=bool)
            in_eval[original]=True
            store_bits(archive,f"{frame:06}_original_roi",np.packbits(in_eval,bitorder="little"))
            for key,mask in predictions.items():
                store_bits(archive,f"{frame:06}_{key[0]}_{key[1]}",np.packbits(mask,bitorder="little"))
                cost=times[key]
                peak_alloc,peak_reserved=gpu_peaks.get(key,(None,None))
                base=dict(sequence=seq,frame=frame,condition=condition,perturb_seed=seed,
                    method=key[0],train_seed=key[1],failed=int(bool(detail)),failure=detail,
                    raw_points=len(raw),observed_points=len(observed),roi_points=len(roi),
                    read_ms=read_ms,perturb_ms=perturb_ms,**cost,
                    latency_ms=read_ms+perturb_ms+cost["model_ms"],gpu_allocated_mib=peak_alloc,
                    gpu_reserved_mib=peak_reserved,process_peak_rss_mib=peak_rss_mib())
                for counts in counts_by_subset(codes,region,mask):
                    row={**base,**counts}
                    if w is None:
                        w=csv.DictWriter(f,fieldnames=row.keys());w.writeheader()
                    w.writerow(row)
            meta["frames"]+=1
    for hook in handles:hook.remove()
    (case/"complete.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    print(case.name,meta["frames"],meta["method_failures"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("selection","data","out"):p.add_argument("--"+key,type=Path,required=True)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--development-smoke",action="store_true")
    g.add_argument("--scope",type=Path,help="Frozen JSON with sequences: {id: {scans: [first,last]}}")
    p.add_argument("--sequence",choices=["04","07","05","08","09"],nargs="+")
    p.add_argument("--condition",choices=["clean","noise2cm","noise5cm","drop30","drop50"],nargs="+")
    args=p.parse_args()
    selection=json.loads(args.selection.read_text(encoding="utf8"))
    checkpoints=[]
    for name,h in selection["source_sha256"].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=h:raise ValueError(f"Source mismatch {name}")
    for entry in selection["checkpoints"]:
        path=args.selection.parent/entry["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest()!=entry["sha256"]: raise ValueError(path)
        checkpoints.append(path)
    torch.set_num_threads(2)
    suite=PointNetSuite(checkpoints)
    protocol=json.loads(PROTOCOL.read_text(encoding="utf8"))
    if args.development_smoke:
        scopes={"04":[0,2],"07":[327,329]}
    else:
        source=json.loads(args.scope.read_text(encoding="utf-8-sig"))
        scopes={s:source["sequences"][s]["scans"] for s in protocol["holdout"]}
    args.out.mkdir(parents=True,exist_ok=False)
    baseline=dict(argv=sys.argv,python=sys.executable,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(0),
          protocol_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
          scope_sha256=hashlib.sha256(args.scope.read_bytes()).hexdigest() if args.scope else None,
          evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          selection_sha256=hashlib.sha256(args.selection.read_bytes()).hexdigest(),
          masks="np.unpackbits(order=little) cut at raw_points for original ROI, roi_points for each prediction; indices increasing",
          costs="Read scan, perturb, ROI, observed geometry and H2D/forward/threshold/D2H. Per model assigned full shared costs. CPU process RSS and GPU allocator peak across resident suite; excludes scoring and writing.")
    (args.out/"run.json").write_text(json.dumps(baseline,indent=2),encoding="utf8")
    for seq in args.sequence or scopes:
        first,last=scopes[seq]
        for condition in args.condition or protocol["conditions"]:
            for seed in ([0] if condition=="clean" else protocol["perturbation_seeds"]):
                eval_case(suite,args.data,seq,first,last,condition,seed,args.out)


if __name__=="__main__":
    main()
