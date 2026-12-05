"""Serial, interleaved clean-scan timing with a byte comparison to the formal masks."""
import argparse
import ctypes
import importlib.util
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from v35_ground01 import file_paths, frozen, load_models, model_inputs, network_mask, pack, save_rows, utc, write_json

import numpy as np
import torch

from perception_lab.pointcloud.ground import GroundConfig, segment_ground_piecewise
from perception_lab.pointcloud.kitti import load_kitti_bin
from perception_lab.pointcloud.processing import crop_roi_mask


def cpu_times():
    idle, kernel, user = (ctypes.c_uint64() for _ in range(3))
    if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle),ctypes.byref(kernel),ctypes.byref(user)):
        raise OSError("GetSystemTimes failed")
    return idle.value, kernel.value+user.value


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    root=ap.parse_args().out
    snap=frozen(root)
    seed=snap["protocol"]["timing_seed"]
    folder=root/"timing_clean_serial"
    folder.mkdir()
    extension=next(p for p in snap["files"] if p.endswith(".pyd"))
    spec=importlib.util.spec_from_file_location("pypatchworkpp",extension)
    pp=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pp)
    params=pp.Parameters()
    params.sensor_height=1.73
    params.verbose=False
    estimator=pp.patchworkpp(params)
    config=GroundConfig()
    models=load_models([a for a in snap["assets"] if a["seed"]==seed])
    groups=["P0","P3_1x","P3_2x","P3_4x","raw3","patchworkpp"]
    rows=[]
    begin=utc()
    idle0,total0=cpu_times()
    with ZipFile(root/"geometry/clean_0/predictions.zip") as geo, ZipFile(root/"network/clean_0/predictions.zip") as net:
        for frame in range(600):
            path,_=file_paths(frame)
            shift=frame%len(groups)
            for method in groups[shift:]+groups[:shift]:
                start=perf_counter()
                scan=load_kitti_bin(path)
                local=np.flatnonzero(crop_roi_mask(scan,*snap["protocol"]["roi_closed"]))
                roi=scan[local]
                ready=perf_counter()
                if method=="patchworkpp":
                    estimator.estimateGround(scan)
                    indices=np.asarray(estimator.getGroundIndices(),dtype=np.int64).reshape(-1)
                    if np.any(indices<0) or np.any(indices>=len(scan)):
                        raise ValueError("Invalid official point index")
                    pred=np.zeros(len(scan),bool)
                    pred[indices]=True
                    if pred.sum()!=len(indices):
                        raise ValueError("Duplicate official point index")
                    mask=pred[local]
                elif method=="raw3":
                    mask=segment_ground_piecewise(roi[:,:3],config=config,seed=0)[1]
                else:
                    mask=network_mask(models[method,seed],model_inputs(roi,method))
                stop=perf_counter()
                source,model_seed=(net,seed) if method.startswith("P") else (geo,0)
                equal=pack(mask)==source.read(f"{frame:06}/{method}/{model_seed}")
                rows.append(dict(frame=frame,method=method,train_seed=model_seed,roi=len(local),
                                 e2e_ms=1000*(stop-start),read_roi_ms=1000*(ready-start),formal_mask_equal=int(equal)))
            if frame%100==99:
                print("serial clean timing",frame+1,flush=True)
    idle1,total1=cpu_times()
    save_rows(folder/"frames.csv",rows)
    summary=[]
    for method in groups:
        part=[r for r in rows if r["method"]==method]
        ms=[r["e2e_ms"] for r in part]
        summary.append(dict(method=method,frames=len(ms),mean_ms=float(np.mean(ms)),median_ms=float(np.median(ms)),
                            p95_ms=float(np.percentile(ms,95)),formal_mask_mismatch=sum(1-r["formal_mask_equal"] for r in part)))
    save_rows(folder/"summary.csv",summary)
    write_json(folder/"completion.json",dict(began_utc=begin,ended_utc=utc(),comparisons=len(rows),
               formal_mask_mismatch=sum(1-r["formal_mask_equal"] for r in rows),
               system_cpu_percent=100*(1-(idle1-idle0)/(total1-total0)),torch=torch.__version__,
               gpu=torch.cuda.get_device_name(),numpy=np.__version__,
               boundary="One evaluator process, each arm reopens the raw scan, no scan/feature reuse, GPU weights resident; library/default OS cache. Other host jobs are not excluded."))


if __name__=="__main__":
    main()
