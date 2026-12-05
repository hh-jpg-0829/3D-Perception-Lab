"""Time the six frozen methods from scan read to mask on the same clean 04/07 windows."""
import argparse
from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from perception_lab.pointcloud.kitti import load_kitti_bin
from perception_lab.pointcloud.processing import crop_roi_mask
from perception_lab.pointcloud.ground import segment_ground_piecewise
from v34_robo3d import packed, table
from v35_ground01 import load_models, model_inputs, network_mask


def run(args):
    snap=json.loads((args.run/"ground01/freeze.json").read_bytes())
    seed=snap["protocol"]["timing_seed"]
    extension=next(p for p in snap["files"] if p.endswith(".pyd"))
    spec=importlib.util.spec_from_file_location("pypatchworkpp",extension)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    models=load_models([r for r in snap["assets"] if r["seed"]==seed])
    args.out.mkdir(parents=True,exist_ok=False)
    rows=[]
    methods=("P0","P3_1x","P3_2x","P3_4x","raw3","patchworkpp")
    for seq, start, end in (("04",190,271),("07",327,477)):
        case=f"{seq}_clean_0"
        params=module.Parameters()
        params.sensor_height=1.73
        params.verbose=False
        estimator=module.patchworkpp(params)
        with ExitStack() as ctx:
            files={name:ctx.enter_context(ZipFile(args.robo/name/case/"masks.zip"))
                   for name in ("original","candidate","geometry")}
            additional=ctx.enter_context(ZipFile(args.run/"development"/(case+".zip")))
            for frame in range(start,end):
                stem=f"{frame:06}"
                path=args.data/"sequences"/seq/"velodyne"/(stem+".bin")
                shift=(frame-start)%len(methods)
                for method in methods[shift:]+methods[:shift]:
                    tic=perf_counter()
                    scan=load_kitti_bin(path)
                    local=np.flatnonzero(crop_roi_mask(scan,*snap["protocol"]["roi_closed"]))
                    roi=scan[local]
                    if method.startswith("P"):
                        pred=network_mask(models[method,seed],model_inputs(roi,method))
                    elif method=="raw3":
                        pred=segment_ground_piecewise(roi[:,:3],seed=0)[1]
                    else:
                        estimator.estimateGround(scan)
                        indices=np.asarray(estimator.getGroundIndices(),dtype=np.int64).reshape(-1)
                        if np.any((indices<0)|(indices>=len(scan))):
                            raise ValueError("Invalid author ground indices")
                        all_points=np.zeros(len(scan),bool)
                        all_points[indices]=True
                        pred=all_points[local]
                    elapsed=(perf_counter()-tic)*1000
                    if method=="P0" or method=="P3_2x":
                        group="original" if method=="P0" else "candidate"
                        expected=files[group].read(f"{stem}/{seed}")
                    elif method=="patchworkpp":
                        expected=files["geometry"].read(stem+"/patchworkpp")
                    else:
                        expected=additional.read(f"{stem}/{method}_{0 if method=='raw3' else seed}")
                    rows.append(dict(sequence=seq,frame=frame,method=method,e2e_ms=elapsed,
                                     mismatch=int(packed(pred)!=expected)))
        print(seq,len(rows),flush=True)
    table(args.out/"frames.csv",rows)
    summary=[]
    for seq in ("04","07"):
        for method in methods:
            selected=[r for r in rows if r["sequence"]==seq and r["method"]==method]
            times=[r["e2e_ms"] for r in selected]
            summary.append(dict(sequence=seq,method=method,mean_ms=np.mean(times),median_ms=np.median(times),
                                p95_ms=np.percentile(times,95),frames=len(times),
                                mismatch=sum(r["mismatch"] for r in selected)))
    table(args.out/"summary.csv",summary)
    if any(r["mismatch"] for r in rows):
        raise ValueError("Clean timing masks differ from archived masks")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("run","data","robo","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(p.parse_args())
