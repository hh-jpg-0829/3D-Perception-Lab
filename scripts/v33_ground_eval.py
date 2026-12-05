"""Chronological per-window ground benchmark. CPU algorithms use a single BLAS thread per worker."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from perception_lab.pointcloud.clustering import cluster_aabbs, dbscan
from perception_lab.pointcloud.ground import GroundConfig, segment_ground_piecewise, segment_ground_single
from perception_lab.pointcloud.kitti import load_kitti_bin, load_semantickitti_label
from perception_lab.pointcloud.processing import crop_roi_mask, voxel_downsample_with_inverse
from perception_lab.pointcloud.v33_ground import partition_fit
from perception_lab.robustness.perturbations import perturb_scan


ROOT = Path(__file__).resolve().parents[1]
METHODS = ["patchworkpp","single","raw3","voxel3","raw4","voxel4"]


def official_estimator():
    import pypatchworkpp as pp
    config = pp.Parameters()
    config.sensor_height = 1.73
    config.verbose = False
    return pp.patchworkpp(config)


def predict(method, observed, roi, rows, estimator, seed=0):
    xyz=roi[:,:3]
    if method == "patchworkpp":
        estimator.estimateGround(observed)
        indices=np.asarray(estimator.getGroundIndices(),dtype=np.int64).reshape(-1)
        if np.any(indices<0) or np.any(indices>=len(observed)):
            raise ValueError("Patchwork++ row out of range")
        entire=np.zeros(len(observed),bool)
        entire[indices]=True
        if np.count_nonzero(entire)!=len(indices):
            raise ValueError("Repeated Patchwork++ rows")
        return entire[rows],entire,None
    config=GroundConfig(fit_voxel_size=0.25 if method.startswith("voxel") else None)
    if method=="single":
        return segment_ground_single(xyz,config=config,seed=seed)[1],None,None
    if method in ("raw3","voxel3"):
        return segment_ground_piecewise(xyz,config=config,seed=seed)[1],None,None
    if method not in ("raw4","voxel4","raw3budget","voxel3budget"):
        raise ValueError(f"Unknown method {method}")
    _,mask,draws=partition_fit(xyz,split_near=method.endswith("4"),config=config,seed=seed)
    return mask,None,sum(draws)


def confusion(pred, ids, positions):
    valid=(ids!=0)&(ids!=1)
    strict=np.isin(ids,[40,44,60])
    expanded=strict|np.isin(ids,[48,49,72])
    # Cross-tabulate one binary prediction with ground truth and longitudinal zone.
    zone=np.searchsorted([5.,20.],positions,side="right")
    output=[]
    for label,truth in (("strict",strict),("expanded",expanded)):
        code=np.where(valid,2*truth.astype(np.int8)+pred,4)
        matrix=np.bincount(zone*5+code,minlength=15).reshape(3,5)
        for j,subset in enumerate(("all","near","mid","far")):
            tn,fp,fn,tp,ignored=matrix.sum(axis=0) if j==0 else matrix[j-1]
            use=np.ones(len(ids),bool) if j==0 else zone==j-1
            terrain=(ids==72)&use
            sidewalk=(ids==48)&use
            output.append(dict(subset=subset,definition=label,tp=tp,fp=fp,fn=fn,tn=tn,ignored=ignored,
                               terrain_tp=int((pred&terrain).sum()),terrain_n=int(terrain.sum()),
                               sidewalk_tp=int((pred&sidewalk).sum()),sidewalk_n=int(sidewalk.sum())))
    return output


def downstream(roi,mask):
    points,_=voxel_downsample_with_inverse(roi[~mask],0.2)
    labels=dbscan(points[:,:3],eps=.6,min_samples=5)
    return len(cluster_aabbs(points[:,:3],labels))


def write_row(writer,stream,row):
    if writer is None:
        writer=csv.DictWriter(stream,fieldnames=row)
        writer.writeheader()
    writer.writerow(row)
    return writer


def run_case(args):
    import psutil
    data,out,seq,bounds,condition,seed,methods,pipeline=args
    stem=f"{seq}_{condition}_{seed}"
    folder=data/"sequences"/seq
    engine=official_estimator() if "patchworkpp" in methods else None
    process=psutil.Process()
    with ((out/(stem+".csv")).open("x",encoding="utf8",newline="") as counts_file,
          (out/(stem+"_author.csv")).open("x",encoding="utf8",newline="") as author_file,
          ZipFile(out/(stem+"_predictions.zip"),"x",ZIP_DEFLATED,compresslevel=1) as archive):
        writer=author=None
        for frame in range(bounds[0],bounds[1]+1):
            start=perf_counter()
            scan=load_kitti_bin(folder/"velodyne"/f"{frame:06}.bin")
            read_ms=1000*(perf_counter()-start)
            start=perf_counter()
            observed,source_rows=perturb_scan(scan,condition,sequence=int(seq),frame=frame,seed=seed)
            rows=np.flatnonzero(crop_roi_mask(observed,[-10,-12,-2.5],[35,12,2]))
            roi=observed[rows]
            prep_ms=1000*(perf_counter()-start)
            labels=load_semantickitti_label(folder/"labels"/f"{frame:06}.label",expected_points=len(scan))
            obs_ids=labels[source_rows]
            ids=obs_ids[rows]
            row_ids=source_rows[rows].astype("<i4")
            digest=hashlib.sha256(row_ids.tobytes()).hexdigest()
            archive.writestr(f"{frame:06}/rows_delta_i4.bin",np.diff(row_ids,prepend=np.int32(0)).astype("<i4").tobytes())
            # Rotate first method by frame. Native PP state is independent of methods before it.
            cut=frame%len(methods)
            for method in methods[cut:]+methods[:cut]:
                start=perf_counter()
                error=""
                try:
                    mask,entire,draws=predict(method,observed,roi,rows,engine)
                except Exception as exc:
                    mask,entire,draws=np.zeros(len(rows),bool),None,None
                    error=repr(exc)
                core_ms=1000*(perf_counter()-start)
                rss=process.memory_info().rss/2**20
                pipe_ms=None
                if pipeline:
                    t=perf_counter()
                    downstream(roi,mask)
                    pipe_ms=1000*(perf_counter()-t)+read_ms+prep_ms+core_ms
                base=dict(sequence=seq,frame=frame,condition=condition,perturb_seed=seed,method=method,train_seed=0,
                          failed=int(bool(error)),error=error,read_ms=read_ms,prep_ms=prep_ms,model_ms=core_ms,
                          latency_ms=read_ms+prep_ms+core_ms,pipeline_ms=pipe_ms,rss_mib=rss,draws=draws,
                          roi_points=len(rows),roi_sha256=digest)
                for stats in confusion(mask,ids,roi[:,0]):
                    writer=write_row(writer,counts_file,dict(**base,**stats))
                archive.writestr(f"{frame:06}/{method}.bits",np.packbits(mask,bitorder="little").tobytes())
                if method=="patchworkpp":
                    if entire is None:
                        entire=np.zeros(len(observed),bool)
                    truth=np.isin(obs_ids,[40,44,48,49,60,72])
                    valid=~np.isin(obs_ids,[0,1,70])
                    tp=int((entire & truth).sum())
                    denom=int((entire & valid).sum())
                    total=int(truth.sum())
                    usable=denom>0 and total>0
                    p,r=(tp/denom,tp/total) if usable else (None,None)
                    author=write_row(author,author_file,dict(sequence=seq,frame=frame,condition=condition,
                        perturb_seed=seed,tp=tp,predicted_valid=denom,ground=total,skipped=int(not usable),
                        precision=p,recall=r,f1=(2*p*r/(p+r) if p+r else 0) if usable else None))
    return stem


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--phase",choices=("development","holdout"),required=True)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--methods",nargs="+",default=METHODS,choices=METHODS+["raw3budget","voxel3budget"])
    p.add_argument("--robust",action="store_true")
    p.add_argument("--pipeline",action="store_true")
    a=p.parse_args()
    protocol=json.loads((ROOT/"configs/v33_evaluation.json").read_text())
    windows=(protocol["development"] if a.phase=="development" else
             {seq:rec["scans"] for seq,rec in json.loads((ROOT/"configs/v33_data_scope.json").read_text())["sequences"].items()})
    conditions=[("clean",0)]
    if a.robust:
        conditions.extend((c,s) for c in protocol["conditions"] if c!="clean" for s in protocol["perturbation_seeds"])
    jobs=[(a.data,a.output,seq,bounds,c,s,a.methods,a.pipeline)
          for c,s in conditions for seq,bounds in windows.items()]
    a.output.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for key in pool.map(run_case,jobs):
            print(key,flush=True)


if __name__=="__main__":
    main()
