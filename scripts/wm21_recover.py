"""Evaluate a causal history-point proposal gated by BEV forecasts against withheld returns."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from wm_prepare import REPO, csv_output, json_output, lidar_reference, read_odometry_calibration
from perception_lab.world_model.data import relative_from_anchor


def roi(points):
    return ((points >= [-8,-24,-1.3]) & (points < [40,24,3])).all(axis=1)


def bins(points):
    return np.minimum(np.floor((points[:,:2]+[8,24])/.5).astype(int),95)


def sector(points,width):
    return np.abs(np.rad2deg(np.arctan2(points[:,1],points[:,0]))) < width/2


def distances(supplied, truth, threshold):
    def nearest(a,b):
        return cKDTree(b).query(a)[0] if len(b) and len(a) else np.full(len(a), np.inf)
    a, b = nearest(supplied,truth),nearest(truth,supplied)
    hits_a, hits_b = int((a<=threshold).sum()),int((b<=threshold).sum())
    p = hits_a/len(a) if len(a) else None
    r = hits_b/len(b) if len(b) else None
    return dict(supplied=len(a),reference=len(b),matched_proposals=hits_a,matched_reference=hits_b,
                fp=len(a)-hits_a,fn=len(b)-hits_b,precision=p,recall=r,
                fscore=2*p*r/(p+r) if p is not None and r is not None and p+r else 0 if len(b) else None,
                cd_m=(float(a.mean()+b.mean())/2 if len(a) and len(b) else None))


def run(archive,v1,run_dir,out):
    cfg_path=REPO/"configs/wm21_recovery.json"
    cfg=json.loads(cfg_path.read_bytes())
    seq=cfg["sequence"]
    if seq!="01":
        raise ValueError("Only diagnostic sequence 01 is eligible")
    root=archive/"data/v34_holdout/replication"
    seqdir=root/"sequences"/seq
    with (v1/"data/inputs.csv").open(newline="",encoding="utf8") as f:
        registered={Path(r["path"]):r["sha256"] for r in csv.DictReader(f) if r["sequence"]==seq}
    def load(path):
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=registered[path]:
            raise ValueError(f"Input changed: {path}")
        return raw
    posepath=root/"poses"/"01.txt"
    load(posepath)
    load(seqdir/"calib.txt")
    poses=lidar_reference(np.loadtxt(posepath),read_odometry_calibration(seqdir/"calib.txt").tr)
    with np.load(v1/"data/test.npz") as data:
        anchors=data["frame"]
        expected=data["future"][:,0]
    predicted={}
    for name in cfg["models"]:
        stage="spacetime" if name=="space2" else "budget"
        for seed in cfg["seeds"]:
            key=f"{name}_{seed}"
            with np.load(run_dir/"score"/stage/"test"/(key+"__best__best")/"masks.npz") as masks:
                predicted[key]=np.unpackbits(masks["occupancy"][:,0],axis=-1).astype(bool)
    rows=[]
    out.mkdir(parents=True,exist_ok=False)
    for anchor in cfg["anchors"]:
        i,=np.flatnonzero(anchors==anchor)
        def aligned(frame):
            raw=np.frombuffer(load(seqdir/"velodyne"/f"{frame:06d}.bin"),"<f4").reshape(-1,4)
            tf=relative_from_anchor(poses[anchor],poses[frame])
            pts=raw[:,:3].astype(float)@tf[:3,:3].T+tf[:3,3]
            keep=roi(pts)
            return pts[keep], np.flatnonzero(keep).astype(np.int32)
        history=[aligned(f) for f in range(anchor,anchor-4,-1)]
        candidates=np.concatenate([v[0] for v in history])
        frames=np.concatenate([np.full(len(v[0]),anchor-j,np.int32) for j,v in enumerate(history)])
        source_rows=np.concatenate([v[1] for v in history])
        _,keep=np.unique(np.floor(candidates/cfg["voxel_m"]).astype(int),axis=0,return_index=True)
        candidates,frames,source_rows=candidates[keep],frames[keep],source_rows[keep]
        truth,target_rows=aligned(anchor+1)
        actual=np.zeros((96,96),bool)
        actual[tuple(bins(truth).T)]=True
        if not np.array_equal(actual,expected[i]):
            raise ValueError("Aligned target does not reproduce registered BEV")
        sampled={"candidate_xyz":candidates,"candidate_frame":frames,"candidate_row":source_rows,
                 "target_xyz":truth,"target_row":target_rows}
        for width in cfg["widths_deg"]:
            inside=sector(candidates,width)
            hidden=sector(truth,width)
            sampled[f"withheld_{width}"]=np.flatnonzero(hidden)
            methods={"corrupted":np.zeros(len(candidates),bool),"history":inside}
            xy=bins(candidates)
            methods.update({k:inside&m[i,xy[:,0],xy[:,1]] for k,m in predicted.items()})
            for name,mask in methods.items():
                idx=np.flatnonzero(mask)
                sampled[f"proposal_{name}_{width}"]=idx
                measurement=distances(candidates[idx],truth[hidden],cfg["distance_m"])
                rows.append(dict(sequence=seq,anchor=anchor,target=anchor+1,method=name,width=width,
                                 untouched_observed=int((~hidden).sum()),**measurement))
        np.savez_compressed(out/f"{anchor:06d}.npz",**sampled)
    csv_output(out/"geometry.csv",rows)
    json_output(out/"receipt.json",dict(protocol=cfg,source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                formula="CD = 0.5*(mean nearest proposal-to-reference + mean nearest reference-to-proposal), metres",
                identity="Output equals target rows outside the sector plus proposal rows selected from past measurements. All inserted coordinates are estimates of current geometry.",
                scope="Withheld points only inside sector; empty-source CD undefined. F-score uses 0.30 m. No complete world-surface labels or corresponding detection boxes."))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for flag in ("archive","v1","run","output"):
        cli.add_argument("--"+flag,required=True,type=Path)
    a=cli.parse_args()
    run(a.archive,a.v1,a.run,a.output)
