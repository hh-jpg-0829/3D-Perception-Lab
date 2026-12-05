"""Recheck archived correspondence proxies and replicate 01 pose scores from raw calibration."""
import argparse
from pathlib import Path

import numpy as np

from run_icp_odometry import write_table
from v33_odometry import read_rows
from v35_odom_run import METHODS, REPLICATION


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


def summarize05(root):
    source=root/"diag05"
    rows=read_rows(source/"per_link.csv")
    factors={}
    metrics=[]
    for method in ("I1","I4"):
        relevant=[r for r in rows if r["method"]==method]
        get=lambda k: np.array([float(r[k]) for r in relevant])
        factors[method]=[np.r_[0,np.cumsum(get(k))] for k in ("historical_attitude_m","local_translation_m")]
        residues=[]
        moving=[]
        for r in relevant:
            with np.load(source/method/f"{int(r['frame']):06}.npz",allow_pickle=False) as z:
                residues.append(abs(z["residual_m"]))
                moving.append(np.isin(z["source_sem"],range(252,260)) | np.isin(z["target_sem"],range(252,260)))
        absolute=np.concatenate(residues)
        proxy=np.concatenate(moving)
        for name,mask in (("moving_proxy",proxy),("remaining",~proxy)):
            vals=absolute[mask]
            metrics.append(dict(method=method,stratum=name,count=len(vals),
                fraction=len(vals)/len(absolute),abs_median_m=np.median(vals),
                abs_p95_m=np.percentile(vals,95),abs_gt_10cm=np.count_nonzero(vals>.1)))
    result=[]
    for h,(history,_) in factors.items():
        for t,(_,translation) in factors.items():
            result.append(dict(historical_term_from=h,translation_term_from=t,
                arithmetic_z_rmse_m=rms(history+translation),historical_term_alone_rmse_m=rms(history),
                translation_term_alone_rmse_m=rms(translation),terminal_m=(history+translation)[-1]))
    write_table(source/"counterfactual_terms.csv",result)
    write_table(source/"moving_proxy.csv",metrics)


def verify01(root):
    input_dir=REPLICATION/"sequences/01"
    raw=np.loadtxt(REPLICATION/"poses/01.txt",max_rows=600).reshape(-1,3,4)
    ref=np.tile(np.eye(4),(600,1,1))
    ref[:,:3,:]=raw
    tr=np.eye(4)
    calib=dict(line.split(":",1) for line in (input_dir/"calib.txt").read_text().splitlines() if ":" in line)
    tr[:3]=np.fromstring(calib["Tr"],sep=" ").reshape(3,4)
    # The KITTI reference and extrinsic are rounded text. Reproduce the project's
    # rigid inverse (transpose), not the general inverse of a rounded 4x4 array.
    def inv(p):
        q=np.zeros_like(p)
        q[...,:3,:3]=p[...,:3,:3].swapaxes(-1,-2)
        q[...,:3,3:4]=-q[...,:3,:3]@p[...,:3,3:4]
        q[...,3,3]=1
        return q
    reference=inv(tr) @ inv(ref[0]) @ ref @ tr
    reference[0]=np.eye(4)
    rows=[]
    for m in METHODS:
        path=root/"01"/m
        with np.load(path/"track.npz",allow_pickle=False) as z:
            if not np.array_equal(z["frame_ids"],np.arange(600)):
                raise ValueError("Frame IDs differ")
            segments=z["segments"]
            good=int(np.count_nonzero((segments[1:]>=0)&(segments[1:]==segments[:-1])))
            est=z["poses"]
        official=read_rows(path/"metrics.csv")[0]
        values=dict(usable_links=good)
        if good==599:
            X,Y=est[:,:3,3],reference[:,:3,3]
            err=X-Y
            x=X-X.mean(axis=0)
            y=Y-Y.mean(axis=0)
            u,_,vt=np.linalg.svd(x.T@y)
            fix=np.diag([1.,1.,np.linalg.det(u@vt)])
            values.update(ate_first_rmse_m=rms(np.linalg.norm(err,axis=1)),
                ate_se3_rmse_m=rms(np.linalg.norm(x@u@fix@vt-y,axis=1)), z_rmse_m=rms(err[:,2]))
        for gap in (1,5,10):
            valid=(segments[:-gap]>=0)&(segments[gap:]==segments[:-gap])
            if not np.any(valid):
                continue
            delta_ref=(inv(reference[:-gap])@reference[gap:])[valid]
            delta_est=(inv(est[:-gap])@est[gap:])[valid]
            # Match the published numerical convention for rounded reference
            # rotations. atan2(sin,cos) remains stable at tiny angular errors.
            d=delta_ref[:,:3,:3].transpose(0,2,1)@delta_est[:,:3,:3]
            v=np.stack([d[:,2,1]-d[:,1,2],d[:,0,2]-d[:,2,0],d[:,1,0]-d[:,0,1]],axis=-1)
            angles=np.degrees(np.arctan2(np.linalg.norm(v,axis=1),d.trace(axis1=1,axis2=2)-1))
            values[f"rpe{gap}_translation_m_rmse"]=rms(np.linalg.norm(delta_est[:,:3,3]-delta_ref[:,:3,3],axis=1))
            values[f"rpe{gap}_rotation_deg_rmse"]=rms(angles)
        for k,x in values.items():
            archived=float(official[k])
            rows.append(dict(method=m,metric=k,recounted=x,archived=archived,abs_difference=abs(x-archived)))
    write_table(root/"01/tables/pose_recount.csv",rows)
    if max(r["abs_difference"] for r in rows)>1e-6:
        raise ValueError("Original metric and recount differ by >1e-6")
    print("Pose recount passed",len(rows),"checks; max difference",max(r["abs_difference"] for r in rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("05","01"))
    p.add_argument("--root",required=True,type=Path)
    a=p.parse_args()
    (summarize05 if a.phase=="05" else verify01)(a.root)
