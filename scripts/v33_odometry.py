"""Six-method causal odometry, per-sequence trip ledger, internal reference evaluation and maps."""
import argparse
import csv
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import yaml
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from perception_lab.evaluation.odometry import error_stats, lidar_reference
from perception_lab.fusion.projection import read_odometry_calibration
from perception_lab.pointcloud import crop_roi_mask, load_kitti_bin
from perception_lab.pointcloud.ground import GroundConfig, segment_ground_piecewise
from perception_lab.pointcloud.icp import estimate_normals, icp_point_to_point, icp_point_to_plane
from perception_lab.pointcloud.v33_odometry import robust_plane, SlidingSubmap
from run_icp_odometry import sample_clouds, evaluate_run, write_table
from v33_odometry_diagnose import roll_pitch


ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/"configs/v33_odometry.json"
KISS_PY=Path("E:/3D-Perception-Envs/v33-kiss-1.3.0/Scripts/python.exe")


def memory_bytes():
    if os.name!="nt":
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*1024
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_=[("cb",wintypes.DWORD),("faults",wintypes.DWORD),
                  *((name,ctypes.c_size_t) for name in
                    ("peak_ws","ws","pq_peak","pq","npq_peak","npq","page","peak_page"))]
    s=Counters()
    s.cb=ctypes.sizeof(s)
    current=ctypes.windll.kernel32.GetCurrentProcess
    current.restype=wintypes.HANDLE
    info=ctypes.windll.psapi.GetProcessMemoryInfo
    info.argtypes=(wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD)
    if not info(current(),ctypes.byref(s),s.cb):
        raise ctypes.WinError()
    return s.peak_ws


def read_rows(path):
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def fit(method,cloud,target,init,config,reg):
    if method=="I0":
        return icp_point_to_point(cloud,target,init,**reg)
    start=perf_counter()
    normals=estimate_normals(target,k=config["normal_k"],min_planarity=config["min_planarity"])
    normal_ms=1000*(perf_counter()-start)
    if method in ("I2","I4"):
        pose,info=robust_plane(cloud,target,init,normals,delta=config["huber_delta_m"],**reg)
    else:
        pose,info=icp_point_to_plane(cloud,target,init,target_normals=normals,**reg)
    info["normal_ms"]=normal_ms
    return pose,info


def custom_sequence(root,seq,ids,method,out,cfg):
    reg=yaml.safe_load((ROOT/"configs/icp_kitti.yaml").read_bytes())
    pc=yaml.safe_load((ROOT/"configs/perception_kitti.yaml").read_bytes())
    gc=GroundConfig(**pc["ground"]["parameters"])
    n=len(ids)
    poses=np.full((n,4,4),np.nan)
    segments=np.full(n,-1)
    rows=[]
    previous=None
    velocity=np.eye(4)
    latest=-1
    mapping=method in ("I3","I4")
    submap=SlidingSubmap(**cfg["submap"]) if mapping else None
    for i,frame in enumerate(ids):
        start=perf_counter()
        row=dict(frame=frame,status="input_gap",read_ms=0.,preprocess_ms=0.,
                 map_update_ms=0.,map_build_ms=0.,registration_ms=0.)
        try:
            raw=load_kitti_bin(root/"sequences"/seq/"velodyne"/f"{frame:06}.bin")
            tick=perf_counter()
            row["read_ms"]=1000*(tick-start)
            roi=raw[crop_roi_mask(raw,**pc["roi"])]
            _,mask=segment_ground_piecewise(roi[:,:3],config=gc,seed=pc["ground"]["seed"])
            cloud=sample_clouds(roi,mask,reg["sampling"],groups=("C",))["C"]
            row["preprocess_ms"]=1000*(perf_counter()-tick)
        except (OSError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            previous=None
            row.update(detail=str(exc),total_ms=1000*(perf_counter()-start),
                       peak_rss_bytes=memory_bytes(),map_payload_bytes=0)
            rows.append(row)
            continue
        success=False
        if previous is not None:
            tick=perf_counter()
            target=submap.target_before(frame) if mapping else previous
            reg_start=perf_counter()
            row["map_build_ms"]=(reg_start-tick)*1000
            transform,info=fit(method,cloud,target,velocity,cfg,reg["registration"])
            row.update(info,registration_ms=(perf_counter()-reg_start)*1000,
                       source_points=len(cloud),target_points=len(target))
            success=info["usable"]
            if success:
                poses[i]=poses[i-1]@transform
                segments[i]=segments[i-1]
                velocity=transform
        else:
            row["status"]="start"
        if not success:
            latest+=1
            poses[i]=np.eye(4)
            segments[i]=latest
            velocity=np.eye(4)
            if mapping:
                submap=SlidingSubmap(**cfg["submap"])
        map_tick=perf_counter()
        if mapping:
            submap.add(frame,cloud,poses[i])
        previous=cloud
        end=perf_counter()
        row.update(map_update_ms=(end-map_tick)*1000,total_ms=(end-start)*1000,
                   peak_rss_bytes=memory_bytes(),map_payload_bytes=submap.bytes_stored if mapping else 0)
        rows.append(row)
    np.savez(out/"track.npz",frame_ids=ids,poses=poses,segments=segments)
    write_table(out/"frames.csv",rows)


def score(root,seq,out,method):
    val=np.load(out/"track.npz",allow_pickle=False)
    ids,poses,segments=val["frame_ids"],val["poses"],val["segments"]
    ref=lidar_reference(np.loadtxt(root/"poses"/f"{seq}.txt")[ids],
                        read_odometry_calibration(root/"sequences"/seq/"calib.txt").tr)
    logs=read_rows(out/"frames.csv")
    pairs=[]
    links=np.full_like(poses,np.nan)
    for i in range(1,len(ids)):
        row=logs[i]
        status=row["status"]
        usable=segments[i]>=0 and segments[i]==segments[i-1]
        if usable:
            links[i]=np.linalg.solve(poses[i-1],poses[i])
        if status=="start":
            status="input_gap"
        p=dict(previous=int(ids[i-1]),current=int(ids[i]),status=status,usable=bool(usable),
               attempted=status!="input_gap",converged=status=="converged",
               registration_ms=float(row["registration_ms"]))
        for k in ("rmse","fitness","iterations"):
            if row.get(k):
                p[k]=float(row[k])
        if usable:
            reference_link=np.linalg.solve(ref[i-1],ref[i])
            p["relative_roll_deg"],p["relative_pitch_deg"]=roll_pitch(reference_link[:3,:3].T@links[i,:3,:3])
        pairs.append(p)
    summary,gaps,ate,rpe,segment_rows=evaluate_run(ids,ref,poses,links,segments,pairs,(1,5,10))
    whole=summary["longest_segment_frames"]==len(ids)
    result=dict(sequence=seq,method=method,frames=len(ids),usable_links=summary["usable"],
                hard_failures=summary["hard_failures"],unusable_links=len(ids)-1-summary["usable"],
                failure_rate=1-summary["usable"]/(len(ids)-1),segments=len(segment_rows),
                completeness=summary["longest_segment_frames"]/len(ids),complete_window=whole,
                ate_first_rmse_m=summary["ate_first_m_rmse"] if whole else None,
                ate_se3_rmse_m=summary["ate_se3_m_rmse"] if whole else None,
                z_rmse_m=summary["z_error_m_rmse"] if whole else None,
                capped=summary["capped"] if method!="I5" else None,
                converged=summary["converged"] if method!="I5" else None)
    for piece in gaps:
        for field in ("translation_m","rotation_deg"):
            for stat in ("mean","median","p95","rmse","count"):
                result[f"rpe{piece['gap']}_{field}_{stat}"]=piece[field+"_"+stat]
    for field in ("relative_roll_deg","relative_pitch_deg"):
        vals=[p[field] for p in pairs if p["usable"]]
        result[field+"_rmse"]=error_stats(vals)["rmse"]
    absolute_rp=[roll_pitch(ref[i,:3,:3].T@poses[i,:3,:3]) for i in range(len(ids))] if whole else []
    for axis,field in enumerate(("roll_deg_rmse","pitch_deg_rmse")):
        result[field]=error_stats([v[axis] for v in absolute_rp])["rmse"]
    for metric in ("total_ms","read_ms","preprocess_ms","registration_ms","map_update_ms","map_build_ms"):
        values=[float(r[metric]) for r in logs if r.get(metric)]
        for stat,value in error_stats(values).items():
            if stat in ("mean","median","p95"):
                result[metric+"_"+stat]=value
    for metric in ("peak_rss_bytes","map_payload_bytes"):
        result[metric]=max(int(r.get(metric) or 0) for r in logs)
    write_table(out/"metrics.csv",[result])
    write_table(out/"pairs.csv",pairs)
    write_table(out/"rpe.csv",rpe)
    write_table(out/"ate.csv",ate)
    write_table(out/"segments.csv",segment_rows)
    print(seq,method,"ATE",result["ate_first_rmse_m"],"Z",result["z_rmse_m"],"complete",whole,flush=True)


def plot(out,root,seq,ids,methods):
    reference=lidar_reference(np.loadtxt(root/"poses"/f"{seq}.txt")[ids],
                read_odometry_calibration(root/"sequences"/seq/"calib.txt").tr)
    fig=Figure(figsize=(10,4),layout="constrained")
    FigureCanvasAgg(fig)
    xy,z=fig.subplots(1,2)
    xy.plot(reference[:,0,3],reference[:,1,3],"k--",label="Reference")
    pts=[]
    for frame in ids:
        p=root/"sequences"/seq/"velodyne"/f"{frame:06}.bin"
        scan=load_kitti_bin(p) if p.exists() else np.empty((0,4))
        q=scan[::96,:3]
        pts.append(q[(q[:,0]>=-10)&(q[:,0]<=35)&(abs(q[:,1])<=12)&(q[:,2]>=-2.5)&(q[:,2]<=2)])
    fig_map=Figure(figsize=(12,3*((len(methods)+3)//3)),layout="constrained")
    FigureCanvasAgg(fig_map)
    axs=fig_map.subplots((len(methods)+3)//3,3,squeeze=False).ravel()
    for ax in axs:ax.set_visible(False)
    map_limits=None
    for index,m in enumerate(["reference",*methods]):
        poses=reference if m=="reference" else np.load(out/m/"track.npz")["poses"]
        complete=m=="reference" or np.all(np.load(out/m/"track.npz")["segments"]==0)
        ax=axs[index]
        ax.set_visible(True)
        ax.set(title=m,aspect="equal",xlabel="X (m)",ylabel="Y (m)")
        if not complete:
            ax.text(0.1,0.5,"Interrupted track",transform=ax.transAxes)
            continue
        stacked=np.concatenate([p@T[:3,:3].T+T[:3,3] for p,T in zip(pts,poses,strict=True)])
        ax.scatter(stacked[:,0],stacked[:,1],c=stacked[:,2],s=.05,rasterized=True,
                   vmin=-4,vmax=2,cmap="viridis")
        if m=="reference":
            map_limits=(ax.get_xlim(),ax.get_ylim())
        else:
            xy.plot(poses[:,0,3],poses[:,1,3],label=m)
            z.plot(ids,poses[:,2,3]-reference[:,2,3],label=m)
        if map_limits is not None:
            ax.set_xlim(map_limits[0]); ax.set_ylim(map_limits[1])
    xy.set(xlabel="First LiDAR X (m)",ylabel="Y (m)",aspect="equal",title="First-frame aligned")
    z.set(xlabel="Original frame ID",ylabel="Z error (m)",title="Accumulated vertical drift")
    xy.legend(fontsize=7);z.legend(fontsize=7)
    fig.savefig(out/"trajectory.png",dpi=125)
    fig_map.suptitle("KITTI "+seq+" | same ROI observations, XY view on reference extent, height color [-4, 2] m")
    fig_map.savefig(out/"local_maps.png",dpi=125)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("data-root","output-dir"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--sequence",required=True)
    parser.add_argument("--first",type=int,required=True)
    parser.add_argument("--last",type=int,required=True)
    parser.add_argument("--config",type=Path,default=DEFAULT)
    parser.add_argument("--kiss-python",type=Path,default=KISS_PY)
    parser.add_argument("--kiss-archive",type=Path,help="Existing same-window official run to verify and score")
    parser.add_argument("--methods",nargs="+",default=["I0","I1","I2","I3","I4","I5"])
    parser.add_argument("--worker",choices=["I0","I1","I2","I3","I4"])
    a=parser.parse_args()
    cfg=json.loads(a.config.read_bytes())
    if len(set(a.methods))!=len(a.methods) or not set(a.methods)<=cfg["predefined_groups"].keys():
        raise ValueError("Unknown or duplicate method")
    ids=list(range(a.first,a.last+1))
    if len(ids)<2:raise ValueError("A track needs at least two consecutive scans")
    a.output_dir.mkdir(parents=True,exist_ok=False)
    if a.worker:
        custom_sequence(a.data_root,a.sequence,ids,a.worker,a.output_dir,cfg)
        return
    common=["--data-root",str(a.data_root),"--sequence",a.sequence,"--first",str(a.first),"--last",str(a.last)]
    import shutil
    for m in a.methods:
        dest=a.output_dir/m
        if m=="I5" and a.kiss_archive:
            with np.load(a.kiss_archive/"track.npz") as z:
                if not np.array_equal(z["frame_ids"],ids):raise ValueError("Native archive frames differ")
            dest.mkdir()
            for name in ("track.npz","frames.csv","release.json"):shutil.copyfile(a.kiss_archive/name,dest/name)
        elif m=="I5":
            subprocess.run([str(a.kiss_python),"-B","-W","error",str(Path(__file__).with_name("v33_odometry_kiss.py")),
                            *common,"--output-dir",str(dest)],check=True)
        else:
            subprocess.run([sys.executable,"-B","-W","error",__file__,*common,"--output-dir",str(dest),
                            "--config",str(a.config),"--worker",m],check=True)
        score(a.data_root,a.sequence,dest,m)
    write_table(a.output_dir/"all_methods.csv",[read_rows(a.output_dir/m/"metrics.csv")[0] for m in a.methods])
    plot(a.output_dir,a.data_root,a.sequence,ids,a.methods)
    files=[a.config,ROOT/"configs/icp_kitti.yaml",ROOT/"configs/perception_kitti.yaml",Path(__file__),
           ROOT/"scripts/v33_odometry_kiss.py",ROOT/"scripts/v33_odometry_diagnose.py",
           ROOT/"scripts/run_icp_odometry.py",ROOT/"src/perception_lab/pointcloud/v33_odometry.py",
           ROOT/"src/perception_lab/pointcloud/icp.py",ROOT/"src/perception_lab/mapping/local_map.py"]
    (a.output_dir/"execution.json").write_text(json.dumps(dict(argv=sys.argv,methods=a.methods,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}),indent=2),encoding="utf8")


if __name__=="__main__":
    main()
