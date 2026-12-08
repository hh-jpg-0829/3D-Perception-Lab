"""Replay 05 I1 and I4 final correspondences; labels/reference are diagnostic only."""
import argparse
from collections import deque
import os
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import yaml
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from perception_lab.evaluation.odometry import lidar_reference
from perception_lab.fusion.projection import read_odometry_calibration
from perception_lab.pointcloud import crop_roi_mask, load_kitti_bin, load_semantickitti_label
from perception_lab.pointcloud.ground import GroundConfig, segment_ground_piecewise
from perception_lab.pointcloud.icp import estimate_normals, _normal_rows
from perception_lab.pointcloud.v33_odometry import SlidingSubmap, huber_weights
from v33_odometry import ROOT, read_rows
from v33_odometry_diagnose import roll_pitch
from run_icp_odometry import sample_clouds, write_table


def placed(points, pose):
    return points @ pose[:3, :3].T + pose[:3, 3]


def decompose(previous, current, true_previous, true_current):
    est = np.linalg.solve(previous, current)
    truth = np.linalg.solve(true_previous, true_current)
    history = (previous[2, :3] - true_previous[2, :3]) @ truth[:3, 3]
    step = previous[2, :3] @ (est[:3, 3] - truth[:3, 3])
    z_now = current[2, 3] - true_current[2, 3]
    z_change = z_now - (previous[2, 3] - true_previous[2, 3])
    if not np.isclose(history + step, z_change, rtol=0, atol=1e-8):
        raise ValueError("Exact vertical error decomposition failed")
    local_roll, local_pitch = roll_pitch(truth[:3,:3].T @ est[:3,:3])
    roll, pitch = roll_pitch(true_current[:3,:3].T @ current[:3,:3])
    return dict(z_error_m=z_now, z_increment_m=z_change, historical_attitude_m=history,
                local_translation_m=step, roll_deg=roll, pitch_deg=pitch,
                relative_roll_deg=local_roll, relative_pitch_deg=local_pitch)


def spectrum(points, normals, weights):
    jac = np.column_stack((np.cross(points, normals), normals)) * np.sqrt(weights[:, None])
    result = {}
    for lever in (1, 10):
        scaled = jac.copy()
        scaled[:, :3] /= lever
        singular = np.linalg.svd(scaled, compute_uv=False)
        result.update({f"j{lever}m_sigma{i+1}": v for i, v in enumerate(singular)})
        result[f"hessian_kappa_{lever}m"] = ((singular[0]/singular[-1])**2
                                              if singular[-1] > 0 else float("inf"))
    return result


def get_sample(data, frame, pipeline, odom):
    raw = load_kitti_bin(data/"velodyne"/f"{frame:06}.bin")
    labels = load_semantickitti_label(data/"labels"/f"{frame:06}.label", expected_points=len(raw))
    keep = crop_roi_mask(raw, **pipeline["roi"])
    roi = raw[keep]
    _, mask = segment_ground_piecewise(roi[:,:3], config=GroundConfig(**pipeline["ground"]["parameters"]),
                                       seed=pipeline["ground"]["seed"])
    cloud = sample_clouds(roi, mask, odom["sampling"], groups=("C",))["C"]
    nearest = cKDTree(roi[:,:3]).query(cloud)[1]
    return cloud, labels[keep][nearest]


def replay_pairs(target, target_sem, target_ref, source, source_sem, current_ref, transform,
                 config, registration, robust, save):
    normal, valid = estimate_normals(target, k=config["normal_k"], min_planarity=config["min_planarity"])
    target, normal = _normal_rows(target,(normal,valid))
    moved = placed(source,transform)
    d, nearest = cKDTree(target).query(moved)
    keep = d <= registration["max_dist"]
    src_id = np.flatnonzero(keep)
    tgt_id = np.flatnonzero(valid)[nearest[keep]]
    p, n = moved[keep], normal[nearest[keep]]
    residual = np.einsum("ij,ij->i",target[nearest[keep]]-p,n)
    w = huber_weights(residual, config["huber_delta_m"]) if robust else np.ones(len(p))
    src_sem, tgt_sem = source_sem[keep], target_sem[tgt_id]
    movable = np.isin(src_sem,np.arange(252,260)) | np.isin(tgt_sem,np.arange(252,260))
    known = ~np.isin(src_sem,[0,1]) & ~np.isin(tgt_sem,[0,1])
    ref_dist = np.linalg.norm(placed(source[keep],current_ref)-target_ref[tgt_id],axis=1)
    axes = np.bincount(np.abs(n).argmax(axis=1),minlength=3)
    absolute = np.abs(residual)
    np.savez_compressed(save,source_ids=src_id,target_ids=tgt_id,normal=n.astype("f4"),
        residual_m=residual.astype("f4"),nn_dist_m=d[keep].astype("f4"),weight=w.astype("f4"),
        source_sem=src_sem,target_sem=tgt_sem,reference_proxy_distance_m=ref_dist.astype("f4"))
    return dict(correspondences=len(p),source_points=len(source),normal_x=axes[0],
        normal_y=axes[1],normal_z=axes[2],normal_abs_z_mean=np.abs(n[:,2]).mean(),
        abs_residual_median_m=np.median(absolute),abs_residual_p95_m=np.percentile(absolute,95),
        point_plane_rmse_m=np.sqrt(np.mean(residual**2)),above_10cm=int((absolute>.10).sum()),
        nn_p95_m=np.percentile(d[keep],95),moving_pairs=int(movable.sum()),
        moving_abs_residual_median_m=np.median(absolute[movable]) if movable.any() else None,
        other_abs_residual_median_m=np.median(absolute[~movable]) if (~movable).any() else None,
        known_label_pairs=int(known.sum()),different_semantics=int(((src_sem!=tgt_sem)&known).sum()),
        reference_proxy_distance_gt50cm=int((ref_dist>.5).sum()),**spectrum(p,n,w))


def figures(rows, out):
    fig=Figure(figsize=(11,8),layout="constrained")
    FigureCanvasAgg(fig)
    axs=fig.subplots(3,2,sharex=True).ravel()
    for method, color, line in (("I1","#0072B2","-"),("I4","#C54E00","--")):
        group=[r for r in rows if r["method"]==method]
        frames=[r["frame"] for r in group]
        for ax, key, label, cumulative in zip(axs,("z_error_m","historical_attitude_m","local_translation_m",
                "relative_pitch_deg","abs_residual_p95_m","hessian_kappa_10m"),
                ("Vertical error (m)","History attitude, cumulative (m)","Local translation, cumulative (m)",
                 "Relative pitch error (deg)","Absolute plane residual P95 (m)","Hessian condition, 10 m scale"),
                (False,True,True,False,False,False),strict=True):
            vals=np.array([r[key] for r in group])
            ax.plot(frames,np.cumsum(vals) if cumulative else vals,color=color,ls=line,label=method,lw=1.4)
            ax.set_ylabel(label)
            ax.grid(alpha=.22)
    axs[0].legend()
    for ax in axs[4:]:
        ax.set_xlabel("KITTI sequence 05 frame")
    fig.suptitle("Sequence 05 | 149 consecutive links per method | frozen final correspondences")
    fig.savefig(out/"diagnostics_05.png",dpi=155)


def diagnose(root, archive, out):
    out.mkdir(parents=True,exist_ok=False)
    data=root/"sequences/05"
    ids=np.arange(2448,2598)
    ref=lidar_reference(np.loadtxt(root/"poses/05.txt")[ids],read_odometry_calibration(data/"calib.txt").tr)
    methods=("I1","I4")
    poses={}
    logs={}
    for method in methods:
        tr=np.load(archive/method/"track.npz",allow_pickle=False)
        if not np.array_equal(tr["frame_ids"],ids) or not np.all(tr["segments"]==0):
            raise ValueError("Require the frozen entire unbroken 05 track")
        poses[method]=tr["poses"]
        logs[method]=read_rows(archive/method/"frames.csv")
        (out/method).mkdir()
    config=yaml.safe_load((ROOT/"configs/v33_odometry.json").read_bytes())
    pc=yaml.safe_load((ROOT/"configs/perception_kitti.yaml").read_bytes())
    reg=yaml.safe_load((ROOT/"configs/icp_kitti.yaml").read_bytes())
    mapping=SlidingSubmap(**config["submap"])
    past=deque(maxlen=config["submap"]["window"])
    rows=[]
    for i, frame in enumerate(ids):
        cloud, semantic=get_sample(data,frame,pc,reg)
        for method in methods:
            if i==0:
                continue
            trajectory=poses[method]
            estimated=np.linalg.solve(trajectory[i-1],trajectory[i])
            row=dict(method=method,previous=int(frame-1),frame=int(frame),
                     **decompose(trajectory[i-1],trajectory[i],ref[i-1],ref[i]))
            if method=="I1":
                index,target,labels=past[-1]
                target_ref=placed(target,ref[index])
            else:
                target=mapping.target_before(frame)
                previous_coords=[]
                reference_coords=[]
                label_arrays=[]
                for index, p, label in past:
                    # Reuse the exact deterministic cap of SlidingSubmap.add.
                    limit=config["submap"]["max_per_sweep"]
                    keep=np.arange(limit)*len(p)//limit if len(p)>limit else slice(None)
                    previous_coords.append(placed(p[keep],np.linalg.solve(trajectory[i-1],trajectory[index])))
                    reference_coords.append(placed(p[keep],ref[index]))
                    label_arrays.append(label[keep])
                nearest=cKDTree(np.concatenate(previous_coords)).query(target)[1]
                labels=np.concatenate(label_arrays)[nearest]
                target_ref=np.concatenate(reference_coords)[nearest]
            row.update(replay_pairs(target,labels,target_ref,cloud,semantic,ref[i],estimated,
                config,reg["registration"],method=="I4",out/method/f"{frame:06}.npz"))
            logged=logs[method][i]
            row["archived_correspondences"]=int(logged["correspondences"])
            row["archive_rmse_difference_m"]=row["point_plane_rmse_m"]-float(logged["rmse"])
            row["archive_condition_relative_difference"]=row["hessian_kappa_1m"]/float(logged["condition_number"])-1
            rows.append(row)
        past.append((i,cloud,semantic))
        mapping.add(frame,cloud,poses["I4"][i])
    write_table(out/"per_link.csv",rows)
    summaries=[]
    for method in methods:
        group=[r for r in rows if r["method"]==method]
        col=lambda key: np.array([r[key] for r in group],dtype=float)
        dz=col("z_increment_m")
        row=dict(method=method,steps=len(group),rmse_z_m=np.sqrt(np.sum(col("z_error_m")**2)/len(ids)),
                 last_z_m=group[-1]["z_error_m"],history_sum_m=col("historical_attitude_m").sum(),
                 local_translation_sum_m=col("local_translation_m").sum(),negative_steps=int((dz<0).sum()),
                 worst_step_frame=int(group[np.argmax(abs(dz))]["frame"]),worst_abs_step_m=np.max(abs(dz)),
                 top5_abs_fraction=np.sort(abs(dz))[-5:].sum()/abs(dz).sum(),
                 checked_count_mismatches=int(np.sum(col("archived_correspondences")!=col("correspondences"))),
                 rmse_difference_max_m=np.max(abs(col("archive_rmse_difference_m"))),
                 kappa_relative_difference_max=np.max(abs(col("archive_condition_relative_difference"))))
        for key in ("hessian_kappa_1m","hessian_kappa_10m","abs_residual_p95_m","nn_p95_m",
                    "relative_roll_deg","relative_pitch_deg","roll_deg","pitch_deg"):
            vals=col(key)
            row.update({key+"_median":np.median(vals),key+"_max":np.max(vals),
                        key+"_rmse":np.sqrt(np.mean(vals**2))})
        for key in ("correspondences","moving_pairs","known_label_pairs","different_semantics",
                    "reference_proxy_distance_gt50cm","normal_x","normal_y","normal_z","above_10cm"):
            row[key]=int(col(key).sum())
        summaries.append(row)
    write_table(out/"decomposition.csv",summaries)
    figures(rows,out)
    print("replayed",len(rows),"links",flush=True)


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--data",type=Path,default=Path(os.environ.get("PERCEPTION_STORE", Path(__file__).resolve().parents[1])) / "data/kitti_odometry")
    arg.add_argument("--archive",type=Path,default=Path(os.environ.get("PERCEPTION_STORE", Path(__file__).resolve().parents[1])) / "outputs/v33_20261129_124751/odometry_final/05")
    arg.add_argument("--out",type=Path,required=True)
    a=arg.parse_args()
    diagnose(a.data,a.archive,a.out)
